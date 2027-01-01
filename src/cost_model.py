"""
cost_model.py
-------------
Translates a probabilistic RUL forecast into a maintenance *decision policy*
and quantifies its economic value against baselines. This is the "PhD /
real-world-impact" core of the project: we do not stop at RMSE, we close the
loop from prediction -> decision -> dollars.

Economic model
---------------
For a single engine, on each cycle the operator chooses whether to schedule
maintenance. Outcomes:

  1. PLANNED REMOVAL (engine pulled before failure):
       cost = C_planned + lambda_w * wasted_life
     where wasted_life = true remaining cycles left unused when pulled early.
     lambda_w prices the opportunity cost of removing a part with useful life
     still in it (spare engine capital, lost revenue-flight-hours, etc).

  2. UNPLANNED FAILURE (engine allowed to run past its true failure cycle,
     i.e. maintenance threshold was set too aggressively / too late):
       cost = C_failure  (AOG, in-flight shutdown / unscheduled removal,
                           secondary damage, delay & cancellation costs -
                           substantially larger than a planned removal)

This mirrors the standard asymmetric cost structures used in reliability
engineering and CBM (condition-based maintenance) literature (e.g. Jardine,
Lin & Banjevic 2006 review of CBM optimization) and in published C-MAPSS
cost-function work (the PHM08 challenge's own scoring function is a
specific, less realistic, case of this asymmetric idea).

Policy under study: "maintain engine as soon as predicted RUL drops below
threshold tau" (a control-limit policy - the classical form of an optimal
CBM policy under a random-walk / monotone degradation assumption, see
Barlow & Hunter 1960 and the CBM optimization literature).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CostParams:
    c_planned: float = 15_000.0     # fixed cost of a scheduled removal ($)
    c_failure: float = 150_000.0    # fixed cost of an unscheduled in-service failure ($)
    lambda_wasted: float = 300.0    # $ per cycle of discarded remaining life
    fixed_interval_cycles: int = 125  # naive baseline: pull every engine at a fixed age


def decide_action_from_forecast(last_observed_cycle, predicted_rul_now, tau: float):
    """Control-limit policy, single-forecast form.

    C-MAPSS test trajectories are *deliberately* truncated at an arbitrary
    point strictly before failure -- that is the entire point of the
    official test task (predict RUL "as of today" from whatever sensor
    history exists). This means we only ever have ONE forecast per engine
    (made at the last observed cycle), not a full future trajectory of
    forecasts to "walk forward" through. A policy that tries to simulate
    walking the observed trajectory looking for the first cycle where the
    forecast drops below tau is therefore mis-specified: for any engine
    whose true RUL at truncation is already above tau, the crossing point
    lies in the (unobserved) future and such a simulation silently falls
    back to "wait until predicted failure," destroying the safety margin
    tau was meant to create.

    The correct single-snapshot formulation instead projects forward from
    today's forecast: since RUL decreases exactly 1-for-1 with elapsed
    cycles by construction, "the first future cycle at which the forecast
    would say RUL<=tau" is simply

        action_cycle = last_observed_cycle + max(predicted_rul_now - tau, 0)

    i.e. schedule maintenance tau cycles before the model's currently
    projected failure point (or immediately, if the model already says
    we're within tau cycles of failure). tau is the interpretable safety
    margin the operator dials to trade off wasted life against failure
    risk, and is exactly the threshold that `sweep_threshold` optimizes.
    """
    last_observed_cycle = np.asarray(last_observed_cycle, dtype=float)
    predicted_rul_now = np.asarray(predicted_rul_now, dtype=float)
    return last_observed_cycle + np.clip(predicted_rul_now - tau, 0, None)


def evaluate_policy_cost(true_failure_cycle: np.ndarray, action_cycle: np.ndarray,
                          params: CostParams) -> pd.DataFrame:
    """Vectorized cost evaluation for a fleet.

    true_failure_cycle : the cycle at which each engine actually fails
                          (ground truth, from the full run-to-failure trajectory)
    action_cycle        : the cycle at which the policy pulls the engine for
                           maintenance
    """
    true_failure_cycle = np.asarray(true_failure_cycle, dtype=float)
    action_cycle = np.asarray(action_cycle, dtype=float)

    early = action_cycle <= true_failure_cycle
    wasted_life = np.clip(true_failure_cycle - action_cycle, 0, None)
    failure_overrun = np.clip(action_cycle - true_failure_cycle, 0, None)

    cost = np.where(
        early,
        params.c_planned + params.lambda_wasted * wasted_life,
        params.c_failure,
    )

    return pd.DataFrame({
        "true_failure_cycle": true_failure_cycle,
        "action_cycle": action_cycle,
        "planned_removal": early,
        "wasted_life_cycles": wasted_life,
        "failure_overrun_cycles": failure_overrun,
        "cost": cost,
    })


def fixed_interval_policy(true_failure_cycle: np.ndarray, interval: int) -> np.ndarray:
    """Naive baseline: always pull the engine at a fixed age, regardless of
    its individual sensor trajectory. This is the incumbent industry
    practice our model needs to beat."""
    return np.full_like(np.asarray(true_failure_cycle, dtype=float), fill_value=interval)


def sweep_threshold(true_failure_cycle: np.ndarray, last_observed_cycle: np.ndarray,
                     predicted_rul_now: np.ndarray, params: CostParams,
                     taus: np.ndarray) -> pd.DataFrame:
    """For a grid of safety-margin thresholds tau, compute the fleet-average
    cost of the single-snapshot control-limit policy (see
    `decide_action_from_forecast`). This threshold sweep is the key
    "optimize the business tradeoff, not RMSE" artifact of the project."""
    rows = []
    for tau in taus:
        actions = decide_action_from_forecast(last_observed_cycle, predicted_rul_now, tau)
        res = evaluate_policy_cost(true_failure_cycle, actions, params)
        rows.append({
            "tau": tau,
            "mean_cost": res["cost"].mean(),
            "total_cost": res["cost"].sum(),
            "failure_rate": 1 - res["planned_removal"].mean(),
            "mean_wasted_life": res["wasted_life_cycles"][res.planned_removal].mean()
            if res["planned_removal"].any() else np.nan,
        })
    return pd.DataFrame(rows)
