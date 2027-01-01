"""
survival.py
-----------
Survival-analysis framing of the RUL problem.

Why reframe a "regression" problem as survival analysis?
Treating RUL as an ordinary regression target implicitly assumes every
engine's failure time is fully observed. In the C-MAPSS *test* split this is
true only in a weak sense (we are given the ground-truth RUL at truncation,
effectively "unblinding" the censoring for evaluation) -- but in a genuinely
deployed fleet-monitoring system, most engines in service are right-censored
at "still alive as of today," with true failure time unknown. A survival
model:
  1. Uses ALL engines still operating (not just ones that already failed) to
     estimate the hazard / survival function, without discarding or
     mislabeling their still-unknown future.
  2. Outputs a full survival curve S(t | x) = P(T > t | x), from which we can
     derive calibrated failure-probability-by-horizon ("probability of
     failure within the next 20 cycles") -- exactly the quantity a
     maintenance planner needs for risk-based scheduling, and something a
     single point RUL estimate cannot give you.

We fit a Cox Proportional Hazards model (time-varying covariates, i.e. one
risk-set row per engine-cycle) as the classical baseline, then a Random
Survival Forest for a flexible nonlinear alternative, and compare to the
regression approach via the concordance index (Harrell's C) and integrated
Brier score -- the standard survival-analysis analogues of RMSE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_time_varying_long_format(df: pd.DataFrame, feature_cols: list[str],
                                 unit_col: str = "unit", cycle_col: str = "cycle"):
    """Convert a panel of (unit, cycle, features, RUL) rows, where RUL==0 at
    the unit's final observed row marks a (training-set) failure event, into
    the (start, stop, event) long format required by time-varying Cox models
    (lifelines' CoxTimeVaryingFitter convention).

    For TRAIN trajectories (run-to-failure) every unit's last row is a true
    event (event=1). For TEST trajectories (right-censored) every unit's
    last row is a censoring time (event=0).
    """
    out = df.sort_values([unit_col, cycle_col]).copy()
    out["start"] = out.groupby(unit_col)[cycle_col].shift(1).fillna(0).astype(int)
    out["stop"] = out[cycle_col]
    is_last = out.groupby(unit_col)[cycle_col].transform("max") == out[cycle_col]
    return out, is_last


def make_event_labels(df_last_rows: pd.DataFrame, censored: bool) -> np.ndarray:
    """event = 1 if failure observed at this row, 0 if censored (still alive)."""
    return np.zeros(len(df_last_rows)) if censored else np.ones(len(df_last_rows))


def survival_from_point_forecast(rul_pred: np.ndarray, sigma: np.ndarray,
                                  horizons: np.ndarray) -> np.ndarray:
    """Convert a (point RUL estimate, uncertainty sigma) pair per engine into
    an approximate survival curve S(h) = P(T > h) under a Normal working
    model of the failure-time distribution around the point forecast. This
    lets every model in the notebook (even plain point regressors) be
    compared on the common "probability of failure within horizon h" axis
    used for risk-based maintenance triggers.

    Returns an array of shape (n_engines, len(horizons)).
    """
    from scipy.stats import norm
    rul_pred = np.asarray(rul_pred).reshape(-1, 1)
    sigma = np.asarray(sigma).reshape(-1, 1)
    sigma = np.clip(sigma, 1e-3, None)
    h = np.asarray(horizons).reshape(1, -1)
    z = (h - rul_pred) / sigma
    return 1 - norm.cdf(z)  # S(h) = P(T > h) = P(RUL - h > 0)


def concordance_index(event_times, predicted_risk, event_observed):
    """Thin wrapper re-exporting lifelines' concordance_index for a single
    import surface used across the notebook."""
    from lifelines.utils import concordance_index as _ci
    return _ci(event_times, predicted_risk, event_observed)
