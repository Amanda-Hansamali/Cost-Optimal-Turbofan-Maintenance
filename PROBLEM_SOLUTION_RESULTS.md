## **Decision-Theoretic Prognostics for Turbofan Engines: Conformalized Uncertainty, Censor-Aware Survival Modeling, and Cost-Optimal Control-Limit Maintenance**

### Problem → Solution → Results → Impact

This document is a standalone summary of the project for anyone who wants the narrative without
opening the notebook. For full methodological detail, code, and all figures, see `README.md` and
`notebooks/rul_predictive_maintenance.ipynb`.

---

## 1. The Problem

### 1.1 The business problem

Airlines and engine operators must decide, for every engine in the fleet, *when* to pull it for
maintenance. Two ways this can go wrong, and they are not symmetric in cost:

- **Pull it too early** → a scheduled removal that wastes good remaining engine life (spare-capital cost,
  lost revenue-flight-hours on a part that still had service left in it).
- **Pull it too late** → an unplanned in-service failure: aircraft-on-ground (AOG) costs, flight delays
  and cancellations, secondary damage, emergency logistics. Industry experience puts this at roughly
  5–15x the cost of a planned removal.

The current, widely-used baseline policy in practice is a **fixed-interval schedule**: pull every engine
at (roughly) the same age, regardless of its individual wear. This is safe, but wasteful — it has to set
one conservative age for an entire heterogeneous fleet, which means engines that happen to be unusually
durable get pulled with a large amount of genuinely good life still left in them.

### 1.2 The modeling problem, and why most public solutions don't actually solve it

The NASA C-MAPSS Turbofan Engine Degradation Simulation dataset is the standard public benchmark for this
kind of problem: run-to-failure sensor trajectories for simulated turbofans, across four sub-datasets of
increasing difficulty (1 vs. 6 operating conditions; 1 vs. 2 fault modes).

**Almost every public project built on this dataset stops at "predict Remaining Useful Life (RUL), report
RMSE."** That is the gap this project targets. RMSE is not what an airline's maintenance organization
actually optimizes for:

- RMSE treats predicting 10 cycles *too early* and 10 cycles *too late* as identical errors. Operationally
  they are not even close to the same — one wastes a bit of engine life, the other can mean an in-flight
  failure.
- A plain point forecast ("RUL = 40 cycles") gives a scheduler no sense of how much to trust that number.
  Is the true value likely in [35, 45], or could it be anywhere in [5, 90]? Without an uncertainty
  interval, the forecast is not actionable for real scheduling.
- A regression framing silently assumes every engine's failure time is fully known at training time. In a
  live fleet, most engines are still flying — their eventual failure time is *censored*, not zero.
- No published baseline we found actually closes the loop back to a dollar cost and shows the forecast's
  *economic* value against the policy an airline runs today.

### 1.3 What a genuinely useful solution needs to do

1. Produce an RUL forecast that is competitive with the published literature on standard metrics (so the
   underlying model isn't a strawman).
2. Attach a trustworthy uncertainty interval to that forecast, not just a point number.
3. Account for engines that haven't failed yet, rather than only learning from ones that have.
4. **Convert the forecast into an actual maintenance decision, and show, in dollars, that the decision is
   better than what the industry does today.**

---

## 2. The Implemented Solution

### 2.1 Pipeline overview

| Stage | What was built | Why |
|---|---|---|
| Feature engineering | Operating-regime clustering (k-means on the 3 operational settings) + within-regime z-normalization of all 21 sensors; rolling mean/std/slope over 5- and 20-cycle windows | Without this, the 6-operating-condition subsets (FD002/FD004) are barely learnable — the same degradation level produces very different raw sensor values depending on which regime the engine happens to be in |
| Point RUL regression | LightGBM (gradient-boosted trees), engine-level cross-validation, benchmarked against a linear (Ridge) model and a naive "predict the training mean" baseline | Establishes a credible, literature-comparable forecasting backbone before building anything on top of it |
| Uncertainty quantification | Quantile regression (pinball loss) at 5 quantile levels, wrapped with **Conformalized Quantile Regression (CQR** — Romano, Patterson & Candès, 2019) | CQR gives a distribution-free, finite-sample coverage guarantee: a nominal 90% interval is provably not just hoped to contain the truth ≥90% of the time, regardless of whether the underlying quantile model is itself well-calibrated |
| Survival-analysis reframing | Cox Proportional Hazards on a time-varying-covariates formulation; still-flying test engines treated as right-censored | Lets the model structurally use the information "this engine hadn't failed as of the last observed cycle" rather than discarding or mislabeling it; yields a full survival curve, not just a point |
| **Economic decision layer** | An explicit two-term asymmetric cost function (planned-removal cost + wasted-life cost vs. a much larger failure cost), a single-snapshot **control-limit maintenance policy** derived directly from the RUL forecast, and a threshold sweep that finds the cost-minimizing operating point | **This is the project's core contribution.** It is the layer that turns "a good regression model" into "a policy that saves money," and it is the layer almost no public C-MAPSS project builds |

### 2.2 The decision policy, precisely

For each engine, given today's point RUL forecast $\hat{r}$ at the last observed cycle $t$, the policy
schedules maintenance at:

$$
\text{action\_cycle} = t + \max(\hat{r} - \tau,\ 0)
$$

i.e. **pull the engine $\tau$ cycles before the model's currently projected failure point** (or
immediately, if the forecast already says we're within $\tau$ cycles of failure). $\tau$ is a single,
interpretable safety-margin dial, swept over a grid to find the value that minimizes expected fleet cost
under:

$$
\text{cost}(a, f) = \begin{cases}
C_{\text{planned}} + \lambda_w \cdot (f - a) & a \le f \quad \text{(planned removal)}\\
C_{\text{failure}} & a > f \quad \text{(unplanned failure)}
\end{cases}
$$

with $C_{\text{failure}} \gg C_{\text{planned}}$ (illustrative figures: $15{,}000 / 150{,}000$ / $300$ per
wasted cycle — the *ratio*, not the absolute numbers, is what's load-bearing, and Section 4.3 stress-tests
that ratio directly).

### 2.3 A real bug, caught and fixed

The first version of this policy tried to simulate "walk forward through each engine's observed
trajectory, looking for the first cycle where the forecast drops below τ." This is wrong for this
dataset: C-MAPSS test trajectories are **deliberately truncated before failure** — you only ever get one
forecast per engine, made "as of today." For any engine whose current forecast was still above τ, that
crossing point simply isn't in the data, so the simulation silently fell back to "wait until predicted
failure," which destroyed the entire safety margin the policy was supposed to create. The result looked
*worse* than the naive fixed-interval baseline.

Caught by sanity-checking the output (a policy making the exact trade-off it was designed to avoid was an
obvious red flag), diagnosed, and fixed by switching to the single-snapshot formulation in §2.2, which is
both the methodologically correct framing for how this dataset is structured *and* simpler to implement.
This is documented in `src/cost_model.py::decide_action_from_forecast`.

---

## 3. Results

All numbers below are from the official, held-out C-MAPSS test splits (never used in training or
calibration).

### 3.1 Point forecasting (Section 3 of the notebook)

| Subset | LightGBM RMSE | LightGBM PHM08 score | vs. naive baseline | vs. linear baseline |
|---|---|---|---|---|
| FD001 | 14.99 | 350.2 | ~28x lower RMSE | beats on both metrics |
| FD002 | 15.02 | 1000.4 | ~28x lower RMSE | beats on both metrics |
| FD003 | 14.72 | 379.0 | ~28x lower RMSE | beats on both metrics |
| FD004 | 15.86 | 1353.8 | ~26x lower RMSE | beats on both metrics |

These RMSE figures are in the range of competitive published C-MAPSS baselines. The PHM08 score (not
capped, so it is the more honest difficulty signal) correctly shows FD002/FD004 as 3–4x harder than
FD001/FD003 — consistent with their genuinely harder multi-operating-condition, multi-fault-mode
structure.

### 3.2 Uncertainty quantification (Section 4)

| Subset | Nominal coverage | Empirical coverage | Mean 90% interval width |
|---|---|---|---|
| FD001 | 90% | 90.0% | 52.5 cycles |
| FD002 | 90% | 87.3% | 41.6 cycles |
| FD003 | 90% | 88.0% | 57.7 cycles |
| FD004 | 90% | 81.0% | 40.1 cycles |

FD001 hits the target almost exactly; FD002/FD003 are within a few points; FD004 under-covers
meaningfully (81% vs. 90%), most likely from a combination of small calibration-set size and a mild
exchangeability mismatch between the calibration sampling pattern and the official truncated-snapshot
test task. Reported honestly rather than averaged away — see Limitations.

### 3.3 Survival analysis (Section 5)

Cox Proportional Hazards (FD001) achieves a concordance index of **0.788** vs. **0.863** for the direct
LightGBM regressor. The regressor's edge is expected — it is trained with exact RUL labels, a strictly
more informative target than Cox's relative-risk likelihood — but the Cox model's structural value (using
censored, still-operating engines in its own fit, rather than discarding them) is the point being
demonstrated, not raw ranking accuracy.

### 3.4 The headline result: economic value of the decision layer (Section 7)

On FD001's 100 official test engines:

| Policy | Mean cost / engine | Failure rate | Mean wasted life (cycles) |
|---|---|---|---|
| **Fixed-interval (125 cycles)** — today's baseline | $39,444 | 0.0% | 81.5 |
| **Learned control-limit policy (τ\*=38)** | **$25,115** | **0.0%** | **33.7** |
| Oracle (perfect foresight) | $15,300 | 0.0% | 1.0 |

**→ ~36% reduction in expected maintenance cost per engine, at the same 0% in-service failure rate.**

This is the number that matters: the saving is not bought with extra risk. It comes entirely from
**personalization** — the fixed-interval policy must pick one conservative age for the whole
heterogeneous fleet, while the sensor-driven policy tailors the removal point to each engine's own
observed degradation, recovering most of that "one-size-fits-all" slack as usable engine life (mean
wasted life falls from 81.5 to 33.7 cycles). The remaining gap to the oracle (~$9,800/engine, ~28% of the
baseline's total cost) is a principled estimate of how much further value is available from a better
model — a concrete target for follow-on work, not just "room for improvement" stated vaguely.

### 3.5 Robustness of the conclusion (Section 7.1)

Because the exact dollar figures are illustrative, the qualitative conclusion was stress-tested across a
range of failure-to-planned cost ratios:

| Failure / planned cost ratio | Optimal τ | Savings vs. fixed-interval |
|---|---|---|
| 3x | 22 | 41.2% |
| 5x | 28 | 39.1% |
| 10x | 38 | 36.3% |
| 15x | 38 | 36.3% |
| 25x | 38 | 36.3% |

Savings persist — and are largest — at *lower* cost ratios, and plateau (rather than vanish) as the ratio
grows, because the optimal policy already drives failures to 0% well before the ratio reaches realistic
aviation-industry territory. The conclusion "learned policy beats fixed-interval scheduling" is not an
artifact of one arbitrary choice of dollar figures.

---

## 4. Impact

### 4.1 What changes if this were deployed

Translating the FD001 result directly: for a fleet the size of this test set (100 engines), switching
from fixed-interval to the learned control-limit policy is estimated to save **~$1.43M in total
maintenance cost** over the engines' remaining service lives, **without increasing the failure rate**.
Scaled to a real commercial fleet (hundreds to thousands of engines), and recurring every maintenance
cycle rather than once, the economic impact compounds substantially — this is the kind of number that
justifies the investment in a sensor-data pipeline and a model retraining cadence, which a bare RMSE
number never does on its own.

### 4.2 Why this is a better way to evaluate a predictive-maintenance model

The project demonstrates, concretely, that **two models with similar RMSE can imply very different dollar
outcomes**, because RMSE doesn't know about the failure/planned-removal cost asymmetry. The threshold
sweep in Section 7 is a direct illustration: the same forecast, fed through different values of τ, spans
outcomes from "49% failure rate, very cheap wasted-life cost" to "0% failures, high wasted-life cost" —
and only by explicitly modeling the cost function can you find the one point on that curve that's actually
optimal for the business. A model selection process that only watches validation RMSE would never surface
this trade-off, let alone optimize it.

### 4.3 What this changes about how to evaluate future modeling improvements

Because the oracle gap is now quantified (~$9,800/engine, ~28% of baseline cost), any future modeling
improvement (better features, a fleet-level scheduling model, decision-focused end-to-end training) has a
concrete, dollar-denominated target to aim at and be judged against — "did this close some of the $9,800
gap" is a sharper question than "did RMSE go down."

### 4.4 Honest limitations on the impact claim

- The $15k / $150k / $300 cost figures are illustrative, industry-plausible placeholders, not sourced from
  one specific airline's cost accounting — the *sensitivity analysis* (§3.5), not the single point
  estimate, is the defensible claim.
- The simulation evaluates each engine's policy independently; it does not model shared maintenance-bay
  capacity, spare-parts logistics, or other fleet-level scheduling constraints that a real deployment would
  have to handle.
- Results are shown in depth for FD001; the same pipeline runs on FD002–FD004 (Sections 1–4 cover all
  four), but the cost-policy simulation and survival analysis are demonstrated on FD001 for clarity and
  would need to be repeated on the harder multi-condition subsets before claiming fleet-wide impact.

---

## 5. One-paragraph summary

A gradient-boosted RUL regressor, competitive with published C-MAPSS baselines, was extended with
calibrated uncertainty intervals (CQR) and a survival-analysis reframing (Cox PH) — but the project's real
contribution is closing the loop from forecast to *decision*: an explicit asymmetric cost model and a
threshold-swept control-limit maintenance policy that cuts expected per-engine maintenance cost by ~36%
relative to today's fixed-interval baseline, at the same 0% failure rate, with the conclusion shown to
hold across a wide range of plausible cost assumptions. Along the way, a real bug in the first policy
formulation (mis-specified for C-MAPSS's truncated test trajectories) was caught by sanity-checking results
rather than trusting them, fixed, and documented rather than hidden.
