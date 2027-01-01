# **Decision-Theoretic Prognostics for Turbofan Engines: Conformalized Uncertainty, Censor-Aware Survival Modeling, and Cost-Optimal Control-Limit Maintenance**


**Remaining Useful Life(RUL) estimation, calibrated uncertainty, survival analysis, and an economic maintenance-decision layer on NASA C-MAPSS.**

![Project Figure](figures/figure.png)

---


A Decision-Focused Evaluation on NASA C-MAPSS Under Truncated Observation and Asymmetric Fleet Economics

## System Architecture

The following diagram illustrates the complete end-to-end
architecture of the proposed predictive maintenance framework.

```mermaid
flowchart TD
    A["NASA C-MAPSS Dataset<br/>FD001 · FD002 · FD003 · FD004"]
    B["Data Loading & EDA<br/>3 operating settings + 21 sensors"]
    C["Feature Engineering<br/>Regime clustering · Normalization<br/>Rolling mean · STD · Slope"]
    D["RUL Target Construction<br/>Piecewise-linear · 125-cycle cap"]

    A --> B --> C --> D

    D --> E["LightGBM RUL Regression<br/>Linear & naive baselines<br/>RMSE · PHM08"]
    D --> F["Quantile Regression<br/>5th · 50th · 95th percentiles"]
    F --> G["Conformalized Quantile Regression<br/>CQR calibration · 90% target coverage"]
    D --> H["Survival Analysis<br/>Cox Proportional Hazards<br/>Right-censoring · C-index"]

    E --> I["Decision Intelligence Layer"]
    G --> I
    H --> I

    I --> J["Asymmetric Maintenance Cost Model<br/>Planned removal vs. in-service failure"]
    J --> K["Control-Limit Policy<br/>Optimal safety margin τ*"]
    K --> L["Threshold Sweep & Sensitivity Analysis"]
    L --> M["Policy Evaluation<br/>Learned vs Fixed Interval vs Oracle"]

    M --> N["Economic Outcome<br/>~36% lower expected cost per engine<br/>Same 0% failure rate on FD001"]

## Why this project is different from a standard C-MAPSS regression exercise

Almost every public C-MAPSS project stops at "predict RUL, report RMSE." RMSE is not the quantity an
airline's maintenance organization actually optimizes for. An unplanned in-service engine failure
(AOG, flight delays/cancellations, secondary damage, emergency logistics) costs an order of magnitude
more than a scheduled removal — and a model that is "slightly better at RMSE" is not automatically
"better at reducing maintenance spend," because RMSE treats predicting 10 cycles too early and 10 cycles
too late as identical errors, when operationally they are not remotely the same.

This project closes the loop **from sensor data → RUL forecast → maintenance decision → dollars**:

| Layer | What it does | Why it's there |
|---|---|---|
| **Feature engineering** | Operating-regime clustering + within-regime normalization, rolling mean/std/slope features | Makes the harder multi-condition subsets (FD002/FD004) learnable at all |
| **Point RUL regression** | LightGBM, benchmarked vs. linear & naive baselines, RMSE + PHM08 score | Standard, comparable-to-literature baseline |
| **Uncertainty quantification** | Quantile regression + **Conformalized Quantile Regression (CQR)** | A point RUL number isn't actionable without a trustworthy interval; CQR gives a *provable*, distribution-free coverage guarantee |
| **Survival analysis** | Cox Proportional Hazards on time-varying covariates, concordance index | Treats still-flying engines as right-censored instead of discarding them; gives a full failure-probability-by-horizon curve |
| **Economic decision layer** | Explicit asymmetric cost model, control-limit policy, threshold sweep, oracle & fixed-interval baselines, cost-ratio sensitivity analysis | **The core contribution**: converts the forecast into a policy and quantifies its dollar value against the industry-standard baseline |

**Headline result:** on FD001, the learned sensor-driven maintenance policy cuts expected cost per engine
by **~36%** relative to a fixed-interval baseline, **at the same 0% in-service failure rate** — the saving
comes entirely from personalizing the removal point to each engine instead of using one conservative
fleet-wide age, cutting average wasted remaining life from ~81 cycles to ~34 cycles per engine. A
sensitivity sweep over the failure-to-planned cost ratio (3x to 25x) confirms this conclusion is robust,
not an artifact of one particular choice of dollar figures.

---

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation** (Saxena & Goebel, 2008), via the NASA Ames
Prognostics Data Repository. This is a high-fidelity, physics-based thermodynamic simulation of a
commercial turbofan — not a toy synthetic dataset — explicitly built by NASA for exactly this kind of
prognostics research. It ships four sub-experiments that factorially vary the number of operating
conditions (1 vs. 6) and fault modes (1 vs. 2):

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 248 | 249 | 6 | 2 |

Each row is one engine-operating-cycle: 3 operational settings + 21 sensor channels. Training
trajectories run engines to failure; test trajectories are truncated strictly before failure, with the
ground-truth RUL at truncation supplied separately — mirroring a real fleet where you must forecast from
whatever sensor history exists *today*.

### Getting the data

The raw text files are **already included** under `data/` in this repository for reproducibility. If you
need to re-fetch them from scratch:

```bash
bash scripts/download_data.sh
```

This tries a GitHub mirror of the canonical NASA files first, falling back to the official
`data.nasa.gov` distribution.

---

## Project structure

```
.
├── README.md
├── requirements.txt
├── data/                           # raw C-MAPSS train/test/RUL text files
├── scripts/
│   └── download_data.sh
├── src/                            # reusable, documented pipeline code
│   ├── data.py                     # loading, RUL labeling, schema
│   ├── features.py                 # regime clustering, normalization, rolling features
│   ├── models.py                   # point + quantile models, CQR calibration, metrics
│   ├── survival.py                 # survival-analysis utilities
│   └── cost_model.py               # asymmetric cost model, control-limit policy, sweeps
├── notebooks/
    └── rul_predictive_maintenance.ipynb   # the full, executed analysis (start here)

```

`src/` is deliberately separated from the notebook: every function is independently testable,
type-hinted, and documented with a docstring explaining *why* the method was chosen, not just what it
does — the pipeline is meant to be inspected and reused, not just run top-to-bottom once.

---

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh     # no-op if data/ is already populated
jupyter nbconvert --to notebook --execute --inplace notebooks/rul_predictive_maintenance.ipynb
```

Or just open `notebooks/rul_predictive_maintenance.ipynb` in Jupyter and run all cells — it is already
fully executed with all outputs and figures saved, so you can also just read it top to bottom without
re-running anything.

---

## Notebook contents

0. **Setup** — imports, reusable `src/` modules.
1. **Data loading & EDA** — lifetime distributions, raw sensor trajectories, identification of
   near-constant (uninformative) sensors.
2. **Feature engineering** — regime clustering + conditional normalization, rolling mean/std/slope
   features, sanity checks.
3. **Point RUL regression** — LightGBM vs. linear and naive baselines, engine-level cross-validation,
   RMSE + PHM08 score, official held-out test set evaluation.
4. **Uncertainty quantification** — quantile regression + Conformalized Quantile Regression, empirical
   coverage validation across all four subsets, visualized calibrated intervals.
5. **Survival-analysis reframing** — Cox Proportional Hazards on time-varying covariates, concordance
   index vs. the regression model, individual engine survival curves / failure-probability-by-horizon.
6. **Economic decision layer (cost model)** — the asymmetric planned-vs-failure cost function and the
   single-snapshot control-limit maintenance policy derived from it.
7. **Cost-optimal threshold sweep & policy comparison** — the headline result: learned policy vs.
   fixed-interval baseline vs. oracle, plus a robustness check across cost-ratio assumptions.
8. **Conclusions, limitations, and extensions** — stated honestly, including what would need real
   operator cost data and further modeling work before this would be production-ready.

---

## Key methodological choices (and why)

- **Piecewise-linear RUL target (capped at 125 cycles).** Early in an engine's life, sensors look nearly
  identical whether 200 or 130 cycles of life remain — the true uncapped target is not learnable from
  current sensor state alone. Capping converts the unlearnable early-life regime into a flat target,
  stabilizing training and matching the operationally relevant regime (nobody schedules maintenance 200
  cycles out). This is a standard, literature-established convention (Heimes, 2008), not an ad hoc choice.

- **Regime clustering + within-regime normalization for FD002/FD004.** These subsets cycle through 6
  distinct operating conditions; the same underlying degradation level produces very different raw
  sensor values depending on which regime the engine is in. Without this step, a model partly learns
  "which regime is this" instead of "how degraded is this engine."

- **Conformalized Quantile Regression, not raw quantile regression.** Quantile regression models alone
  have no guarantee their empirical coverage matches their nominal target. CQR (Romano, Patterson &
  Candès, 2019) adds a calibration step on held-out data that provably fixes this, regardless of whether
  the underlying model is well-calibrated — essential before handing an interval to a human scheduler.

- **Single-snapshot control-limit policy, not a simulated trajectory walk.** C-MAPSS test trajectories
  are *deliberately* truncated before failure — you only ever get one forecast per engine (made "as of
  today"). The policy therefore projects forward from that one forecast
  (`action_cycle = cycle_now + max(predicted_RUL - τ, 0)`) rather than trying to simulate "wait and watch
  the trajectory cross a threshold," which is a decision silently unavailable for most engines given the
  truncated data. Getting this right was the single most important correctness decision in the project —
  an earlier (wrong) formulation that tried to "walk" the truncated trajectory looking for a threshold
  crossing produced a policy that looked *worse* than the naive fixed-interval baseline, simply because it
  degenerated to "wait until predicted failure" for most engines. The fix is documented in
  `src/cost_model.py::decide_action_from_forecast`.

- **Cost-ratio sensitivity analysis, not a single dollar-figure claim.** The exact $15k/$150k/$300 figures
  are illustrative, industry-plausible placeholders, not sourced from one specific airline's cost
  accounting. The defensible claim is the qualitative one — the sensor-driven policy beats fixed-interval
  scheduling across a wide range of plausible cost-asymmetry assumptions — which Section 7's sweep
  verifies directly rather than asserting.

---

## Limitations (stated honestly)

- Dollar figures are illustrative placeholders; treat the *relative* conclusion, not the absolute
  dollar amount, as the result.
- The policy evaluation does not model real operational frictions: maintenance-bay slot availability,
  spare-parts logistics, or fleet-level (shared-capacity) scheduling constraints.
- The Cox Proportional Hazards model is demonstrated on FD001 only, with a hand-selected low-collinearity
  feature subset for convergence; a production system would extend to FD002/FD004 and relax the
  proportional-hazards assumption with a Random Survival Forest or a deep survival model.

## Future Extensions

- Fleet-level maintenance scheduling under shared maintenance-bay capacity constraints.
- End-to-end decision-focused learning: directly optimize a differentiable proxy for dollar cost instead
  of optimizing RMSE and separately tuning a threshold afterward (Wilder, Dilkina & Tambe, 2019;
  Elmachtoub & Grigas, 2022).
- Random Survival Forest / DeepSurv extension of Section 5 to the multi-condition, multi-fault-mode
  subsets, and to produce calibrated horizon-probability curves without the Normal-approximation
  shortcut used in Section 5's final visualization.

---

## References

- A. Saxena, K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics
  Data Repository.
- Y. Romano, E. Patterson, E. Candès (2019). *Conformalized Quantile Regression*, NeurIPS.
- R. E. Barlow, L. Hunter (1960). *Optimum Preventive Maintenance Policies*, Operations Research.
- A. K. S. Jardine, D. Lin, D. Banjevic (2006). *A review on machinery diagnostics and prognostics
  implementing condition-based maintenance*, Mechanical Systems and Signal Processing.
- F. O. Heimes (2008). *Recurrent neural networks for remaining useful life estimation*, PHM08.
- B. Wilder, B. Dilkina, M. Tambe (2019). *Melding the Data-Decisions Pipeline: Decision-Focused Learning
  for Combinatorial Optimization*, AAAI.
- A. N. Elmachtoub, P. Grigas (2022). *Smart "Predict, then Optimize"*, Management Science.
