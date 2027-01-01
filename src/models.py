"""
models.py
---------
Point-prediction and uncertainty-quantified RUL models.

Why uncertainty quantification matters here (not a decoration):
A maintenance scheduler cannot act on a point estimate alone. "Predicted RUL
= 40 cycles" means something very different if the true 90% interval is
[35, 45] vs [5, 90]. We therefore fit quantile regressors (LightGBM with the
pinball/quantile loss) for a grid of quantiles, then *conformalize* them
(Conformalized Quantile Regression, Romano, Patterson & Candes 2019) on a
held-out calibration split so the resulting intervals have a distribution-
free, finite-sample marginal coverage guarantee -- not just "whatever the
model's quantile loss happened to produce."
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import lightgbm as lgb


@dataclass
class QuantileModelSet:
    quantiles: list[float]
    models: dict[float, lgb.LGBMRegressor] = field(default_factory=dict)
    conformal_offsets: dict[str, float] | None = None  # set after calibration

    def fit(self, X: pd.DataFrame, y: np.ndarray, **lgb_kwargs):
        for q in self.quantiles:
            m = lgb.LGBMRegressor(
                objective="quantile", alpha=q,
                n_estimators=lgb_kwargs.pop("n_estimators", 400),
                learning_rate=lgb_kwargs.pop("learning_rate", 0.05),
                num_leaves=lgb_kwargs.pop("num_leaves", 31),
                min_child_samples=lgb_kwargs.pop("min_child_samples", 40),
                subsample=lgb_kwargs.pop("subsample", 0.8),
                colsample_bytree=lgb_kwargs.pop("colsample_bytree", 0.8),
                random_state=0, verbose=-1,
            )
            m.fit(X, y)
            self.models[q] = m
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> pd.DataFrame:
        preds = {f"q{int(q*100):02d}": self.models[q].predict(X) for q in self.quantiles}
        return pd.DataFrame(preds, index=X.index).clip(lower=0)

    def calibrate_conformal(self, X_cal: pd.DataFrame, y_cal: np.ndarray,
                             lo_q: float, hi_q: float, alpha_target: float = 0.1):
        """Conformalized Quantile Regression (CQR).
        For a nominal (lo_q, hi_q) interval, compute the conformity scores
        E_i = max(lo_hat(x_i) - y_i, y_i - hi_hat(x_i)) on a calibration set,
        then widen the raw interval by the (1-alpha) empirical quantile of E.
        This guarantees marginal coverage >= 1 - alpha_target regardless of
        whether the underlying quantile model is well-calibrated.
        """
        lo_hat = self.models[lo_q].predict(X_cal)
        hi_hat = self.models[hi_q].predict(X_cal)
        scores = np.maximum(lo_hat - y_cal, y_cal - hi_hat)
        n = len(scores)
        level = np.clip(np.ceil((n + 1) * (1 - alpha_target)) / n, 0, 1)
        q_hat = np.quantile(scores, level)
        if self.conformal_offsets is None:
            self.conformal_offsets = {}
        self.conformal_offsets[f"{lo_q}_{hi_q}"] = float(q_hat)
        return q_hat

    def predict_conformal_interval(self, X: pd.DataFrame, lo_q: float, hi_q: float):
        key = f"{lo_q}_{hi_q}"
        if self.conformal_offsets is None or key not in self.conformal_offsets:
            raise RuntimeError("Call calibrate_conformal() for this (lo_q, hi_q) pair first.")
        q_hat = self.conformal_offsets[key]
        lo = np.clip(self.models[lo_q].predict(X) - q_hat, 0, None)
        hi = np.clip(self.models[hi_q].predict(X) + q_hat, 0, None)
        return lo, hi


def empirical_coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y_true >= lo) & (y_true <= hi)))


def fit_point_model(X: pd.DataFrame, y: np.ndarray, **kwargs) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(
        n_estimators=kwargs.get("n_estimators", 500),
        learning_rate=kwargs.get("learning_rate", 0.05),
        num_leaves=kwargs.get("num_leaves", 31),
        min_child_samples=kwargs.get("min_child_samples", 40),
        subsample=kwargs.get("subsample", 0.8),
        colsample_bytree=kwargs.get("colsample_bytree", 0.8),
        random_state=0, verbose=-1,
    )
    m.fit(X, y)
    return m


# ---- Standard C-MAPSS evaluation metrics ----

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def phm08_score(y_true, y_pred) -> float:
    """The official PHM08 challenge asymmetric scoring function. Penalizes
    late predictions (predicting more RUL than truth -> overrun risk) more
    heavily than early ones, reflecting the same early-vs-late asymmetry as
    our explicit dollar cost model, but as a single dimensionless score used
    throughout the C-MAPSS literature for benchmarking comparability."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(s))
