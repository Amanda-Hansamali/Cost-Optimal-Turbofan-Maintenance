"""
features.py
-----------
Feature engineering for C-MAPSS RUL regression.

Design rationale
-----------------
Raw sensor readings at a single cycle are noisy snapshots of a slowly
evolving latent degradation state. A PhD-quality feature set should exploit
the *time-series* structure rather than treat each cycle as i.i.d.:

  1. Operating-condition normalization: FD002/FD004 contain six distinct
     operating regimes (combinations of altitude/Mach/throttle). A sensor
     reading of 642.5 means something different at regime A vs regime B.
     We cluster the 3 operational settings into regimes with k-means and
     z-normalize sensors *within* each regime, which is the standard fix
     used in the top C-MAPSS leaderboard solutions (Li et al. 2018; Zheng
     et al. 2017) and is essential for FD002/FD004 to be learnable at all.
  2. Rolling statistics (mean/std over a trailing window): smooths sensor
     noise and exposes the *trend*, which carries more degradation signal
     than the instantaneous value.
  3. Rolling slope (finite-difference trend over a window): directly
     estimates the local degradation rate, i.e. d(sensor)/d(cycle).
  4. Cycle number itself (operational age) - a weak but real baseline signal
     since engines have roughly similar failure-time distributions.
"""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans

from .data import SENSOR_COLS, SETTING_COLS


def fit_regime_clusters(train_df: pd.DataFrame, n_regimes: int) -> KMeans:
    km = KMeans(n_clusters=n_regimes, n_init=10, random_state=0)
    km.fit(train_df[SETTING_COLS])
    return km


def assign_regime(df: pd.DataFrame, km: KMeans) -> pd.DataFrame:
    out = df.copy()
    out["regime"] = km.predict(out[SETTING_COLS])
    return out


def regime_normalize(df: pd.DataFrame, stats: pd.DataFrame | None = None,
                      sensor_cols=SENSOR_COLS):
    """Z-normalize sensors within each operating regime.

    If `stats` (a DataFrame of per-regime mean/std, fit on train) is given,
    apply those stats to `df` (use this for the test set to avoid leakage).
    Otherwise fit stats on `df` itself and return both the normalized frame
    and the fitted stats.
    """
    out = df.copy()
    fit_mode = stats is None
    if fit_mode:
        stats = out.groupby("regime")[sensor_cols].agg(["mean", "std"])

    for col in sensor_cols:
        means = out["regime"].map(stats[(col, "mean")])
        stds = out["regime"].map(stats[(col, "std")]).replace(0, 1.0)
        out[col] = (out[col] - means) / stds

    if fit_mode:
        return out, stats
    return out


def add_rolling_features(df: pd.DataFrame, sensor_cols=SENSOR_COLS,
                          windows=(5, 20)) -> pd.DataFrame:
    """Add trailing rolling mean/std/slope per unit, per sensor, per window.
    Must be called on data already sorted by (unit, cycle)."""
    out = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    grouped = out.groupby("unit")

    new_cols = {}
    for w in windows:
        for col in sensor_cols:
            roll = grouped[col].rolling(window=w, min_periods=1)
            new_cols[f"{col}_rmean{w}"] = roll.mean().reset_index(level=0, drop=True)
            new_cols[f"{col}_rstd{w}"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
            # local slope: (value_t - value_{t-w}) / w  (degradation rate proxy)
            shifted = grouped[col].shift(w)
            new_cols[f"{col}_slope{w}"] = ((out[col] - shifted) / w).fillna(0.0)

    out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
    return out


def build_feature_matrix(df: pd.DataFrame, km: KMeans, sensor_cols=SENSOR_COLS,
                          windows=(5, 20), norm_stats: pd.DataFrame | None = None):
    """End-to-end feature pipeline. Returns (features_df, norm_stats).
    Pass `norm_stats` (fit on train) when transforming held-out/test data."""
    df = assign_regime(df, km)
    if norm_stats is None:
        df, norm_stats = regime_normalize(df, sensor_cols=sensor_cols)
    else:
        df = regime_normalize(df, stats=norm_stats, sensor_cols=sensor_cols)
    df = add_rolling_features(df, sensor_cols=sensor_cols, windows=windows)
    return df, norm_stats


def feature_columns(sensor_cols=SENSOR_COLS, windows=(5, 20), include_settings=True):
    cols = list(sensor_cols)
    for w in windows:
        for col in sensor_cols:
            cols += [f"{col}_rmean{w}", f"{col}_rstd{w}", f"{col}_slope{w}"]
    cols += ["cycle", "regime"]
    if include_settings:
        cols += SETTING_COLS
    return cols
