"""
data.py
-------
Loading, schema definitions, and RUL-labeling utilities for the NASA C-MAPSS
Turbofan Engine Degradation Simulation dataset.

Dataset reference:
  A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation
  Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research Center,
  Moffett Field, CA.

Each sub-dataset (FD001-FD004) contains:
  - train_FDxxx.txt : run-to-failure trajectories (multiple engines, each run
                      until failure)
  - test_FDxxx.txt  : truncated trajectories (engine is still operating at
                      the last recorded cycle)
  - RUL_FDxxx.txt   : ground-truth remaining useful life (in cycles) for each
                      test engine at the point the trajectory was truncated
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import pandas as pd

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Sensors that are constant (or near-constant) in FD001/FD003 (single operating
# condition) and carry no prognostic information -> safe to drop as a baseline
# feature-selection step. Derived empirically (std ~ 0 after normalization);
# see notebook Section 2 for the data-driven confirmation on each subset.
CONST_SENSORS_SINGLE_COND = [
    "sensor_1", "sensor_5", "sensor_6", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19",
]


@dataclass
class CMAPSSDataset:
    """Container for one FD subset (train/test/RUL + metadata)."""
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    rul_test: pd.Series          # ground truth RUL at truncation point, indexed by unit
    n_conditions: int
    n_fault_modes: int


def _read_raw(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(ALL_COLS)]
    df.columns = ALL_COLS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def add_rul_train(df: pd.DataFrame) -> pd.DataFrame:
    """For training trajectories (run-to-failure), RUL at cycle t is simply
    (max_cycle_for_unit - t). This is the textbook C-MAPSS labeling scheme."""
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df


def load_subset(fd: str) -> CMAPSSDataset:
    """fd in {'FD001','FD002','FD003','FD004'}"""
    meta = {
        "FD001": dict(n_conditions=1, n_fault_modes=1),
        "FD002": dict(n_conditions=6, n_fault_modes=1),
        "FD003": dict(n_conditions=1, n_fault_modes=2),
        "FD004": dict(n_conditions=6, n_fault_modes=2),
    }[fd]

    train = add_rul_train(_read_raw(DATA_DIR / f"train_{fd}.txt"))
    test = _read_raw(DATA_DIR / f"test_{fd}.txt")
    rul_test = pd.read_csv(DATA_DIR / f"RUL_{fd}.txt", sep=r"\s+", header=None,
                            engine="python")[0]
    rul_test.index = rul_test.index + 1  # 1-indexed by unit number
    rul_test.name = "RUL"

    return CMAPSSDataset(
        name=fd, train=train, test=test, rul_test=rul_test, **meta
    )


def clip_rul(df: pd.DataFrame, cap: int = 125, col: str = "RUL") -> pd.DataFrame:
    """Piecewise-linear RUL target (Heimes 2008; widely used C-MAPSS convention).

    Rationale: early in an engine's life, degradation has not really begun, so
    the *true* physical RUL target is not learnable from sensor data alone
    (sensors look identical whether an engine has 200 or 130 cycles left).
    Capping RUL at a ceiling converts the (unlearnable) early-life regime into
    a flat target, which both stabilizes training and matches the real
    maintenance-relevant regime: nobody schedules maintenance 200 cycles out,
    what matters operationally is discriminating "failing soon" engines.
    """
    out = df.copy()
    out[col] = out[col].clip(upper=cap)
    return out


def last_cycle_per_unit(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the final observed row for each unit (used for the test
    set, where we only get to make one prediction per engine: "how much RUL
    is left right now", at the last available sensor reading)."""
    return df.sort_values("cycle").groupby("unit", as_index=False).tail(1).reset_index(drop=True)
