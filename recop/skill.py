"""
recop.skill - scoring helpers (step 06) and thin wrappers around the FluxPulse inputs (recop.fluxpulse).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from recop import fluxpulse as FP


def score(o, p):
    """R², RMSE and n on paired finite values."""
    o, p = np.asarray(o, float), np.asarray(p, float)
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok], p[ok]
    if len(o) < 3:
        return np.nan, np.nan, int(len(o))
    return (float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)), float(np.sqrt(np.mean((o - p) ** 2))),
            int(len(o)))


def nightly_score(f: pd.DataFrame, mask, col: str, min_n: int):
    """R² of nightly means on the rows `mask` (night_key = noon to noon; nights with >= min_n measured half-hours)."""
    d = f.loc[mask, ["nee_measured", col, "night_key"]].dropna()
    g = d.groupby("night_key").agg(o=("nee_measured", "mean"), p=(col, "mean"), n=("nee_measured", "size"))
    g = g[g["n"] >= min_n]
    return score(g["o"].to_numpy(float), g["p"].to_numpy(float))


def fluxpulse_series(index: pd.DatetimeIndex) -> pd.Series:
    """FluxPulse RECO_pulse on `index`."""
    return FP.read_reco(index)


def fluxpulse_windows(index: pd.DatetimeIndex, night: pd.Series | None = None):
    """True inside FluxPulse's own windows (its sunrise-to-sunrise day rule); None if there is no windows file."""
    return FP.window_mask(index, night)
