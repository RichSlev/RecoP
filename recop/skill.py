"""
recop.skill - scoring helpers (step 06) and the optional FluxPulse (Nguyen et al. 2025) inputs.

FluxPulse is read from precomputed files only (site_config.FLUXPULSE):
  reco_csv      TIMESTAMP_START, RECO_pulse  (-9999 = missing)
  windows_csv   SOP, EOP                     (FluxPulse's own pulse windows)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recop import paths as P

MISSING = -9999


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
    src = P.FLUXPULSE_RECO_CSV
    if src is None or not Path(src).exists():
        return pd.Series(np.nan, index=index)
    g = pd.read_csv(src, usecols=lambda c: c in ("TIMESTAMP_START", "RECO_pulse"))
    if "RECO_pulse" not in g:
        return pd.Series(np.nan, index=index)
    g.index = pd.to_datetime(g["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")
    v = g["RECO_pulse"].replace(MISSING, np.nan)
    return v[~v.index.duplicated()].reindex(index)


def fluxpulse_windows(index: pd.DatetimeIndex):
    src = P.FLUXPULSE_WINDOWS_CSV
    if src is None or not Path(src).exists():
        return None
    w = pd.read_csv(src, parse_dates=["SOP", "EOP"])
    m = pd.Series(False, index=index)
    for r in w.itertuples():
        m |= (index >= r.SOP) & (index <= r.EOP)
    return m
