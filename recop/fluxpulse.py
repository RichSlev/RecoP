"""
recop.fluxpulse - the optional FluxPulse (Nguyen et al., 2025) inputs, read the same way by every step.

FluxPulse is never run by RecoP. Its outputs for the site are made beforehand with the official notebook
(tools/rerun_fluxpulse.py runs github.com/ngocnguyen99/FluxPulse unchanged) and named in site_config.FLUXPULSE:
  reco_csv      FluxPulse's half-hourly output: TIMESTAMP_START, RECO_pulse (and, from the notebook, Time)
  windows_csv   FluxPulse's pulse windows: SOP, EOP (dates)

FluxPulse's day runs from sunrise to sunrise: its column Time is the calendar date, except that night half-hours
before noon belong to the previous date (time_adjust() in the notebook). A pulse covers every half-hour whose Time
is in [SOP, EOP]. That rule is applied here, once, for every step; Time is taken from the FluxPulse output when it
is there, otherwise rebuilt from the FLUXNET NIGHT flag.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recop import paths as P

MISSING = -9999


def _ts(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.99:
        return pd.to_datetime(num.round().astype("Int64").astype(str), format="%Y%m%d%H%M", errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def _read_output(cols: tuple[str, ...]) -> pd.DataFrame | None:
    """FluxPulse output indexed by TIMESTAMP_START. Duplicate timestamps with different values stop the run."""
    src = P.FLUXPULSE_RECO_CSV
    if src is None or not Path(src).exists():
        return None
    g = pd.read_csv(src, usecols=lambda c: c in ("TIMESTAMP_START", *cols), low_memory=False)
    g.index = _ts(g.pop("TIMESTAMP_START"))
    num = g.select_dtypes("number").columns
    g[num] = g[num].mask(g[num] == MISSING)
    dup = g.index.duplicated(keep=False)
    if dup.any():
        differ = g[dup].groupby(level=0).nunique(dropna=False).gt(1).any(axis=1)
        if differ.any():
            raise SystemExit(f"FluxPulse output {Path(src).name}: {int(differ.sum())} timestamps appear more than once "
                             f"with different values (e.g. {differ[differ].index[0]}) - fix the file first.")
        g = g[~g.index.duplicated()]
    return g.sort_index()


def read_reco(index: pd.DatetimeIndex) -> pd.Series:
    """FluxPulse RECO_pulse on `index` (NaN where missing or when FluxPulse is not set)."""
    g = _read_output(("RECO_pulse",))
    if g is None or "RECO_pulse" not in g:
        return pd.Series(np.nan, index=index, name="RECO_pulse")
    return g["RECO_pulse"].reindex(index)


def read_windows() -> pd.DataFrame | None:
    """FluxPulse windows sorted by SOP: fp_id (1..n), SOP, EOP (dates)."""
    src = P.FLUXPULSE_WINDOWS_CSV
    if src is None or not Path(src).exists():
        return None
    w = pd.read_csv(src)
    w = pd.DataFrame({"SOP": pd.to_datetime(w["SOP"]).dt.normalize(), "EOP": pd.to_datetime(w["EOP"]).dt.normalize()})
    w = w.sort_values("SOP").reset_index(drop=True)
    w.insert(0, "fp_id", np.arange(1, len(w) + 1))
    return w


def fluxpulse_day(index: pd.DatetimeIndex, night: pd.Series | None = None) -> pd.Series:
    """FluxPulse's day (sunrise to sunrise) for each half-hour of `index`."""
    g = _read_output(("Time",))
    if g is not None and "Time" in g:
        day = pd.to_datetime(g["Time"], errors="coerce").dt.normalize().reindex(index)
        if day.notna().any():
            return day
    if night is None:
        f = pd.read_csv(P.FLUXNET_CSV, usecols=["TIMESTAMP_START", "NIGHT"])
        f.index = _ts(f.pop("TIMESTAMP_START"))
        night = f["NIGHT"][~f.index.duplicated()].reindex(index)
    day = pd.Series(index.normalize(), index=index)
    morning_night = (np.asarray(night) == 1) & (index.hour < 12)
    day[morning_night] -= pd.Timedelta(days=1)
    return day


def window_mask(index: pd.DatetimeIndex, night: pd.Series | None = None) -> pd.Series | None:
    """True for half-hours inside a FluxPulse window (FluxPulse day in [SOP, EOP]); None if no windows file."""
    w = read_windows()
    if w is None:
        return None
    day = fluxpulse_day(index, night)
    m = pd.Series(False, index=index)
    for r in w.itertuples():
        m |= (day >= r.SOP) & (day <= r.EOP)
    return m


def window_table(index: pd.DatetimeIndex, night: pd.Series | None = None) -> pd.DataFrame | None:
    """fp_id, SOP, EOP, start (first half-hour of the window), end (last half-hour + 30 min), on `index`."""
    w = read_windows()
    if w is None:
        return None
    day = fluxpulse_day(index, night)
    starts, ends = [], []
    for r in w.itertuples():
        inside = index[((day >= r.SOP) & (day <= r.EOP)).to_numpy()]
        starts.append(inside.min() if len(inside) else r.SOP)
        ends.append(inside.max() + pd.Timedelta(minutes=30) if len(inside) else r.EOP + pd.Timedelta(days=1))
    w["start"], w["end"] = starts, ends
    return w
