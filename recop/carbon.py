"""
recop.carbon - carbon missed by the temperature-only partitioning (step 07).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from recop.style import G_C_PER_HALFHOUR


def window_mask(index: pd.DatetimeIndex, pulses: pd.DataFrame) -> pd.Series:
    win = pd.Series(False, index=index)
    for p in pulses.itertuples():
        win |= (index >= p.pulse_active_start) & (index <= p.pulse_active_end)
    return win


def missed_carbon(index: pd.DatetimeIndex, recop: pd.Series, reichstein: pd.Series, pulses: pd.DataFrame):
    """(summary, per year, per pulse) of R_eco(p) - Reichstein 2005 inside the windows, in g C m-2."""
    win = window_mask(index, pulses)
    diff = (recop.reindex(index) - reichstein.reindex(index)).to_numpy(float)
    missed = pd.Series(np.where(win.to_numpy() & np.isfinite(diff), diff, 0.0) * G_C_PER_HALFHOUR, index=index)
    std = reichstein.reindex(index) * G_C_PER_HALFHOUR
    total_std, total_missed = float(std.sum()), float(missed.sum())
    win_std = float(std[win].sum())

    yrs = pd.DataFrame({"reichstein_gC_m2": std.groupby(index.year).sum(),
                        "missed_gC_m2": missed.groupby(index.year).sum(),
                        "reichstein_coverage": std.notna().groupby(index.year).mean()})
    yrs["pct_missed"] = 100 * yrs["missed_gC_m2"] / yrs["reichstein_gC_m2"].replace(0, np.nan)
    yrs.index.name = "year"

    per = []
    for p in pulses.sort_values("pulse_id").itertuples():
        m = (index >= p.pulse_active_start) & (index <= p.pulse_active_end)
        per.append({"pulse_id": int(p.pulse_id), "SOP": p.pulse_active_start, "EOP": p.pulse_active_end,
                    "missed_gC_m2": float(missed[m].sum()), "reichstein_in_window_gC_m2": float(std[m].sum()),
                    "reichstein_coverage": float(std[m].notna().mean()) if m.any() else np.nan,
                    "recop_coverage": float(recop.reindex(index)[m].notna().mean()) if m.any() else np.nan})
    per = pd.DataFrame(per)
    per["pct_of_window"] = 100 * per["missed_gC_m2"] / per["reichstein_in_window_gC_m2"].replace(0, np.nan)

    years = (index.max() - index.min()).days / 365.25
    summ = pd.DataFrame([{
        "record_start": f"{index.min():%Y-%m-%d}", "record_end": f"{index.max():%Y-%m-%d}", "years": years,
        "n_pulses": len(per), "reichstein_total_gC_m2": total_std, "missed_gC_m2": total_missed,
        "pct_of_record": 100 * total_missed / total_std if total_std else np.nan,
        "pct_of_windows": 100 * total_missed / win_std if win_std else np.nan,
        "mean_pct_per_pulse": float(per["pct_of_window"].mean()),
        "median_missed_per_pulse_gC_m2": float(per["missed_gC_m2"].median()),
        "reichstein_coverage_record": float(std.notna().mean())}])
    return summ, yrs, per
