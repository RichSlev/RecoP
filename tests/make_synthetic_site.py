"""
make_synthetic_site.py - write a small synthetic dryland site (3 years, half-hourly) with known Birch pulses,
so anyone can run the whole pipeline without real data.

    python tests/make_synthetic_site.py <folder>        (default: tests/synthetic_site_data)

Writes, in the FLUXNET layout the pipeline expects:
  flux.csv               FLUXNET-style half-hourly file (-9999 = missing)
  gauge.csv              datetime, rain_mm (tower gauge; includes a 6-week gap)
  fluxpulse_reco.csv     a stand-in FluxPulse Reco series (TIMESTAMP_START, RECO_pulse)
  fluxpulse_windows.csv  stand-in FluxPulse windows (SOP, EOP)
The "truth": Reco = R0 exp(0.06 (Ts - 24)) (0.55 + 0.03 SWC) x (1 + P e^(-t/9 h) + C e^(-t/60 h)) after rain
on dry soil, P and C growing with the length of the dry spell. Night NEE = Reco + noise; 55% of night
half-hours are flagged as gap-filled (QC 1). This tests the code, not the science.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7


def main(out: Path):
    rng = np.random.default_rng(SEED)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.date_range("2018-01-01", "2020-12-31 23:30", freq="30min")
    n = len(t)
    doy = t.dayofyear.to_numpy()
    hour = (t.hour + t.minute / 60).to_numpy()

    # light, temperature
    sun = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    ppfd = 2000 * sun * rng.uniform(0.6, 1.0, n)
    night = (ppfd < 10).astype(int)
    ts = 24 + 3 * np.sin(2 * np.pi * (doy - 30) / 365) + 3 * np.sin(2 * np.pi * (hour - 9) / 24)
    ts_deep = 24 + 3 * np.sin(2 * np.pi * (doy - 45) / 365)

    # rain: storms mostly in two wet seasons
    rain = np.zeros(n)
    wet = ((doy >= 70) & (doy <= 150)) | ((doy >= 280) & (doy <= 350))
    starts = np.flatnonzero(rng.random(n) < np.where(wet, 1 / (48 * 5), 1 / (48 * 40)))
    for s in starts:
        dur = rng.integers(2, 8)
        rain[s:s + dur] += rng.gamma(1.6, 3.2) / dur
    # soil water bucket (% volume) and dry-spell clock
    swc = np.empty(n)
    v, pulses = 10.0, []
    for i in range(n):
        v = min(10 + (v - 10) * np.exp(-1 / (48 * 6)) + 0.9 * rain[i], 36)
        swc[i] = v
        if rain[i] > 0 and rain[max(0, i - 12):i + 1].sum() >= 5 and (not pulses or i - pulses[-1] > 48 * 4):
            pulses.append(i)
    # dry-spell length before each pulse (days since the last >= 2 mm day)
    daily = pd.Series(rain, index=t).resample("D").sum()
    reco_mult = np.ones(n)
    for i in pulses:
        d = t[i].normalize()
        prev = daily.loc[:d - pd.Timedelta(days=1)]
        last_wet = prev[prev >= 2].index.max() if (prev >= 2).any() else prev.index.min()
        dry_days = (d - last_wet).days
        size = min(1.0, dry_days / 40)
        if size < 0.2:
            continue
        h = (np.arange(n - i) * 0.5)
        reco_mult[i:] += size * (3.0 * np.exp(-h / 9) + 1.0 * np.exp(-h / 60)) * (h < 24 * 8)

    reco = 1.1 * np.exp(0.06 * (ts - 24)) * (0.55 + 0.03 * swc) * reco_mult
    gpp = (0.02 * ppfd * 18 / (0.02 * ppfd + 18)) * np.clip((swc - 9) / 15, 0.05, 1)
    nee = reco - gpp + rng.normal(0, 0.15 + 0.2 * reco)
    qc = np.where(rng.random(n) < 0.55, 1, 0)
    et_mm = (0.02 + 0.25 * np.clip((swc - 10) / 20, 0, 1)) * sun * rng.uniform(0.7, 1.3, n)
    le = et_mm * 2.45e6 / 1800
    reco_nt = 1.1 * np.exp(0.06 * (ts - 24)) * 0.9
    p_era = pd.Series(rain, index=t).rolling(24, min_periods=1).mean().to_numpy() * 0.5

    flux = pd.DataFrame({
        "TIMESTAMP_START": t.strftime("%Y%m%d%H%M").astype("int64"),
        "TIMESTAMP_END": (t + pd.Timedelta(minutes=30)).strftime("%Y%m%d%H%M").astype("int64"),
        "NIGHT": night, "PPFD_IN": ppfd, "P_F": p_era, "LE_CORR": le, "LE_F_MDS_QC": 0,
        "NEE_VUT_REF": nee, "NEE_VUT_REF_QC": qc, "RECO_NT_VUT_REF": reco_nt,
        "GPP_DT_VUT_REF": gpp + rng.normal(0, 0.8, n),
        "TS_F_MDS_3": ts, "TS_F_MDS_3_QC": 0, "TS_F_MDS_5": ts_deep, "TS_F_MDS_5_QC": 0,
        "SWC_F_MDS_3": swc, "SWC_F_MDS_3_QC": 0, "SWC_F_MDS_2": swc * 0.9 + 1, "SWC_F_MDS_2_QC": 0,
    })
    gap = (t >= "2020-02-01") & (t < "2020-03-15")       # a 6-week instrument gap
    flux.loc[gap, ["NEE_VUT_REF", "LE_CORR"]] = -9999
    flux.round(5).to_csv(out / "flux.csv", index=False)
    g = pd.DataFrame({"datetime": t.strftime("%Y-%m-%d %H:%M:%S"), "rain_mm": rain.round(3)})
    g.loc[(t >= "2019-06-01") & (t < "2019-07-15"), "rain_mm"] = np.nan
    g.to_csv(out / "gauge.csv", index=False)

    fp = reco_nt * np.where(reco_mult > 1.3, 1.6, 1.0)
    fpo = flux[["TIMESTAMP_START", "NEE_VUT_REF", "NEE_VUT_REF_QC", "NIGHT", "RECO_NT_VUT_REF"]].copy()
    fpo["RECO_pulse"] = fp.round(5)            # FluxPulse's own output carries the FLUXNET columns too
    fpo.round(5).to_csv(out / "fluxpulse_reco.csv", index=False)
    sop = [t[i].normalize() + pd.Timedelta(days=1) for i in pulses[::2]]
    sop += list(pd.to_datetime(["2018-08-10", "2019-01-20", "2020-08-05"]))      # windows with no rain
    pd.DataFrame({"SOP": [s.strftime("%Y-%m-%d") for s in sop],
                  "EOP": [(s + pd.Timedelta(days=5)).strftime("%Y-%m-%d") for s in sop]}).to_csv(
        out / "fluxpulse_windows.csv", index=False)
    print(f"Synthetic site written to {out} ({n:,} half-hours, {len(pulses)} rain events >= 5 mm / 6 h)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "synthetic_site_data")
