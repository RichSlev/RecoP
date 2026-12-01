"""
check_fluxpulse.py - audit the FluxPulse (Nguyen et al., 2025) inputs and every FluxPulse number RecoP reports.

Run after run_all.py, from the RecoP folder. Independent of the pipeline's own FluxPulse code (recop.fluxpulse) on
purpose: it re-derives everything from the files.

    python tests/check_fluxpulse.py

Writes tests/fluxpulse_check_output/fluxpulse_check.txt (the full report) and per-window tables, next to this
script. Reads only; changes nothing else.

What is checked, and against what
  The reference is the official FluxPulse code (github.com/ngocnguyen99/FluxPulse,
  scripts/Application-new-site-RF-one-site.ipynb). There:
    - a "day" (column Time) runs from sunrise to sunrise: night half-hours before noon belong to the previous date;
    - SOP and EOP are such days; the pulse covers every half-hour whose Time is in [SOP, EOP];
    - RECO_pulse = RECO_NT_VUT_REF x correction_factor, only on measured half-hours (NEE_VUT_REF_QC = 0) of pulse days;
      correction_factor(day k) = [q98(NEE) / q98(RECO_NT) over days 0-1] x exp(b) x exp(-b k);
      if the per-pulse fit fails, the factor is the same on every day (no decay);
    - everywhere else RECO_pulse = RECO_NT_VUT_REF.

  1  Files            columns, time range, duplicate timestamps, the windows file as written
  2  Alignment        FluxPulse output vs the FLUXNET file, half-hour by half-hour, at lags -4..+4
  3  Day convention   which half-hours FluxPulse corrected vs the window rule each RecoP step uses
  4  Correction       RECO_pulse / RECO_NT vs correction_factor; decay or constant per window; size of the factors
  5  Skill            nightly-mean R², recomputed from scratch, vs skill_nightly.csv (step 06)
  6  Detection        matched / unmatched windows, rain support, first-24-h response, vs step 11 / 12 outputs
  7  Rain input       annual gauge vs P_ERA vs P_F
  8  RF classifier    number of input features vs the features step 09 gives it
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import paths as P  # noqa: E402
from recop.config import PATHS  # noqa: E402

MISSING = -9999
MIN_NIGHT_N = 4          # step 06: nights with >= 4 measured half-hours
MIN_OBS_24H = 12         # step 12: measured night half-hours needed for a window / baseline mean
PRE_EVENT_H = 72
TOL = 1e-4

# Which FluxPulse files to check:
#   "existing" = the files site_config.FLUXPULSE points at
#   "rerun"    = the official rerun made by tools/rerun_fluxpulse.py (data/external/fluxpulse/official_rerun/)
# A command-line argument overrides this:  python tests\\check_fluxpulse.py rerun
SOURCE = "existing"
SOURCE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("existing", "rerun") else SOURCE
if SOURCE == "rerun":
    _rr = P.ROOT / "data" / "external" / "fluxpulse" / "official_rerun"
    FP_RECO, FP_WINDOWS = _rr / f"official_{P.SITE_ID}.csv", _rr / f"official_windows_{P.SITE_ID}.csv"
else:
    FP_RECO, FP_WINDOWS = P.FLUXPULSE_RECO_CSV, P.FLUXPULSE_WINDOWS_CSV
OUT = Path(__file__).resolve().parent / ("fluxpulse_check_output" + ("_rerun" if SOURCE == "rerun" else ""))
OUT.mkdir(parents=True, exist_ok=True)
LINES: list[str] = []
FLAGS: list[str] = []
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)


def out(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def head(s):
    out("\n" + "=" * 100)
    out(s)
    out("=" * 100)


def mark(ok, msg):
    tag = {True: "PASS ", False: "FAIL ", None: "INFO "}[ok]
    out(f"{tag} {msg}")
    if ok is False:
        FLAGS.append(msg)


def to_ts(s: pd.Series) -> pd.Series:
    """FLUXNET integer timestamps (YYYYMMDDHHMM) or ISO strings -> datetime."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.99:
        return pd.to_datetime(num.round().astype("Int64").astype(str), format="%Y%m%d%H%M", errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def frac_equal(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    ok = a.notna() & b.notna()
    if not ok.any():
        return np.nan, 0
    return float((np.abs(a[ok] - b[ok]) <= TOL * np.maximum(1, np.abs(b[ok]))).mean()), int(ok.sum())


def r2_rmse(o, p):
    o, p = np.asarray(o, float), np.asarray(p, float)
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok], p[ok]
    if len(o) < 3:
        return np.nan, np.nan, len(o)
    return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2), np.sqrt(np.mean((o - p) ** 2)), len(o)


def nightly(obs: pd.Series, pred: pd.Series, mask: pd.Series) -> dict:
    """R² of nightly means (noon-to-noon nights with >= MIN_NIGHT_N measured half-hours), as step 06."""
    m = mask & obs.notna() & pred.notna()
    d = pd.DataFrame({"o": obs[m], "p": pred[m], "k": (obs.index[m] - pd.Timedelta(hours=12)).normalize()})
    g = d.groupby("k").agg(o=("o", "mean"), p=("p", "mean"), n=("o", "size"))
    g = g[g.n >= MIN_NIGHT_N]
    r2, rmse, n = r2_rmse(g.o, g.p)
    return {"R2": r2, "RMSE": rmse, "nights": n, "mean_obs": g.o.mean(), "mean_pred": g.p.mean()}


# =====================================================================================================
def main():
    out(f"check_fluxpulse.py   site {P.SITE_ID}   outputs {P.OUT_DIR}   FluxPulse files: {SOURCE}")
    if not P.HAS_FLUXPULSE:
        raise SystemExit("COMPARE_NGUYEN is False or FLUXPULSE is None in site_config.py - nothing to check.")

    # ---------------------------------------------------------------------------------------------
    head("1  FILES")
    # ---------------------------------------------------------------------------------------------
    out(f"FluxPulse output : {FP_RECO}")
    out(f"FluxPulse windows: {FP_WINDOWS}")
    out(f"FLUXNET (step 00): {P.FLUXNET_CSV}")
    k = pd.read_csv(FP_RECO, low_memory=False)
    num = k.select_dtypes("number").columns
    k[num] = k[num].mask(k[num] == MISSING)
    want = ["TIMESTAMP_START", "TIMESTAMP_END", "Time_full", "Time", "Hour", "NIGHT", "NEE_VUT_REF",
            "NEE_VUT_REF_QC", "RECO_NT_VUT_REF", "RECO_pulse", "correction_factor", "pulse_cluster", "P_ERA",
            "Daily_EF", "GPP_NT_VUT_REF"]
    out(f"rows {len(k):,}, columns {k.shape[1]}")
    out("columns of interest: " + ", ".join(f"{c}{'' if c in k else ' (MISSING)'}" for c in want))
    other = [c for c in k.columns if c not in want]
    out(f"other columns ({len(other)}): {', '.join(other[:40])}{' ...' if len(other) > 40 else ''}")
    for c in ("TIMESTAMP_START", "RECO_pulse", "RECO_NT_VUT_REF", "NEE_VUT_REF", "NEE_VUT_REF_QC", "NIGHT"):
        if c not in k:
            raise SystemExit(f"FluxPulse output has no {c} column - cannot continue.")

    k["ts"] = to_ts(k["TIMESTAMP_START"])
    mark(k["ts"].notna().all(), f"TIMESTAMP_START parses for every row ({k['ts'].isna().sum()} unparsed)")
    out(f"time range {k['ts'].min()} -> {k['ts'].max()}")
    step = k["ts"].drop_duplicates().sort_values().diff().dropna()
    mark(bool((step == pd.Timedelta(minutes=30)).mean() > 0.99),
         f"half-hourly grid ({(step == pd.Timedelta(minutes=30)).mean():.1%} of steps are 30 min)")

    dup = k["ts"].duplicated(keep=False)
    n_dup_ts = k.loc[dup, "ts"].nunique()
    out(f"duplicate timestamps: {n_dup_ts:,} timestamps appear more than once ({int(dup.sum()):,} rows)")
    if n_dup_ts:
        g = k.loc[dup].groupby("ts")
        differ = g["RECO_pulse"].nunique(dropna=False) > 1
        mark(not differ.any(), f"duplicate rows carry the same RECO_pulse ({int(differ.sum()):,} timestamps differ; "
                               "RecoP keeps the FIRST row of each)")
        if differ.any():
            ex = k.loc[k["ts"].isin(differ[differ].index[:4]),
                       [c for c in ["ts", "Time", "NEE_VUT_REF_QC", "RECO_NT_VUT_REF", "RECO_pulse",
                                    "correction_factor"] if c in k]]
            out("examples:\n" + ex.to_string(index=False))
    else:
        mark(True, "no duplicate timestamps")

    raw = pd.read_csv(FP_WINDOWS, dtype=str)
    out(f"\nwindows file: {len(raw)} rows, columns {list(raw.columns)}")
    out("first rows as written:\n" + raw.head(5).to_string(index=False))
    for c in raw.columns:
        if c not in ("SOP", "EOP") and raw[c].nunique() > 1 and raw[c].nunique() < len(raw):
            out(f"INFO  column {c} has {raw[c].nunique()} distinct values: {raw[c].unique()[:10]} "
                "(a site column would mean windows from several sites)")
    w = pd.DataFrame({"SOP": pd.to_datetime(raw["SOP"]), "EOP": pd.to_datetime(raw["EOP"])})
    has_time = ((w.SOP != w.SOP.dt.normalize()) | (w.EOP != w.EOP.dt.normalize())).any()
    out(f"SOP/EOP carry a clock time: {bool(has_time)} (FluxPulse writes dates)")
    w["SOP_d"], w["EOP_d"] = w.SOP.dt.normalize(), w.EOP.dt.normalize()
    w = w.sort_values("SOP_d").reset_index(drop=True)
    w["fp_id"] = np.arange(1, len(w) + 1)
    w["days"] = (w.EOP_d - w.SOP_d).dt.days + 1
    mark(bool((w.EOP_d >= w.SOP_d).all()), "every EOP is on or after its SOP")
    ovl = (w.SOP_d.iloc[1:].to_numpy() <= w.EOP_d.iloc[:-1].to_numpy()).sum()
    mark(ovl == 0, f"windows do not overlap ({ovl} overlaps)")
    inside = (w.SOP_d >= k.ts.min().normalize()) & (w.EOP_d <= k.ts.max().normalize())
    mark(bool(inside.all()), f"all windows fall inside the FluxPulse output's time range ({int((~inside).sum())} outside)")
    out(f"window length (days, SOP..EOP inclusive): min {w.days.min()}, median {w.days.median():.0f}, "
        f"max {w.days.max()}, total {w.days.sum()}")
    # ambiguous day/month: parsed month vs a day-first parse
    try:
        alt = pd.to_datetime(raw["SOP"], dayfirst=True)
        n_amb = int((alt.dt.normalize() != pd.to_datetime(raw["SOP"]).dt.normalize()).sum())
        out(f"INFO  SOP dates that change if read day-first: {n_amb} (0 = ISO dates, no ambiguity)")
    except Exception:
        pass

    # ---------------------------------------------------------------------------------------------
    head("2  ALIGNMENT WITH THE FLUXNET FILE")
    # ---------------------------------------------------------------------------------------------
    fcols = ["TIMESTAMP_START", "NEE_VUT_REF", "NEE_VUT_REF_QC", "RECO_NT_VUT_REF", "NIGHT", "P_ERA", "P_F"]
    f = pd.read_csv(P.FLUXNET_CSV, usecols=lambda c: c in fcols, low_memory=False)
    fnum = f.select_dtypes("number").columns
    f[fnum] = f[fnum].mask(f[fnum] == MISSING)
    f["ts"] = to_ts(f["TIMESTAMP_START"])
    f = f.drop_duplicates("ts").set_index("ts").sort_index()
    grid = pd.date_range(f.index.min(), f.index.max(), freq="30min")
    f = f.reindex(grid)
    kk = k.drop_duplicates("ts", keep="first").set_index("ts").reindex(grid)
    rows = []
    for lag in range(-4, 5):
        a, n_a = frac_equal(kk["NEE_VUT_REF"], f["NEE_VUT_REF"].shift(lag))
        b, n_b = frac_equal(kk["RECO_NT_VUT_REF"], f["RECO_NT_VUT_REF"].shift(lag))
        rows.append({"lag_halfhours": lag, "NEE_equal": a, "n_NEE": n_a, "RECO_NT_equal": b, "n_RECO_NT": n_b})
    lag_t = pd.DataFrame(rows)
    out(lag_t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best = int(lag_t.loc[lag_t.NEE_equal.idxmax(), "lag_halfhours"])
    mark(best == 0 and lag_t.loc[lag_t.lag_halfhours == 0, "NEE_equal"].iloc[0] > 0.99,
         f"FluxPulse NEE matches FLUXNET NEE at lag 0 (best lag {best})")
    r0 = lag_t.loc[lag_t.lag_halfhours == 0, "RECO_NT_equal"].iloc[0]
    mark(bool(r0 > 0.99), f"FluxPulse RECO_NT_VUT_REF matches FLUXNET at lag 0 ({r0:.4f} equal)")
    qc0, _ = frac_equal(kk["NEE_VUT_REF_QC"], f["NEE_VUT_REF_QC"])
    ni0, _ = frac_equal(kk["NIGHT"], f["NIGHT"])
    mark(bool(qc0 > 0.99 and ni0 > 0.99), f"NEE_VUT_REF_QC and NIGHT match ({qc0:.4f}, {ni0:.4f} equal)")
    if "Time_full" in k:
        tf = pd.to_datetime(k["Time_full"], errors="coerce")
        off = ((tf - k["ts"]).dt.total_seconds() / 60).round().value_counts().head(3)
        out(f"Time_full minus TIMESTAMP_START (minutes, most common): {off.to_dict()} "
            "(0 = FluxPulse ran on TIMESTAMP_START, 30 = on TIMESTAMP_END)")

    # ---------------------------------------------------------------------------------------------
    head("3  DAY CONVENTION: WHICH HALF-HOURS ARE IN A FLUXPULSE WINDOW")
    # ---------------------------------------------------------------------------------------------
    idx = kk.index
    if "Time" in kk:
        fday = pd.Series(pd.to_datetime(kk["Time"], errors="coerce").dt.normalize().to_numpy(), index=idx)
        src = "FluxPulse's own Time column"
    else:
        hour = idx.hour + idx.minute / 60
        fday = pd.Series(idx.normalize(), index=idx)
        fday[(kk["NIGHT"] == 1) & (hour < 12)] -= pd.Timedelta(days=1)
        src = "reconstructed (no Time column): night half-hours before noon -> previous date"
    out(f"FluxPulse day: {src}")
    cal = pd.Series(idx.normalize(), index=idx)
    morning_night = (kk["NIGHT"] == 1) & (idx.hour < 12)
    out(f"night half-hours before noon whose FluxPulse day = previous date: "
        f"{(fday[morning_night] == cal[morning_night] - pd.Timedelta(days=1)).mean():.1%}; "
        f"all other half-hours whose day = calendar date: {(fday[~morning_night] == cal[~morning_night]).mean():.1%}")

    def window_mask(rule: str) -> pd.Series:
        m = pd.Series(False, index=idx)
        for r in w.itertuples():
            if rule == "own":
                m |= (fday >= r.SOP_d) & (fday <= r.EOP_d)
            elif rule == "steps06_09":      # index >= SOP & index <= EOP (EOP read as 00:00)
                m |= (idx >= r.SOP) & (idx <= r.EOP)
            elif rule == "steps11_12":      # [SOP, EOP + 1 day)
                m |= (idx >= r.SOP_d) & (idx < r.EOP_d + pd.Timedelta(days=1))
        return m

    M = {r: window_mask(r) for r in ("own", "steps06_09", "steps11_12")}
    meas = kk["NEE_VUT_REF_QC"] == 0
    corrected = meas & kk["RECO_pulse"].notna() & kk["RECO_NT_VUT_REF"].notna() & (
        np.abs(kk["RECO_pulse"] - kk["RECO_NT_VUT_REF"]) > TOL * np.maximum(1, np.abs(kk["RECO_NT_VUT_REF"])))
    out(f"half-hours FluxPulse changed (RECO_pulse != RECO_NT): {int(corrected.sum()):,}")
    t = []
    for r, m in M.items():
        t.append({"window rule": r, "half-hours in windows": int(m.sum()),
                  "measured night half-hours": int((m & meas & (kk.NIGHT == 1)).sum()),
                  "% of changed half-hours inside": 100 * (corrected & m).sum() / max(1, corrected.sum()),
                  "% of measured half-hours inside that were changed": 100 * (corrected & m).sum() / max(1, (m & meas).sum())})
    out(pd.DataFrame(t).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    mark(bool((corrected & ~M["own"]).sum() == 0),
         f"no half-hour is changed outside FluxPulse's own windows ({int((corrected & ~M['own']).sum())} are)")
    lost = int((corrected & ~M["steps06_09"]).sum())
    extra = int((M["steps11_12"] & ~M["own"]).sum())
    out(f"INFO  rules used before RecoP 1.0.0 (now replaced by FluxPulse's own rule in recop/fluxpulse.py): steps 06/09 "
        f"left out {lost:,} corrected half-hours; steps 11/12 added {extra:,} half-hours outside FluxPulse's windows")

    per = []
    for r in w.itertuples():
        own = M["own"] & (fday >= r.SOP_d) & (fday <= r.EOP_d)
        ch = corrected & own
        per.append({"fp_id": r.fp_id, "SOP": r.SOP_d.date(), "EOP": r.EOP_d.date(), "days": r.days,
                    "first_half_hour": idx[own].min() if own.any() else pd.NaT,
                    "last_half_hour": idx[own].max() if own.any() else pd.NaT,
                    "first_changed": idx[ch].min() if ch.any() else pd.NaT,
                    "last_changed": idx[ch].max() if ch.any() else pd.NaT,
                    "n_changed": int(ch.sum()),
                    "n_measured_not_changed": int((own & meas & ~corrected).sum())})
    per = pd.DataFrame(per)
    per.to_csv(OUT / "windows_extent.csv", index=False)
    out("\nper window (own rule); first/last_changed = first/last half-hour FluxPulse actually corrected:")
    out(per.to_string(index=False))
    nchg0 = per[per.n_changed == 0]
    out(f"INFO  windows FluxPulse did not correct (it corrects windows longer than 2 days only): {len(nchg0)} "
        f"{nchg0.fp_id.tolist()}")

    # ---------------------------------------------------------------------------------------------
    head("4  CORRECTION MECHANICS")
    # ---------------------------------------------------------------------------------------------
    ratio = (kk["RECO_pulse"] / kk["RECO_NT_VUT_REF"]).where(corrected)
    if "correction_factor" in kk:
        cf = kk["correction_factor"].where(corrected)
        e, n = frac_equal(ratio, cf)
        mark(bool(e > 0.99), f"RECO_pulse / RECO_NT = correction_factor on changed half-hours ({e:.4f} of {n:,})")
    else:
        cf = ratio
        out("INFO  no correction_factor column; using RECO_pulse / RECO_NT")
    out(f"correction factor on changed half-hours: median {cf.median():.2f}, 90th pct {cf.quantile(.9):.2f}, "
        f"max {cf.max():.2f}; share > 3: {(cf > 3).mean():.1%}, > 10: {(cf > 10).mean():.1%}")
    nm_in = M["own"] & ~meas & kk["RECO_pulse"].notna()
    e, n = frac_equal(kk["RECO_pulse"][nm_in], kk["RECO_NT_VUT_REF"][nm_in])
    out(f"INFO  gap-filled half-hours inside windows left at RECO_NT (FluxPulse design): {e:.1%} of {n:,}")
    out(f"INFO  changed half-hours that are night: {(corrected & (kk.NIGHT == 1)).sum():,}, "
        f"day: {(corrected & (kk.NIGHT != 1)).sum():,}")

    dec = []
    for r in w.itertuples():
        m = corrected & (fday >= r.SOP_d) & (fday <= r.EOP_d)
        if not m.any():
            continue
        d = cf[m].groupby(fday[m]).agg(["median", "min", "max"])
        within = float((d["max"] - d["min"]).max())
        vals = d["median"].to_numpy()
        const = len(vals) > 1 and np.allclose(vals, vals[0], rtol=1e-6)
        b = -np.log(vals[1:] / vals[:-1]) if len(vals) > 1 else np.array([np.nan])
        dec.append({"fp_id": r.fp_id, "SOP": r.SOP_d.date(), "days_corrected": len(vals),
                    "factor_day0": vals[0], "factor_last": vals[-1], "factor_max": vals.max(),
                    "constant_over_days": const, "implied_b_per_day": float(np.nanmedian(b)) if len(vals) > 1 else np.nan,
                    "factor_varies_within_a_day": within > 1e-6})
    dec = pd.DataFrame(dec)
    dec.to_csv(OUT / "windows_correction_factor.csv", index=False)
    out("\ncorrection factor per window (one value per FluxPulse day expected):")
    out(dec.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if len(dec):
        n_const = int(dec.constant_over_days.sum())
        mark(n_const == 0, f"factors decay day by day ({n_const} of {len(dec)} windows have the SAME factor every day "
                           "= FluxPulse's fallback branch, e.g. the per-pulse fit failed or scipy's t / curve_fit "
                           "was not imported in the script)")
        mark(not dec.factor_varies_within_a_day.any(), "one factor per day within each window")

    # ---------------------------------------------------------------------------------------------
    head("5  SKILL, RECOMPUTED FROM SCRATCH (nightly means of measured night NEE)")
    # ---------------------------------------------------------------------------------------------
    obs = f["NEE_VUT_REF"].where((f["NIGHT"] == 1) & (f["NEE_VUT_REF_QC"] == 0))
    series = {"RECO_NT_VUT_REF": f["RECO_NT_VUT_REF"], "RECO_pulse": kk["RECO_pulse"].reindex(grid)}
    ours_win = pd.Series(False, index=grid)
    rp = PATHS["reco_p_csv"]
    if rp.exists():
        r = pd.read_csv(rp, parse_dates=["TIMESTAMP_START"]).drop_duplicates("TIMESTAMP_START").set_index(
            "TIMESTAMP_START").reindex(grid)
        for c in ("RECO_P_UNSEEN", "RECO_P_CV", "RECO_BASE_CV"):
            if c in r:
                series[c] = r[c]
        if "in_model_window" in r:
            ours_win = r["in_model_window"].fillna(False).astype(bool)
    Mg = {kname: v.reindex(grid).fillna(False).astype(bool) for kname, v in M.items()}
    subsets = {"whole record": pd.Series(True, index=grid), "our windows": ours_win,
               "FP windows, steps 06/09 rule": Mg["steps06_09"], "FP windows, FluxPulse's own rule": Mg["own"],
               "outside both": ~ours_win & ~Mg["own"]}
    rows = []
    for sname, sm in subsets.items():
        for c, s in series.items():
            rows.append({"subset": sname, "series": c, **nightly(obs, s, sm)})
    sk = pd.DataFrame(rows)
    sk.to_csv(OUT / "skill_recomputed.csv", index=False)
    out("each series on its own nights:")
    out(sk.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    common = pd.concat(series, axis=1).notna().all(axis=1)
    rows = []
    for sname, sm in subsets.items():
        for c, s in series.items():
            rows.append({"subset": sname, "series": c, **nightly(obs, s, sm & common)})
    out("\nall series on the same half-hours:")
    out(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if SOURCE == "rerun":
        out("\nINFO  rerun files: step 06 / step 11 outputs were made from the existing files, so they are not compared")
    elif PATHS["skill_csv"].exists():
        s6 = pd.read_csv(PATHS["skill_csv"]).set_index("column")
        out("\nstep 06 (skill_nightly.csv) vs recomputed:")
        for col, key in (("RECO_NT_VUT_REF", "RECO_NT_VUT_REF"), ("fluxpulse", "RECO_pulse"),
                         ("RECO_P_UNSEEN", "RECO_P_UNSEEN")):
            if col not in s6.index or key not in series:
                continue
            rec_w = sk[(sk.subset == "whole record") & (sk.series == key)].R2.iloc[0]
            mark(abs(s6.loc[col, "R2 nightly whole record"] - rec_w) < 0.002,
                 f"{col}: whole record {s6.loc[col, 'R2 nightly whole record']:.3f} vs recomputed {rec_w:.3f}")
        if "fluxpulse" in s6.index:
            got = s6.loc["fluxpulse", "R2 nightly pulse windows"]
            a = sk[(sk.subset == "FP windows, steps 06/09 rule") & (sk.series == "RECO_pulse")].R2.iloc[0]
            b = sk[(sk.subset == "FP windows, FluxPulse's own rule") & (sk.series == "RECO_pulse")].R2.iloc[0]
            mark(abs(got - b) < 0.002, f"FluxPulse in its windows: step 06 {got:.3f} = recomputed with FluxPulse's own "
                                       f"rule {b:.3f} (the pre-1.0 rule gave {a:.3f})")

    # ---------------------------------------------------------------------------------------------
    head("6  DETECTION COMPARISON")
    # ---------------------------------------------------------------------------------------------
    pul = pd.read_csv(PATHS["pulses_csv"])
    for c in ("onset", "offset", "pulse_active_start", "pulse_active_end"):
        if c in pul:
            pul[c] = pd.to_datetime(pul[c])
    S = pd.DataFrame({"id": pul["pulse_id"], "start": pul["pulse_active_start"],
                      "end": pul["pulse_active_end"] + pd.Timedelta(minutes=30), "onset": pul["onset"]})
    F_rules = {"steps 11/12 rule": pd.DataFrame({"id": w.fp_id, "start": w.SOP_d, "end": w.EOP_d + pd.Timedelta(days=1)}),
               "FluxPulse's own rule": pd.DataFrame({"id": per.fp_id, "start": per.first_half_hour,
                                                     "end": per.last_half_hour + pd.Timedelta(minutes=30)})}

    def match(S, F):
        ms, mf = set(), set()
        for s in S.itertuples():
            ov = (F.end.clip(upper=s.end) - F.start.clip(lower=s.start)).dt.total_seconds() > 0
            if ov.any():
                ms.add(s.id)
                mf |= set(F.id[ov])
        return ms, mf

    gauge = pd.read_csv(P.GAUGE_CSV, usecols=["datetime", "P_RAIN_1_1_1"])
    gauge["datetime"] = pd.to_datetime(gauge["datetime"])
    rain = gauge.drop_duplicates("datetime").set_index("datetime")["P_RAIN_1_1_1"].reindex(grid)
    rain6 = rain.fillna(0).rolling("6h").sum()
    era = f["P_ERA"] if "P_ERA" in f else f.get("P_F", pd.Series(np.nan, index=grid))
    era6 = era.fillna(0).rolling("6h").sum()

    for rname, F in F_rules.items():
        ms, mf = match(S, F)
        out(f"[{rname}] ours: {len(S)} pulses, {len(ms)} matched, {len(S) - len(ms)} ours only | "
            f"FluxPulse: {len(F)} windows, {len(mf)} matched, {len(F) - len(mf)} FluxPulse only")
    F = F_rules["FluxPulse's own rule"]
    ms, mf = match(S, F)
    sw = P.OUT_DIR / "method_comparison" / "all_windows.csv"
    if sw.exists() and SOURCE == "existing":
        a = pd.read_csv(sw)
        if "method_key" in a and "matched" in a:
            n11 = int(a[(a.method_key == "fluxpulse") & a.matched.astype(bool)].shape[0])
            mark(n11 == len(mf), f"step 11 matched FluxPulse windows {n11} = recomputed (own rule) {len(mf)}")

    rs = []
    for x in F.itertuples():
        lo, hi = x.start - pd.Timedelta(hours=24), x.start + pd.Timedelta(hours=24)
        g = rain.loc[lo:hi]
        rs.append({"fp_id": x.id, "start": x.start, "end": x.end, "matched": x.id in mf,
                   "gauge_missing_pct": round(100 * g.isna().mean()),
                   "gauge_max6h_mm": round(float(rain6.loc[lo:hi].max()), 1),
                   "gauge_total_mm_-30h_to_end": round(float(rain.loc[lo - pd.Timedelta(hours=6):x.end].sum()), 1),
                   "P_ERA_max6h_mm": round(float(era6.loc[lo:hi].max()), 1),
                   "P_ERA_total_mm_-30h_to_end": round(float(era.loc[lo - pd.Timedelta(hours=6):x.end].sum()), 1)})
    rs = pd.DataFrame(rs)
    rs.to_csv(OUT / "fluxpulse_windows_rain.csv", index=False)
    out("\nFluxPulse windows (own rule); max 6-h rain ending between 24 h before and 24 h after the start; "
        "totals from 30 h before the start to the end:")
    out(rs.to_string(index=False))
    un = rs[~rs.matched]
    out(f"\nFluxPulse-only windows: {len(un)}; gauge >50% missing: {int((un.gauge_missing_pct > 50).sum())}; "
        f"gauge >= 5 mm/6 h: {int((un.gauge_max6h_mm >= 5).sum())}; "
        f"P_ERA >= 5 mm/6 h: {int((un.P_ERA_max6h_mm >= 5).sum())}; "
        f"no gauge rain (< 0.2 mm) with gauge present: "
        f"{int(((un['gauge_total_mm_-30h_to_end'] < 0.2) & (un.gauge_missing_pct <= 50)).sum())}")

    # first-24-h response under each start convention
    nee_n = obs

    def first24(start, onset):
        a = nee_n.loc[start:start + pd.Timedelta(hours=24) - pd.Timedelta(minutes=30)].dropna()
        b = nee_n.loc[onset - pd.Timedelta(hours=PRE_EVENT_H):onset - pd.Timedelta(minutes=30)].dropna()
        return a.mean() - b.mean() if len(a) >= 1 and len(b) >= MIN_OBS_24H else np.nan

    ours24 = np.array([first24(s.start, s.onset) for s in S.itertuples()])
    conv = {"SOP 00:00 (steps 11/12)": [(r.SOP_d, r.SOP_d) for r in w.itertuples()],
            "first half-hour of FluxPulse's SOP day": [(x.first_half_hour, x.first_half_hour) for x in per.itertuples()],
            "first corrected half-hour": [(x.first_changed, x.first_changed) for x in per.itertuples()
                                          if pd.notna(x.first_changed)]}
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        mannwhitneyu = None
    out(f"\nfirst-24-h excess (mean measured night NEE in the first 24 h minus the {PRE_EVENT_H} h before), "
        f"median: ours {np.nanmedian(ours24):.2f} (n {np.isfinite(ours24).sum()})")
    for lab, se in conv.items():
        v = np.array([first24(a, b) for a, b in se])
        p = mannwhitneyu(ours24[np.isfinite(ours24)], v[np.isfinite(v)]).pvalue if mannwhitneyu and \
            np.isfinite(v).sum() > 2 else np.nan
        out(f"  FluxPulse starting at {lab:<40} median {np.nanmedian(v):.2f} (n {np.isfinite(v).sum()}), "
            f"Mann-Whitney p vs ours {p:.3f}")

    # ---------------------------------------------------------------------------------------------
    head("7  RAIN INPUT (annual totals, mm)")
    # ---------------------------------------------------------------------------------------------
    ann = pd.DataFrame({"gauge": rain.groupby(grid.year).sum(min_count=1),
                        "gauge_missing_pct": (100 * rain.isna().groupby(grid.year).mean()).round(),
                        "P_ERA": f["P_ERA"].groupby(grid.year).sum(min_count=1) if "P_ERA" in f else np.nan,
                        "P_F": f["P_F"].groupby(grid.year).sum(min_count=1) if "P_F" in f else np.nan})
    if "P_ERA" in kk:
        e, n = frac_equal(kk["P_ERA"], f["P_ERA"]) if "P_ERA" in f else (np.nan, 0)
        out(f"FluxPulse output P_ERA = FLUXNET P_ERA: {e:.4f} of {n:,} half-hours")
    out(ann.round(1).to_string())

    # ---------------------------------------------------------------------------------------------
    head("8  RF CLASSIFIER")
    # ---------------------------------------------------------------------------------------------
    rf = P.FLUXPULSE_RF_MODEL
    if rf is None or not Path(rf).exists():
        out("INFO  no classifier file given (site_config.FLUXPULSE['rf_model']) - skipped")
    else:
        try:
            from recop.fluxpulse_rf import load_compat
            clf = load_compat(str(rf))
            nf = getattr(clf, "n_features_in_", None)
            out(f"classifier: {type(clf).__name__}, {len(getattr(clf, 'estimators_', []))} trees, "
                f"n_features_in_ = {nf}, feature names: {list(getattr(clf, 'feature_names_in_', []))}")
            mark(nf == 10, f"step 09 (part D2) passes 10 features; the classifier expects {nf} "
                           "(the official notebook passes 9: no Mean_NEE)")
        except Exception as ex:
            out(f"INFO  could not load the classifier: {ex}")

    # ---------------------------------------------------------------------------------------------
    head("SUMMARY")
    # ---------------------------------------------------------------------------------------------
    if FLAGS:
        out(f"{len(FLAGS)} check(s) FAILED:")
        for x in FLAGS:
            out(f"  - {x}")
    else:
        out("Every check passed.")
    (OUT / "fluxpulse_check.txt").write_text("\n".join(LINES), encoding="utf-8")
    print(f"\nSaved: {OUT / 'fluxpulse_check.txt'} (+ csv tables in the same folder)")


if __name__ == "__main__":
    main()
