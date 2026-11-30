"""
11_detection_comparison.py - compare this study's pulse method with FluxPulse (Nguyen et al., 2025).

Reads existing inputs and pipeline outputs only (steps 01, 04, 05); changes nothing else.
All results go to <ROOT>/outputs/method_comparison/.

PART A  Figure S(a) - decay curves, replicating Nguyen et al.'s composite algorithm exactly
        (copied from their script via _poster_diagram_decay_curve_comparison.py):
          daily mean NEE_VUT_REF of measured half-hours (QC = 0, |NEE| < 30, day and night) per calendar day
          of each pulse; day index 1..N from SOP; at each day index the MAX across pulses; fit a*exp(-b*d).
        Additions so the comparison holds up:
          - fit only up to the last day on which >= CAP_MIN_FRACTION of each method's pulses still contribute
            (same cap for both methods); a lower panel shows the % of pulses contributing each day;
          - 95% bootstrap confidence intervals (resampling pulses with replacement) for each b and for the
            difference between them;
          - the manuscript's original fits (day 10 and day 8 caps, no bootstrap) are reported for reference.
PART B  Detection agreement - which pulses each method finds, matched by overlapping windows;
        rain support (tower gauge and ERA5) for every unmatched window; timeline figure.
PART C  Paired comparison of matched events (same rain event found by both methods):
          start relative to rain onset, duration, peak nighttime NEE, cumulative excess CO2 above the
          pre-event baseline. Wilcoxon signed-rank test per measure.
PART D  Carbon consequence - total pulse CO2 each method attributes, and annual Reco per method.
PART E  Prediction accuracy reference rows from step 09 (Table 4).

FIGURES (drawn at 17 cm print width; PNG at 600 dpi + PDF with editable text):
  Figure_3_detection_comparison  (a) timeline of both methods' windows vs gauge rain, (b) start minus rain onset,
                                 (c) duration for shared events, (d) gauge rain at the start of each window
  Figure_S_decay_and_excess      (a) decay replication + % of pulses contributing, (b) excess CO2 per shared event
  Captions for both, with the numbers filled in: Figure_3_caption_draft.txt

Run: F5 in Spyder (after steps 01-09 have run), or via run_pipeline.py.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
from recop import paths as P  # noqa: E402
P.require_fluxpulse("step 11")   # stops cleanly when site_config.FLUXPULSE is None
import recop.config  # noqa: E402,F401  sets P.OUT_DIR for the active variant (CWD_GAP_FILL)

# =============================================================================
# SETTINGS
# =============================================================================
CAP_MIN_FRACTION = 0.70      # fit decay only while >= 70% of each method's pulses contribute
MANUSCRIPT_CAPS = (10, 8)    # caps used by the original Fig. 3 script
MANUSCRIPT_B = {"this study": 0.226, "FluxPulse": 0.119}
N_BOOT = 2000
SEED = 42
TRIGGER_MM = 5.0             # rain trigger used by step 01 (6 h gauge sum)
RAIN_CHECK_HOURS = 24        # rain support: look from 24 h before to 24 h after a window's start
PRE_EVENT_HOURS = 72         # pre-event baseline: measured nighttime NEE in the 72 h before rain onset
MIN_NIGHT_OBS = 12           # minimum measured night half-hours for a baseline or window mean
UMOL_TO_GC = 12.011e-6       # g C per umol CO2
FP_BASE_COL = "RECO_NT_VUT_REF"   # FluxPulse's non-pulse Reco (column in the FluxPulse output or the FLUXNET file)
DISPLAY_MIN_PULSES = 2      # Fig. 3a: show composite points only for days with at least 2 pulses
RAIN_CAP_MM = 40            # timeline: rain bars capped here (larger values printed above the bar)
REPLOT_ONLY = False         # True = skip the analysis and only redraw the figures from the saved CSVs

OUT = P.OUT_DIR / "method_comparison"
OUT.mkdir(parents=True, exist_ok=True)
C = {"slevin": "#eb6834", "fluxpulse": "#2a78d6"}   # validated 2-colour set (colour-blind safe)
C_SLV, C_FP = C["slevin"], C["fluxpulse"]
LABEL = {"slevin": "This study", "fluxpulse": "FluxPulse (Nguyen et al., 2025)"}
pd.set_option("display.width", 250, "display.max_columns", 40)
warnings.filterwarnings("ignore", category=RuntimeWarning)

LOG: list[str] = []
def log(s=""):
    print(s, flush=True)
    LOG.append(str(s))

def parse_ts(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s.astype("int64").astype(str), format="%Y%m%d%H%M")
    return pd.to_datetime(s)

def model(x, a, b):
    return a * np.exp(-b * x)


# =============================================================================
# ANALYSIS (parts A-E)
# =============================================================================
def run_analysis():
    # =============================================================================
    # LOAD
    # =============================================================================
    log(f"STEP 08 - detection comparison   ROOT = {P.ROOT}\noutputs -> {OUT}\n")
    fx_cols = ["TIMESTAMP_START", "NEE_VUT_REF", "NEE_VUT_REF_QC", "NIGHT", "P_F", "RECO_NT_VUT_REF"]
    flux = pd.read_csv(P.FLUXNET_CSV, usecols=lambda c: c in fx_cols, na_values=-9999)
    flux["ts"] = parse_ts(flux["TIMESTAMP_START"])
    flux = flux.drop_duplicates("ts").set_index("ts").sort_index()
    nee = flux["NEE_VUT_REF"]
    night_meas = nee.where((flux["NEE_VUT_REF_QC"] == 0) & (flux["NIGHT"] == 1))

    gauge = pd.read_csv(P.GAUGE_CSV, usecols=["datetime", "P_RAIN_1_1_1"])
    gauge["datetime"] = pd.to_datetime(gauge["datetime"])
    rain = gauge.drop_duplicates("datetime").set_index("datetime")["P_RAIN_1_1_1"].sort_index()
    rain = rain.reindex(flux.index)                      # NaN = no gauge reading
    rain6 = rain.fillna(0).rolling("6h").sum()
    era5 = flux["P_F"] if "P_F" in flux else pd.Series(np.nan, index=flux.index)
    era5_6 = era5.fillna(0).rolling("6h").sum()

    pulses_csv = next(iter(sorted(P.OUT_DIR.rglob("precip_et_pulse_outputs_fluxnet_gauge/pulse_events.csv"))), None)
    if pulses_csv is None:
        raise SystemExit("pulse_events.csv not found - run step 01 first.")
    slv = pd.read_csv(pulses_csv)
    for c in ["onset", "offset", "pulse_active_start", "pulse_active_end"]:
        if c in slv:
            slv[c] = pd.to_datetime(slv[c])
    fp = pd.read_csv(P.FLUXPULSE_WINDOWS_CSV)
    fp["SOP"], fp["EOP"] = pd.to_datetime(fp["SOP"]), pd.to_datetime(fp["EOP"])
    fp = fp.sort_values("SOP").reset_index(drop=True)
    fp["fp_id"] = np.arange(1, len(fp) + 1)

    # windows: [start, end)  - ours end at the last half-hour + 30 min; FluxPulse SOP..EOP dates inclusive
    W = pd.concat([
        pd.DataFrame({"method": "slevin", "id": slv["pulse_id"], "start": slv["pulse_active_start"],
                      "end": slv["pulse_active_end"] + pd.Timedelta(minutes=30), "rain_onset": slv["onset"],
                      "sop_for_envelope": slv["pulse_active_start"], "eop_for_envelope": slv["pulse_active_end"]}),
        pd.DataFrame({"method": "fluxpulse", "id": fp["fp_id"], "start": fp["SOP"],
                      "end": fp["EOP"] + pd.Timedelta(days=1), "rain_onset": pd.NaT,
                      "sop_for_envelope": fp["SOP"], "eop_for_envelope": fp["EOP"]}),
    ], ignore_index=True)
    log(f"windows: this study {int((W.method == 'slevin').sum())}, FluxPulse {int((W.method == 'fluxpulse').sum())}")

    # Reco series (optional: parts C/D degrade gracefully if missing)
    def read_series(path: Path, cols: list[str]) -> pd.DataFrame:
        if not path.exists():
            log(f"  (missing {path.name})")
            return pd.DataFrame(index=flux.index)
        df = pd.read_csv(path, usecols=lambda c: c in ["TIMESTAMP_START", *cols], na_values=-9999)
        df["ts"] = parse_ts(df["TIMESTAMP_START"])
        return df.drop_duplicates("ts").set_index("ts").drop(columns="TIMESTAMP_START").reindex(flux.index)

    reco = pd.concat([
        read_series(P.OUT_DIR / "reco_p.csv", ["RECO_P"]),
        read_series(P.OUT_DIR / "reco_baseline.csv", ["RECO_BASE", "RECO_NO_PULSE"]),
        read_series(P.FLUXPULSE_RECO_CSV, ["RECO_pulse", FP_BASE_COL]).add_prefix("FP_"),
    ], axis=1)
    if f"FP_{FP_BASE_COL}" not in reco or reco[f"FP_{FP_BASE_COL}"].isna().all():
        reco[f"FP_{FP_BASE_COL}"] = flux.get(FP_BASE_COL, np.nan)
    reco["FLUXNET_RECO_NT_VUT_REF"] = flux.get("RECO_NT_VUT_REF", np.nan)

    # =============================================================================
    # PART A - decay envelope (Nguyen et al. algorithm) + day cap + bootstrap
    # =============================================================================
    log("\n" + "=" * 90 + "\nPART A - Figure 3a: composite decay (Nguyen et al. algorithm)\n" + "=" * 90)
    daily_src = nee.where((flux["NEE_VUT_REF_QC"] == 0) & (nee.abs() < 30))
    daily_mean = daily_src.groupby(daily_src.index.date).mean()

    def pulse_day_matrix(method: str) -> np.ndarray:
        """rows = pulses, columns = day index 1..max; value = daily mean NEE (Nguyen's definition)."""
        rows = []
        for _, r in W[W.method == method].iterrows():
            n_days = (r["eop_for_envelope"] - r["sop_for_envelope"]).days + 1      # as in Nguyen's script
            dates = pd.date_range(start=r["sop_for_envelope"], periods=n_days).date
            rows.append([daily_mean.get(d, np.nan) for d in dates])
        width = max(len(x) for x in rows)
        return np.array([x + [np.nan] * (width - len(x)) for x in rows], dtype=float)

    def fit_env(env: np.ndarray, cap: int):
        d = np.arange(1, len(env) + 1)
        ok = (d <= cap) & np.isfinite(env)
        if ok.sum() < 3:
            return np.nan, np.nan
        try:
            (a, b), _ = curve_fit(model, d[ok], env[ok], p0=[np.nanmax(env[ok]), 0.1], maxfev=20000)
            return a, b
        except Exception:
            return np.nan, np.nan

    M = {m: pulse_day_matrix(m) for m in ("slevin", "fluxpulse")}
    ENV = {m: np.nanmax(M[m], axis=0) for m in M}
    NCONTRIB = {m: np.sum(np.isfinite(M[m]), axis=0) for m in M}
    NPULSE = {m: M[m].shape[0] for m in M}

    def last_day_with_fraction(m, frac):
        ok = NCONTRIB[m] >= frac * NPULSE[m]
        return int(np.max(np.where(ok)[0]) + 1) if ok.any() else 1

    caps = {m: last_day_with_fraction(m, CAP_MIN_FRACTION) for m in M}
    CAP = max(3, min(caps.values()))
    log(f"day cap: last day with >= {CAP_MIN_FRACTION:.0%} of pulses contributing - this study day {caps['slevin']}, "
        f"FluxPulse day {caps['fluxpulse']} -> common cap = day {CAP}")

    env_tab = pd.DataFrame({"day_index": np.arange(1, max(len(ENV[m]) for m in M) + 1)})
    for m in M:
        env_tab[f"envelope_NEE_{m}"] = pd.Series(ENV[m])
        env_tab[f"n_pulses_{m}"] = pd.Series(NCONTRIB[m])
    env_tab.to_csv(OUT / "decay_envelope_points.csv", index=False)
    log(env_tab.head(12).to_string(index=False))

    log("\nOriginal fits (manuscript procedure, no cap rule, no bootstrap):")
    orig_rows = []
    for cap in MANUSCRIPT_CAPS:
        a_s, b_s = fit_env(ENV["slevin"], cap)
        a_f, b_f = fit_env(ENV["fluxpulse"], cap)
        orig_rows.append({"cap_day": cap, "b_this_study": round(b_s, 3), "b_FluxPulse": round(b_f, 3),
                          "matches_manuscript_0.226_0.119": bool(abs(b_s - 0.226) < 0.002 and abs(b_f - 0.119) < 0.002)})
    log(pd.DataFrame(orig_rows).to_string(index=False))

    sens_rows = []
    for cap in range(3, max(len(ENV[m]) for m in ENV) + 1):
        row = {"cap_day": cap}
        for m in ("slevin", "fluxpulse"):
            row[f"b_{m}"] = round(fit_env(ENV[m], cap)[1], 3)
            k = min(cap, len(NCONTRIB[m]))
            row[f"min_pulses_contributing_{m}"] = int(NCONTRIB[m][:k].min())
            row[f"pct_contributing_on_cap_day_{m}"] = round(100 * NCONTRIB[m][k - 1] / NPULSE[m]) if cap <= len(NCONTRIB[m]) else 0
        sens_rows.append(row)
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(OUT / "decay_b_by_cap_day.csv", index=False)
    log("\nPoint estimate of b for every cap day (how sensitive b is to where the fit stops):")
    log(sens.to_string(index=False))

    rng = np.random.default_rng(SEED)
    boot = {m: np.full(N_BOOT, np.nan) for m in M}
    boot_curves = {m: [] for m in M}
    xs = np.linspace(1, CAP, 60)
    for m in M:
        n = NPULSE[m]
        for i in range(N_BOOT):
            env_b = np.nanmax(M[m][rng.integers(0, n, n)], axis=0)
            a_b, b_b = fit_env(env_b, CAP)
            boot[m][i] = b_b
            if np.isfinite(b_b):
                boot_curves[m].append(model(xs, a_b, b_b))
    fit_cap = {m: fit_env(ENV[m], CAP) for m in M}
    diff = boot["slevin"] - boot["fluxpulse"]
    def ci(x):
        x = x[np.isfinite(x)]
        return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)
    dec_rows = []
    for m in M:
        lo, hi = ci(boot[m])
        dec_rows.append({"method": LABEL[m], "n_pulses": NPULSE[m], "cap_day": CAP, "a": fit_cap[m][0], "b_per_day": fit_cap[m][1],
                         "b_ci95_lo": lo, "b_ci95_hi": hi, "half_life_days": np.log(2) / fit_cap[m][1],
                         "boot_fits_ok": int(np.isfinite(boot[m]).sum())})
    lo, hi = ci(diff)
    p_one = float(np.mean(diff[np.isfinite(diff)] <= 0)) if np.isfinite(diff).any() else np.nan
    dec_rows.append({"method": "difference (this study - FluxPulse)", "n_pulses": np.nan, "cap_day": CAP, "a": np.nan,
                     "b_per_day": fit_cap["slevin"][1] - fit_cap["fluxpulse"][1], "b_ci95_lo": lo, "b_ci95_hi": hi,
                     "half_life_days": np.nan, "boot_fits_ok": int(np.isfinite(diff).sum())})
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(OUT / "decay_bootstrap_summary.csv", index=False)
    log(f"\nBootstrap ({N_BOOT} resamples of pulses, cap day {CAP}):")
    log(dec.round(3).to_string(index=False))
    log(f"share of bootstrap differences <= 0: {p_one:.3f} (one-sided bootstrap p for 'this study decays faster')")

    # =============================================================================
    # PART B - detection agreement + rain support
    # =============================================================================
    log("\n" + "=" * 90 + "\nPART B - detection agreement and rain support\n" + "=" * 90)
    S, F = W[W.method == "slevin"].copy(), W[W.method == "fluxpulse"].copy()
    pairs = []
    for _, s in S.iterrows():
        ov = (F["end"].clip(upper=s["end"]) - F["start"].clip(lower=s["start"])).dt.total_seconds()
        ov = ov.where(ov > 0)
        if ov.notna().any():
            j = ov.idxmax()
            pairs.append({"slevin_id": s["id"], "fp_id": F.loc[j, "id"], "overlap_h": ov[j] / 3600,
                          "n_fp_overlapping": int(ov.notna().sum())})
    pairs = pd.DataFrame(pairs, columns=["slevin_id", "fp_id", "overlap_h", "n_fp_overlapping"])
    matched_fp = set()
    for _, s in S.iterrows():
        ov = (F["end"].clip(upper=s["end"]) - F["start"].clip(lower=s["start"])).dt.total_seconds()
        matched_fp |= set(F.loc[ov > 0, "id"])
    W["matched"] = [(r.method == "slevin" and r.id in set(pairs.slevin_id)) or
                    (r.method == "fluxpulse" and r.id in matched_fp) for r in W.itertuples()]

    def rain_support(start: pd.Timestamp, end: pd.Timestamp) -> dict:
        a, b = start - pd.Timedelta(hours=RAIN_CHECK_HOURS), start + pd.Timedelta(hours=RAIN_CHECK_HOURS)
        g = rain.loc[a:b]
        miss = float(g.isna().mean() * 100) if len(g) else np.nan
        g6 = float(rain6.loc[a:b].max()) if len(g) else np.nan
        gtot = float(rain.loc[a:end].sum())
        e6 = float(era5_6.loc[a:b].max()) if era5.notna().any() else np.nan
        if miss > 50:
            status = "gauge missing"
        elif g6 >= TRIGGER_MM:
            status = f"rain >= {TRIGGER_MM:g} mm/6 h"
        elif gtot >= 0.2:
            status = "light rain only"
        else:
            status = "no rain"
        return {"gauge_max_6h_mm": round(g6, 1), "gauge_total_mm": round(gtot, 1), "gauge_missing_pct": round(miss),
                "era5_max_6h_mm": round(e6, 1), "rain_status": status}

    rs = pd.DataFrame([rain_support(r.start, r.end) for r in W.itertuples()])
    W = pd.concat([W.reset_index(drop=True), rs], axis=1)
    W["month"] = W["start"].dt.month
    n_s, n_f = len(S), len(F)
    log(f"this study: {n_s} pulses, {len(pairs)} overlap a FluxPulse window, {n_s - len(pairs)} found only by this study")
    log(f"FluxPulse : {n_f} windows, {len(matched_fp)} overlap one of ours, {n_f - len(matched_fp)} found only by FluxPulse")
    unm = W[~W.matched][["method", "id", "start", "end", "month", "gauge_max_6h_mm", "gauge_total_mm", "gauge_missing_pct",
                         "era5_max_6h_mm", "rain_status"]]
    unm.assign(method=unm.method.map(LABEL)).to_csv(OUT / "unmatched_windows_rain_support.csv", index=False)
    log("\nUnmatched windows and their rain support (gauge = tower rain gauge; ERA5 = FLUXNET P_F):")
    log(unm.assign(method=unm.method.map(LABEL)).to_string(index=False))
    log("\nRain status of unmatched FluxPulse windows:")
    log(W[(W.method == "fluxpulse") & ~W.matched]["rain_status"].value_counts().to_string())
    W.assign(method_key=W.method, method=W.method.map(LABEL)).drop(columns=["sop_for_envelope", "eop_for_envelope"]).to_csv(
        OUT / "all_windows.csv", index=False)
    pairs.to_csv(OUT / "matched_pairs.csv", index=False)

    # =============================================================================
    # PART C - paired comparison of matched events
    # =============================================================================
    log("\n" + "=" * 90 + "\nPART C - paired comparison of matched events\n" + "=" * 90)

    def window_metrics(start, end, onset) -> dict:
        nights = night_meas.loc[start:end - pd.Timedelta(minutes=30)]
        base = night_meas.loc[onset - pd.Timedelta(hours=PRE_EVENT_HOURS):onset - pd.Timedelta(minutes=30)]
        dur_s = (end - start).total_seconds()
        ok = nights.count() >= MIN_NIGHT_OBS and base.count() >= MIN_NIGHT_OBS
        excess = (nights.mean() - base.mean()) if ok else np.nan
        return {"start_minus_rain_onset_h": (start - onset).total_seconds() / 3600,
                "duration_d": dur_s / 86400,
                "peak_night_NEE": float(nights.max()) if nights.count() else np.nan,
                "pre_event_baseline_NEE": float(base.mean()) if base.count() >= MIN_NIGHT_OBS else np.nan,
                "mean_excess_night_NEE": excess,
                "cum_excess_CO2_gC_m2": excess * dur_s * UMOL_TO_GC if ok else np.nan}

    def model_excess(start, end, method) -> float:
        cols = ("RECO_P", "RECO_NO_PULSE") if method == "slevin" else ("FP_RECO_pulse", f"FP_{FP_BASE_COL}")
        if not all(c in reco for c in cols):
            return np.nan
        seg = reco.loc[start:end - pd.Timedelta(minutes=30), list(cols)].dropna()
        return float((seg[cols[0]] - seg[cols[1]]).sum() * 1800 * UMOL_TO_GC) if len(seg) else np.nan

    rows = []
    for _, pr in pairs.iterrows():
        s = S[S.id == pr.slevin_id].iloc[0]
        f = F[F.id == pr.fp_id].iloc[0]
        onset = s["rain_onset"]                      # same rain event -> same onset and baseline for both
        ms, mf = window_metrics(s.start, s.end, onset), window_metrics(f.start, f.end, onset)
        row = {"slevin_id": s.id, "fp_id": f.id, "rain_onset": onset}
        for k in ms:
            row[f"{k}__slevin"], row[f"{k}__fluxpulse"] = ms[k], mf[k]
        row["model_excess_gC_m2__slevin"] = model_excess(s.start, s.end, "slevin")
        row["model_excess_gC_m2__fluxpulse"] = model_excess(f.start, f.end, "fluxpulse")
        rows.append(row)
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "paired_comparison.csv", index=False)

    MEASURES = [("start_minus_rain_onset_h", "Start minus rain onset (h)"), ("duration_d", "Duration (days)"),
                ("peak_night_NEE", "Peak nighttime NEE (µmol m⁻² s⁻¹)"),
                ("cum_excess_CO2_gC_m2", "Cumulative excess CO₂ above pre-event baseline (g C m⁻²)")]
    tests = []
    for key, lab in MEASURES:
        a, b = paired[f"{key}__slevin"], paired[f"{key}__fluxpulse"]
        ok = a.notna() & b.notna()
        d = (a - b)[ok]
        try:
            p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and (d != 0).any() else np.nan
        except ValueError:
            p = np.nan
        tests.append({"key": key, "measure": lab, "n_pairs": int(ok.sum()), "median_this_study": a[ok].median(),
                      "median_FluxPulse": b[ok].median(), "median_difference": d.median(),
                      "diff_q25": d.quantile(0.25), "diff_q75": d.quantile(0.75), "wilcoxon_p": p})
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "paired_tests.csv", index=False)
    log(f"{len(paired)} matched events. Cumulative excess uses measured nighttime NEE: (mean in window - mean in the "
        f"{PRE_EVENT_HOURS} h before rain onset) x window length; both windows of a pair share the same baseline.")
    log(tests.round(3).to_string(index=False))

    # =============================================================================
    # PART D - carbon consequence
    # =============================================================================
    log("\n" + "=" * 90 + "\nPART D - carbon consequence\n" + "=" * 90)
    W["model_excess_gC_m2"] = [model_excess(r.start, r.end, r.method) for r in W.itertuples()]
    W["obs_cum_excess_gC_m2"] = [window_metrics(r.start, r.end, r.rain_onset if pd.notna(r.rain_onset) else r.start)
                                 ["cum_excess_CO2_gC_m2"] for r in W.itertuples()]
    cc = (W.groupby("method").agg(n_windows=("id", "size"), total_window_days=("end", lambda e: np.nan),
                                  model_pulse_CO2_gC_m2=("model_excess_gC_m2", "sum"),
                                  obs_pulse_CO2_gC_m2=("obs_cum_excess_gC_m2", "sum"),
                                  n_windows_with_obs_excess=("obs_cum_excess_gC_m2", "count")))
    cc["total_window_days"] = W.assign(d=(W.end - W.start).dt.total_seconds() / 86400).groupby("method")["d"].sum()
    cc.index = cc.index.map(LABEL)
    cc.to_csv(OUT / "carbon_consequence.csv")
    log("Pulse CO2 attributed by each method, summed over all its windows (model = own Reco minus own non-pulse Reco;"
        " obs = measured-night excess as in part C):")
    log(cc.round(2).to_string())

    ann_cols = [c for c in ["RECO_P", "RECO_NO_PULSE", "FP_RECO_pulse", f"FP_{FP_BASE_COL}", "FLUXNET_RECO_NT_VUT_REF"]
                if c in reco and reco[c].notna().any()]
    common = reco[ann_cols].dropna()
    ann = (common.groupby(common.index.year).sum() * 1800 * UMOL_TO_GC)
    ann["coverage_pct"] = common.groupby(common.index.year).size() / reco.groupby(reco.index.year).size() * 100
    if {"RECO_P", "RECO_NO_PULSE"} <= set(ann_cols):   # pulse = Reco minus the no-rain (dry) counterfactual
        ann["pulse_share_this_study_pct"] = (ann["RECO_P"] - ann["RECO_NO_PULSE"]) / ann["RECO_P"] * 100
    if {"FP_RECO_pulse", f"FP_{FP_BASE_COL}"} <= set(ann_cols):
        ann["pulse_share_FluxPulse_pct"] = (ann["FP_RECO_pulse"] - ann[f"FP_{FP_BASE_COL}"]) / ann["FP_RECO_pulse"] * 100
    ann.index.name = "year"
    ann.to_csv(OUT / "annual_reco_by_method.csv")
    log(f"\nAnnual Reco (g C m-2, summed over half-hours where all series exist; coverage = % of the year):")
    log(ann.round(1).to_string())

    # =============================================================================
    # PART E - prediction accuracy (Table 4) reference
    # =============================================================================
    t4 = P.OUT_DIR / "slevin_vs_nguyen_whole_record_table.csv"
    if t4.exists():
        log("\n" + "=" * 90 + "\nPART E - prediction accuracy vs observed nighttime NEE (step 09; in-sample caveat applies)\n" + "=" * 90)
        log(pd.read_csv(t4).round(3).to_string(index=False))


    # data the figures need, so they can be redrawn later without rerunning the analysis
    band = pd.DataFrame({"x": xs})
    for m in M:
        band[f"fit_{m}"] = model(xs, *fit_cap[m])
        if boot_curves[m]:
            bc = np.array(boot_curves[m])
            band[f"lo_{m}"], band[f"hi_{m}"] = np.percentile(bc, 2.5, axis=0), np.percentile(bc, 97.5, axis=0)
    band.to_csv(OUT / "decay_bootstrap_bands.csv", index=False)
    dr = pd.DataFrame({"rain_mm": rain.groupby(rain.index.date).sum(min_count=1),
                       "missing_frac": rain.isna().groupby(rain.index.date).mean()})
    dr.index.name = "date"
    dr.to_csv(OUT / "daily_rain.csv")


# =============================================================================
# FIGURES - drawn only from the CSVs in OUT, so they can be redrawn without rerunning
# =============================================================================
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, SHADE, RAIN_C, MISSING_C, PAIR_LINE = "#e6e6e3", "#f3f3f1", "#a9a8a2", "#ececea", "#c4c3bd"
CM = 1 / 2.54
FIG_WIDTH_CM = 17.0          # Biogeosciences full page width; figures are drawn at final print size
STYLE = {
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2,
    "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "text.color": INK,
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.columnspacing": 1.2,
    "savefig.dpi": 600, "savefig.facecolor": "white", "figure.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,          # editable text in the PDF
}
KEYS = ("slevin", "fluxpulse")
SHORT = {"slevin": "This study", "fluxpulse": "FluxPulse"}


def _minus(s: str) -> str:
    return s.replace("-", "−")


def _save(fig, stem):
    import matplotlib.pyplot as plt
    for ext in ("png", "pdf"):
        name = f"{stem}.{ext}"
        try:
            fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
            log(f"saved {name}")
        except OSError:
            alt = f"{stem}_{pd.Timestamp.now():%H%M%S}.{ext}"
            fig.savefig(OUT / alt, bbox_inches="tight", pad_inches=0.02)
            log(f"WARNING: {name} is locked (open in another program?) - saved {alt} instead")
    plt.close(fig)


def _panel(ax, letter, **_):
    ax.set_title(f"({letter})", loc="left", fontsize=9, fontweight="bold", pad=4)


def _slopegraph(ax, a, b, ylabel, zero_label=None, fmt="{:.1f}"):
    """Paired values: one grey line per event, coloured end points, median bar + value beside each column."""
    ok = a.notna() & b.notna()
    a, b = a[ok].to_numpy(float), b[ok].to_numpy(float)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if zero_label is not None:
        ax.axhline(0, color=MUTED, lw=0.7)
        if zero_label:
            ax.text(1.70, 0, zero_label + " ", color=INK2, fontsize=6.5, va="bottom", ha="right")
    for y0, y1 in zip(a, b):
        ax.plot([0, 1], [y0, y1], color=PAIR_LINE, lw=0.6, zorder=1)
    for x, vals, k in ((0, a, "slevin"), (1, b, "fluxpulse")):
        ax.scatter(np.full(len(vals), x), vals, s=16, color=C[k], edgecolor="white", linewidth=0.5, zorder=3)
        med = float(np.median(vals)) if len(vals) else np.nan
        side = -1 if x == 0 else 1
        ax.plot([x + side * 0.10, x + side * 0.26], [med, med], color=C[k], lw=1.8, solid_capstyle="round", zorder=2)
        ax.text(x + side * 0.30, med, _minus(fmt.format(med)), color=INK2, fontsize=6.5, va="center",
                ha="right" if side < 0 else "left")
    ax.set_xticks([0, 1], [SHORT["slevin"], SHORT["fluxpulse"]])
    ax.set_xlim(-0.72, 1.72)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel(ylabel)


def _timeline(fig, gs_cell, wins, dr, legend=True):
    """One row per year with gauge data or windows: daily gauge rain + two lanes of windows."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    key_col = "method_key" if "method_key" in wins else "method"
    wins = wins.assign(k=wins[key_col].map(lambda v: v if v in KEYS else next(k for k in KEYS if LABEL[k] == v)))
    dr = dr.assign(year=dr["date"].dt.year, doy=dr["date"].dt.dayofyear)
    has_data = dr.groupby("year")["missing_frac"].apply(lambda s: (s.fillna(1) <= 0.5).any())
    years = sorted(set(has_data[has_data].index) | set(wins.start.dt.year))
    skipped = sorted(set(dr["year"]) - set(years))
    sub = gs_cell.subgridspec(len(years), 1, hspace=0.12)
    axs = [fig.add_subplot(sub[i, 0]) for i in range(len(years))]
    lane_f, lane_s, lane_h = RAIN_CAP_MM * 1.25, RAIN_CAP_MM * 1.62, RAIN_CAP_MM * 0.26
    for i, (axx, yr) in enumerate(zip(axs, years)):
        d = dr[dr.year == yr]
        miss = (d["missing_frac"].fillna(1) > 0.5).to_numpy()
        doy = d["doy"].to_numpy()
        j = 0
        while j < len(miss):                                   # one pale span per run of missing days
            if miss[j]:
                e = j
                while e + 1 < len(miss) and miss[e + 1]:
                    e += 1
                axx.axvspan(doy[j] - 0.5, doy[e] + 0.5, ymax=RAIN_CAP_MM / (lane_s + lane_h * 1.2),
                            color=MISSING_C, lw=0, zorder=0)
                j = e + 1
            else:
                j += 1
        r = d["rain_mm"].fillna(0).to_numpy()
        axx.bar(doy, np.minimum(r, RAIN_CAP_MM), width=1.0, color=RAIN_C, lw=0, zorder=2)
        for x, v in zip(doy[r > RAIN_CAP_MM], r[r > RAIN_CAP_MM]):
            axx.text(x + 2, RAIN_CAP_MM * 0.98, f"{v:.0f}", color=INK2, fontsize=5.5, ha="left", va="top")
        for k, y0 in (("fluxpulse", lane_f), ("slevin", lane_s)):
            w = wins[(wins.k == k) & (wins.start.dt.year == yr)]
            for _, row in w.iterrows():
                x0 = row.start.dayofyear + row.start.hour / 24
                width = max((row.end - row.start).total_seconds() / 86400, 1.0)
                axx.broken_barh([(x0, width)], (y0, lane_h), color=C[k], alpha=1.0 if row.matched else 0.35,
                                lw=0, zorder=3)
                if row.get("rain_status", "") == "no rain":
                    axx.plot(x0 + width / 2, y0 - lane_h * 0.45, marker="x", ms=2.6, mew=0.7, color=INK, zorder=4)
        axx.set_ylim(0, lane_s + lane_h * 1.2)
        axx.set_xlim(0.5, 366.5)
        axx.set_yticks([0, RAIN_CAP_MM])
        axx.spines["left"].set_bounds(0, RAIN_CAP_MM)
        axx.tick_params(axis="y", labelsize=6, pad=1.5)
        axx.text(-0.045, 0.5, str(yr), transform=axx.transAxes, fontsize=7, fontweight="bold", ha="right", va="center")
        if i < len(years) - 1:
            axx.tick_params(axis="x", length=0, labelbottom=False)
    axs[-1].set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335],
                       ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    if legend:
        fig.legend(handles=[Patch(color=C["slevin"], label="This study"),
                               Patch(color=C["fluxpulse"], label="FluxPulse"),
                               Patch(color="#c9c8c3", label="Paler: one method only"),
                               Line2D([], [], color=INK, marker="x", lw=0, ms=3, mew=0.7, label="No gauge rain"),
                               Patch(color=RAIN_C, label=f"Gauge rain, mm d⁻¹ (bars capped at {RAIN_CAP_MM:g})"),
                               Patch(color=MISSING_C, label="Gauge missing")],
                   loc="outside upper center", ncol=3, handlelength=1.1, columnspacing=1.6)
    return axs, skipped


def make_figures():
    import logging
    import matplotlib
    matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update(STYLE)

    env = pd.read_csv(OUT / "decay_envelope_points.csv")
    dec = pd.read_csv(OUT / "decay_bootstrap_summary.csv")
    band = pd.read_csv(OUT / "decay_bootstrap_bands.csv")
    paired = pd.read_csv(OUT / "paired_comparison.csv")
    wins = pd.read_csv(OUT / "all_windows.csv", parse_dates=["start", "end"])
    dr = pd.read_csv(OUT / "daily_rain.csv", parse_dates=["date"])
    cap = int(dec["cap_day"].iloc[0])
    npulse = {"slevin": int(dec["n_pulses"].iloc[0]), "fluxpulse": int(dec["n_pulses"].iloc[1])}
    for stale in ("Figure_S_paired_measures.png", "Figure_S_pulse_timeline.png"):      # earlier layout
        try:
            (OUT / stale).unlink(missing_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------ Figure 3 (main)
    fig = plt.figure(figsize=(FIG_WIDTH_CM * CM, 13.0 * CM), layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.06)
    tl_axes, skipped = _timeline(fig, outer[0], wins, dr)
    _panel(tl_axes[0], "a", x=-0.075, y=1.0)
    bottom = outer[1].subgridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.08)
    bx, cx = fig.add_subplot(bottom[0, 0]), fig.add_subplot(bottom[0, 1])
    _slopegraph(bx, paired["start_minus_rain_onset_h__slevin"], paired["start_minus_rain_onset_h__fluxpulse"],
                "Window start minus rain onset (h)", zero_label="")
    _slopegraph(cx, paired["duration_d__slevin"], paired["duration_d__fluxpulse"], "Window duration (days)")
    _panel(bx, "b", x=-0.2)
    _panel(cx, "c", x=-0.2)
    # (d) detection agreement as a small stacked tally of rain support
    dx = fig.add_subplot(bottom[0, 2])
    cats = [("rain >= 5 mm/6 h", "≥ 5 mm in 6 h"), ("light rain only", "Light rain only"), ("no rain", "No rain"),
            ("gauge missing", "Gauge missing")]
    cats = [c for c in cats if (wins["rain_status"] == c[0]).any()]
    key_col = "method_key" if "method_key" in wins else "method"
    wk = wins[key_col].map(lambda v: v if v in KEYS else next(k for k in KEYS if LABEL[k] == v))
    rows = [("Shared events", wins[(wk == "slevin") & wins.matched]),
            ("This study only", wins[(wk == "slevin") & ~wins.matched]),
            ("FluxPulse only", wins[(wk == "fluxpulse") & ~wins.matched])]
    shades = ["#4f4e4b", "#9b9a95", "#d9d8d3", "#f1f1ee"][:len(cats)]
    short = {"rain >= 5 mm/6 h": "≥ 5 mm", "light rain only": "light rain", "no rain": "no rain",
             "gauge missing": "gauge missing"}
    for yi, (name, sub_) in enumerate(rows):
        left, present, segs = 0, [], []
        for (cat, _), col in zip(cats, shades):
            n = int((sub_["rain_status"] == cat).sum())
            if not n:
                continue
            present.append(cat)
            dx.barh(yi, n, left=left, height=0.55, color=col, edgecolor="white", linewidth=1.0)
            dx.text(left + n / 2, yi, str(n), ha="center", va="center", fontsize=6.5,
                    color="white" if col in shades[:2] else INK)
            segs.append((left, n, cat))
            left += n
        if len(present) == 1:              # one category: say it once, after the bar
            dx.text(left + 0.4, yi, f"all {short[present[0]]}", ha="left", va="center", fontsize=6.5, color=INK2)
        else:                              # several: name each segment above it, total after the bar
            for l0, n, cat in segs:
                dx.text(l0 + n / 2, yi - 0.36, short[cat], ha="center", va="bottom", fontsize=6, color=INK2)
            dx.text(left + 0.4, yi, f"= {len(sub_)}", ha="left", va="center", fontsize=6.5, color=INK2)
    dx.set_yticks(range(len(rows)), [r[0] for r in rows])
    dx.invert_yaxis()
    dx.set_xlabel("Windows (n), by gauge rain at window start")
    dx.tick_params(axis="y", length=0)
    dx.spines["left"].set_visible(False)
    dx.set_xlim(0, max(len(r[1]) for r in rows) + 4.5)
    _panel(dx, "d", x=-0.5, y=1.0)
    _save(fig, "Figure_3_detection_comparison")
    fig_meta = {"skipped_years": skipped}

    # ------------------------------------------------------------------ Figure S (decay replication + excess CO2)
    fig = plt.figure(figsize=(FIG_WIDTH_CM * CM, 8.0 * CM), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[3.2, 1], wspace=0.1)
    ax, axn, ex = fig.add_subplot(gs[0, 0]), None, fig.add_subplot(gs[:, 1])
    axn = fig.add_subplot(gs[1, 0], sharex=ax)
    shown = {k: env[f"n_pulses_{k}"].fillna(0) >= DISPLAY_MIN_PULSES for k in KEYS}
    last_day = int(max(env.loc[shown[k], "day_index"].max() for k in KEYS))
    for a_ in (ax, axn):
        a_.axvspan(cap + 0.5, last_day + 0.6, color=SHADE, lw=0, zorder=0)
        a_.yaxis.grid(True, color=GRID, lw=0.5)
        a_.set_axisbelow(True)
    ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
    for k, dxo in (("slevin", -0.12), ("fluxpulse", 0.12)):
        if f"lo_{k}" in band:
            ax.fill_between(band["x"], band[f"lo_{k}"], band[f"hi_{k}"], color=C[k], alpha=0.14, lw=0, zorder=1)
        ax.plot(band["x"], band[f"fit_{k}"], color=C[k], lw=1.4, zorder=2, solid_capstyle="round")
        e = env[shown[k]]
        fitted = e["day_index"] <= cap
        ax.scatter(e.loc[fitted, "day_index"] + dxo, e.loc[fitted, f"envelope_NEE_{k}"], s=16, color=C[k],
                   edgecolor="white", linewidth=0.5, zorder=4)
        ax.scatter(e.loc[~fitted, "day_index"] + dxo, e.loc[~fitted, f"envelope_NEE_{k}"], s=13, facecolor="white",
                   edgecolor=C[k], linewidth=0.9, zorder=4)
        pct = 100 * env[f"n_pulses_{k}"].fillna(0) / npulse[k]
        axn.plot(env["day_index"][shown[k]], pct[shown[k]], color=C[k], lw=1.1, marker="o", ms=2.4,
                 markeredgecolor="white", markeredgewidth=0.4)
    vis = pd.concat([env.loc[shown[k], f"envelope_NEE_{k}"] for k in KEYS])
    hi_band = band.filter(like="hi_").max().max() if len(band.filter(like="hi_").columns) else vis.max()
    lo_y, hi_y = min(0, vis.min()), max(vis.max(), hi_band)
    ax.set_ylim(lo_y - 0.06 * (hi_y - lo_y), hi_y + 0.14 * (hi_y - lo_y))
    ax.text(cap + 0.7, ax.get_ylim()[1], f"not fitted (< {CAP_MIN_FRACTION:.0%} of pulses)", color=INK2,
            fontsize=6.5, va="top")
    ax.set_xlim(0.4, last_day + 0.6)
    ax.set_ylabel("Daily mean NEE, max\nacross pulses (µmol m⁻² s⁻¹)")
    ax.tick_params(labelbottom=False)
    ax.legend(handles=[Line2D([], [], color=C[k], lw=1.4, marker="o", ms=3.5, markeredgecolor="white",
                              markeredgewidth=0.5, label=f"{SHORT[k]} (n = {npulse[k]})") for k in KEYS],
              loc="upper right", bbox_to_anchor=(1.0, 0.9))
    axn.axhline(100 * CAP_MIN_FRACTION, color=MUTED, lw=0.6)
    axn.text(last_day + 0.55, 100 * CAP_MIN_FRACTION + 5, f"{CAP_MIN_FRACTION:.0%}", color=INK2, fontsize=6.5,
             ha="right", va="bottom")
    axn.set_ylim(0, 108)
    axn.set_yticks([0, 50, 100])
    axn.set_ylabel("Pulses (%)")
    axn.set_xlabel("Day since start of pulse")
    axn.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1 if last_day <= 15 else 2))
    _panel(ax, "a", x=-0.13)
    _slopegraph(ex, paired["cum_excess_CO2_gC_m2__slevin"], paired["cum_excess_CO2_gC_m2__fluxpulse"],
                "Excess CO₂ above pre-event baseline (g C m⁻²)")
    _panel(ex, "b", x=-0.2)
    _save(fig, "Figure_S_decay_and_excess")
    return fig_meta


def write_caption(meta=None):
    meta = meta or {}
    dec = pd.read_csv(OUT / "decay_bootstrap_summary.csv")
    paired = pd.read_csv(OUT / "paired_comparison.csv")
    tests = pd.read_csv(OUT / "paired_tests.csv")
    wins = pd.read_csv(OUT / "all_windows.csv")
    key_col = "method_key" if "method_key" in wins else "method"
    wk = wins[key_col].map(lambda v: v if v in KEYS else next(k for k in KEYS if LABEL[k] == v))
    n_s, n_f = int((wk == "slevin").sum()), int((wk == "fluxpulse").sum())
    n_shared = int(((wk == "slevin") & wins.matched).sum())
    fp_only = wins[(wk == "fluxpulse") & ~wins.matched]["rain_status"].value_counts()
    s_only = wins[(wk == "slevin") & ~wins.matched]["rain_status"].value_counts()
    t = tests.set_index("key") if "key" in tests else None
    def med(k, m):
        return float(paired[f"{k}__{m}"].median())
    def p(k):
        return float(t.loc[k, "wilcoxon_p"]) if t is not None and k in t.index else float("nan")
    skipped = meta.get("skipped_years", [])
    skip_txt = (f" {', '.join(map(str, skipped))} {'is' if len(skipped) == 1 else 'are'} omitted: the gauge recorded "
                "no data and neither method detected a pulse." if skipped else "")
    s, f, d = dec.iloc[0], dec.iloc[1], dec.iloc[2]
    cap = int(s.cap_day)
    main = (
        f"Figure 3. Pulses detected by this study's method and by FluxPulse (Nguyen et al., 2025). (a) Daily tower-gauge "
        f"rain (grey bars, capped at {RAIN_CAP_MM:g} mm; larger totals printed) with this study's {n_s} pulses (orange) and "
        f"FluxPulse's {n_f} windows (blue); windows found by only one method are paler, and × marks windows with no gauge "
        f"rain from 24 h before their start to their end. Pale grey shading marks gauge outages.{skip_txt} (b) Start of "
        f"the window relative to rain onset and (c) window duration for the {n_shared} rain events detected by both "
        f"methods; lines join the two windows of one event and short bars mark medians (start: "
        f"{med('start_minus_rain_onset_h', 'slevin'):.1f} h vs {med('start_minus_rain_onset_h', 'fluxpulse'):.1f} h, "
        f"Wilcoxon signed-rank p = {p('start_minus_rain_onset_h'):.3f}; duration: {med('duration_d', 'slevin'):.1f} vs "
        f"{med('duration_d', 'fluxpulse'):.1f} days, p = {p('duration_d'):.3f}). (d) Gauge rain at the start of each "
        f"window (from 24 h before to 24 h after its start), for shared events and for windows found by one method only.")
    supp = (
        f"Figure S#. (a) Composite decay computed with the algorithm of Nguyen et al. (2025), applied identically to this "
        f"study's {int(s.n_pulses)} pulses and FluxPulse's {int(f.n_pulses)} windows: the daily mean of measured NEE "
        f"(QC = 0, day and night) on each day since the start of the pulse, the maximum across pulses on each day (points, "
        f"offset slightly for visibility), and a fit of NEE = a·exp(−b·day) to days 1–{cap} (lines; shading = 95% "
        f"bootstrap interval from {N_BOOT} resamples of pulses). Later days (shaded, open points) are shown but not fitted "
        f"because fewer than {CAP_MIN_FRACTION:.0%} of pulses contribute (lower panel); days with fewer than "
        f"{DISPLAY_MIN_PULSES} pulses are omitted. b = {s.b_per_day:.3f} d⁻¹ (95% CI {s.b_ci95_lo:.3f} to "
        f"{s.b_ci95_hi:.3f}) for this study and {f.b_per_day:.3f} d⁻¹ ({f.b_ci95_lo:.3f} to {f.b_ci95_hi:.3f}) for "
        f"FluxPulse; difference {d.b_per_day:.3f} ({d.b_ci95_lo:.3f} to {d.b_ci95_hi:.3f}). (b) Cumulative excess CO₂ "
        f"for the {n_shared} shared events: (mean measured nighttime NEE in the window − mean in the {PRE_EVENT_HOURS} h "
        f"before rain onset) × window length; medians {med('cum_excess_CO2_gC_m2', 'slevin'):.1f} vs "
        f"{med('cum_excess_CO2_gC_m2', 'fluxpulse'):.1f} g C m⁻², Wilcoxon p = {p('cum_excess_CO2_gC_m2'):.3f}.")
    counts = (f"Detection counts: shared {n_shared}; this study only {n_s - n_shared} ({s_only.to_dict()}); "
              f"FluxPulse only {int(fp_only.sum())} ({fp_only.to_dict()}). Peak nighttime NEE was identical in "
              f"{int((paired['peak_night_NEE__slevin'] == paired['peak_night_NEE__fluxpulse']).sum())} of {len(paired)} "
              f"shared events (Wilcoxon p = {p('peak_night_NEE'):.3f}) - report in the text.")
    (OUT / "Figure_3_caption_draft.txt").write_text(main + "\n\n" + supp + "\n\n" + counts, encoding="utf-8")
    log("\n" + main + "\n\n" + supp + "\n\n" + counts)


if __name__ == "__main__":
    if not (REPLOT_ONLY and (OUT / "decay_bootstrap_bands.csv").exists() and (OUT / "daily_rain.csv").exists()):
        run_analysis()
    else:
        log("REPLOT_ONLY: analysis skipped, figures redrawn from the CSVs in " + str(OUT))
    meta = make_figures()
    write_caption(meta)
    (OUT / "method_comparison_report.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nSaved figures, tables and report to {OUT}")
