# ================================================================
# COMPARE: the R_eco(p) pulse-aware method (steps 01-05) vs Nguyen et
# al.'s RF-classifier + exponential-decay bias correction.
#
# Pipeline step 9. Requires Nguyen et al.'s own script (a
# third-party research script, not redistributed here - obtain it and
# its pre-trained RF classifier pickle separately) to have been run
# first, via nguyen_rf_compat_loader.py's compatibility shim if your
# scikit-learn is newer than the one the classifier was pickled with
# (see that file's docstring for why a shim is needed at all). Expects
# its outputs (KE_kpt.csv, Nguyen_FluxPulse_Test01.csv,
# Nguyen-df_pulse_test.csv) one directory above this folder, alongside
# the FLUXNET source data - see DATA_DIR below and this repo's README.
#
# Five parts:
#   A.  NEW (reviewer point C2 and the whole-record R2 gap): whole-record
#       comparison on ONE common set of nighttime half-hours, for
#         - FLUXNET RECO_NT_VUT_REF (standard temperature-only partitioning)
#         - FluxPulse RECO_pulse
#         - baseline GAM alone, in-sample, 10-day blocks left out, leave-one-year-out
#         - R_eco(p), in-sample, pulse unseen, and fully out-of-sample (10-day blocks + pulse left out)
#       scored on MEASURED night NEE only (QC 0)
#       split into all nights / inside our pulse windows / outside them /
#       inside FluxPulse windows, with day-block bootstrap 95% CIs for the
#       key differences, and a breakdown of every evaluated half-hour that
#       is in neither training set.
#   C. Pulse-set comparison - which pulses do the two methods agree on
#      (overlapping windows), which did Nguyen's RF flag that the
#      P/ET-only detector didn't, and which did the P/ET-only detector
#      confirm that Nguyen's RF missed.
#   B1. Nighttime-NEE residual comparison (the assumption-light ground-
#      truth proxy, same logic used throughout this project) - overall,
#      and specifically on the overlapping pulses.
#   B2. Per-pulse shape comparison for the overlapping pulses - a
#      multi-panel plot of NEE vs both Reco estimates over time, so the
#      rise/decay shape (not just aggregate error) can be compared
#      directly.
#   D.  Disjoint-pulse investigation - for pulses Nguyen's RF flagged
#      that the P/ET detector didn't confirm, checks whether there was
#      any measurable rain there at all and whether nighttime NEE is
#      actually elevated above the non-pulse baseline; for pulses the
#      P/ET detector confirmed that Nguyen's RF didn't flag, checks how
#      confident the RF's miss was (vote fraction across all 100 trees).
#
# Note the two methods' pulse detection is NOT on equal footing: Nguyen's
# RF classifier is trained on features that include RECO_NT_VUT_REF,
# NEE_VUT_REF, Initial_NEE, Mean_NEE - i.e. it uses the flux data itself
# to decide what counts as a pulse. The P/ET-only detector never reads
# NEE to confirm a candidate. That asymmetry is exactly why part C
# matters - it's reported plainly, not adjusted for.
# ================================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop.config import (FLUXNET_FILE, PATHS, NGUYEN_SOP_EOP_CSV, NGUYEN_RECO_CSV,  # noqa: E402
                             NGUYEN_DF_PULSE_CSV, banner)
from recop.fluxpulse_rf import load_compat  # noqa: E402

SLEVIN_PULSES_CSV = PATHS["pulses_csv"]          # step 1
UNCONFIRMED_CSV = PATHS["unconfirmed_csv"]       # step 1
from pathlib import Path  # patched
SCRIPT_DIR = Path(__file__).resolve().parent  # patched
import sys as _sys; _sys.path.insert(0, str(SCRIPT_DIR.resolve().parent))
from recop import paths as P  # all data/output paths (site_config.py)
P.require_fluxpulse("step 09")   # stops cleanly when site_config.FLUXPULSE is None
NGUYEN_RF_MODEL = P.FLUXPULSE_RF_MODEL  # wherever you keep Nguyen's pickle
BASELINE_RECO_CSV = PATHS["baseline_csv"]        # step 4
BLENDED_CSV = PATHS["reco_p_csv"]               # step 5

OUT_PULSE_COMPARISON_CSV = PATHS["pulse_comparison_csv"]
OUT_RESIDUAL_CSV = PATHS["residual_csv"]
OUT_SHAPE_PNG = PATHS["shape_png"]
OUT_NGUYEN_ONLY_CSV = PATHS["nguyen_only_csv"]
OUT_SLEVIN_ONLY_CSV = PATHS["slevin_only_csv"]
OUT_WHOLE_RECORD_CSV = PATHS["whole_record_csv"]
OUT_BOOTSTRAP_CSV = PATHS["bootstrap_csv"]
OUT_GAP_CSV = PATHS["gap_breakdown_csv"]

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42
MIN_RECO = 0.01   # same Gamma cut-off as steps 4 and 5

# Series compared in part A: label -> column. Missing columns are skipped with a warning.
WHOLE_RECORD_SERIES = [
    ("FLUXNET RECO_NT_VUT_REF (temperature-only)", "RECO_NT_VUT_REF"),
    ("FluxPulse (Nguyen et al. 2025)", "RECO_pulse"),
    ("Baseline GAM only, in-sample", "RECO_BASE"),
    ("Baseline GAM only, 10-day blocks left out", "RECO_BASE_CV"),
    ("R_eco(p), in-sample", "RECO_P"),
    ("R_eco(p), pulse unseen", "RECO_P_UNSEEN"),
    ("R_eco(p), fully out-of-sample (10-day blocks + pulse left out)", "RECO_P_CV"),
]
# Differences with bootstrap CIs: (A, B) -> A minus B
BOOTSTRAP_PAIRS = [
    ("RECO_P", "RECO_pulse"),
    ("RECO_P_CV", "RECO_pulse"),
    ("RECO_P_CV", "RECO_BASE_CV"),     # what the pulse stage adds, out-of-sample
    ("RECO_BASE_CV", "RECO_NT_VUT_REF"),     # what the moisture-aware baseline adds
]

RF_FEATURE_SELECT = ["Month", "RECO_NT_VUT_REF", "NEE_VUT_REF", "Daily_EF", "P_ERA",
                      "Initial_EF", "Pre_pulse_EF", "Initial_NEE", "Pre_pulse_NEE", "Mean_NEE"]


def index_ef(x: pd.DataFrame) -> pd.DataFrame:
    """Verbatim from Nguyen_Script.py - reconstructs the Initial_EF /
    Pre_pulse_EF features the RF classifier was trained on (not saved
    in Nguyen-df_pulse_test.csv, so recomputed here to check RF
    confidence at specific dates)."""
    x = x.copy()
    x["Time"] = pd.to_datetime(x["Time"]).dt.floor("D")
    daily_mean = x.groupby("Time")["Daily_EF"].mean().reset_index()
    daily_mean.set_index("Time", inplace=True)
    daily_mean["Pre_pulse_EF"] = daily_mean["Daily_EF"].rolling(window=15, min_periods=14).mean().shift(2)
    daily_mean["Before_EF"] = daily_mean["Daily_EF"].rolling(window=3, min_periods=2).mean().shift(1)
    daily_mean["After_EF"] = daily_mean["Daily_EF"].rolling(window=2, min_periods=2).mean().shift(-1)
    daily_mean["Initial_EF"] = daily_mean["After_EF"] - daily_mean["Before_EF"]
    x_final = pd.merge(x, daily_mean[["Initial_EF", "Pre_pulse_EF"]], on="Time", how="outer")
    return x_final.dropna()


def change_nee(x: pd.DataFrame) -> pd.DataFrame:
    """Verbatim from Nguyen_Script.py - reconstructs Initial_NEE /
    Pre_pulse_NEE / Mean_NEE."""
    x = x.copy()
    daily_mean = x.groupby("Time")["NEE_VUT_REF"].mean().reset_index()
    daily_mean.set_index("Time", inplace=True)
    daily_mean["Pre_pulse_NEE"] = daily_mean["NEE_VUT_REF"].rolling(window=3, min_periods=1).mean().shift(2)
    daily_mean["Before_NEE"] = daily_mean["NEE_VUT_REF"].rolling(window=2, min_periods=1).mean().shift(1)
    daily_mean["After_NEE"] = daily_mean["NEE_VUT_REF"].rolling(window=2, min_periods=1).mean().shift(-1)
    daily_mean["Initial_NEE"] = daily_mean["After_NEE"] - daily_mean["Before_NEE"]
    daily_mean["Mean_NEE"] = daily_mean["NEE_VUT_REF"]
    x_final = pd.merge(x, daily_mean[["Initial_NEE", "Pre_pulse_NEE", "Mean_NEE"]], on="Time", how="outer")
    return x_final.dropna()

MISSING_VALUE_SENTINEL = -9999
GOOD_QC_VALUES = [0]   # every score on MEASURED NEE only (QC 0); gap-filled NEE (QC 1) is model output


def summarize(obs, pred):
    resid = obs - pred
    ss_res, ss_tot = np.sum(resid**2), np.sum((obs - obs.mean())**2)
    return {
        "n": len(obs),
        "R2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "RMSE": np.sqrt(np.mean(resid**2)),
        "MAE": np.mean(np.abs(resid)),
        "Bias": np.mean(pred - obs),
    }


def intervals_overlap(a_start, a_end, b_start, b_end) -> bool:
    return (a_start <= b_end) and (b_start <= a_end)


def per_day_sums(day, y, pred):
    """Per-day sufficient statistics so the bootstrap can recompute R2/RMSE fast."""
    t = pd.DataFrame({"day": day, "y": y, "y2": y**2, "sse": (y - pred)**2})
    g = t.groupby("day")
    return pd.DataFrame({"n": g.size(), "sy": g["y"].sum(), "sy2": g["y2"].sum(), "sse": g["sse"].sum()})


def stats_from_sums(S):
    n, sy, sy2, sse = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
    sst = sy2 - sy**2 / n
    return 1 - sse / sst, np.sqrt(sse / n)


def bootstrap_differences(sub: pd.DataFrame, pairs, label: str) -> list:
    """Day-block bootstrap: resample calendar days with replacement, so
    within-day autocorrelation is kept. Returns rows of A-minus-B deltas."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    day = sub["TIMESTAMP_START"].dt.normalize().to_numpy()
    y = sub["NEE_VUT_REF"].to_numpy(float)
    days = np.unique(day)
    idx = rng.integers(0, len(days), size=(N_BOOTSTRAP, len(days)))
    rows = []
    for a, b in pairs:
        if a not in sub.columns or b not in sub.columns:
            continue
        Sa = per_day_sums(day, y, sub[a].to_numpy(float)).reindex(days).to_numpy()
        Sb = per_day_sums(day, y, sub[b].to_numpy(float)).reindex(days).to_numpy()
        r2a, rmsea = stats_from_sums(Sa.sum(axis=0))
        r2b, rmseb = stats_from_sums(Sb.sum(axis=0))
        ba = Sa[idx].sum(axis=1)
        bb = Sb[idx].sum(axis=1)
        r2a_b, rmsea_b = stats_from_sums(ba)
        r2b_b, rmseb_b = stats_from_sums(bb)
        d_r2, d_rmse = r2a_b - r2b_b, rmsea_b - rmseb_b
        rows.append({
            "subset": label, "A": a, "B": b, "n": len(sub), "n_days": len(days),
            "delta_R2": r2a - r2b, "delta_R2_lo95": np.percentile(d_r2, 2.5), "delta_R2_hi95": np.percentile(d_r2, 97.5),
            "delta_RMSE": rmsea - rmseb, "delta_RMSE_lo95": np.percentile(d_rmse, 2.5),
            "delta_RMSE_hi95": np.percentile(d_rmse, 97.5),
        })
    return rows


def whole_record_comparison(df: pd.DataFrame, night_good: pd.Series, in_slevin_pulse: pd.Series,
                            in_nguyen_pulse: pd.Series) -> None:
    print("\n" + "=" * 70)
    print("A. WHOLE-RECORD COMPARISON (one common set of nighttime half-hours)")
    print("=" * 70)

    present = [(lab, col) for lab, col in WHOLE_RECORD_SERIES if col in df.columns and df[col].notna().any()]
    for lab, col in WHOLE_RECORD_SERIES:
        if (lab, col) not in present:
            print(f"  WARNING: {col} missing or empty - row '{lab}' skipped (re-run steps 4/5?).")
    cols = [c for _, c in present]

    # Legacy Table 4 mask (manuscript: n = 33,407) for traceability
    legacy = df.loc[night_good].dropna(subset=["NEE_VUT_REF", "RECO_pulse", "RECO_P"])
    print(f"Legacy Table 4 set (NEE, RECO_pulse and RECO_P present): n = {len(legacy)}")

    common = night_good & df["NEE_VUT_REF"].notna() & df[cols].notna().all(axis=1)
    print(f"Common set (every compared series present): n = {int(common.sum())} "
          f"({len(legacy) - int(common.sum())} fewer than the legacy set)")

    subsets = [
        ("all nights", common),
        ("inside our pulse windows", common & in_slevin_pulse),
        ("outside our pulse windows", common & ~in_slevin_pulse),
        ("inside FluxPulse windows", common & in_nguyen_pulse),
    ]
    rows = []
    for subset_label, mask in subsets:
        sub = df.loc[mask]
        print(f"\n{subset_label} (n={len(sub)}):")
        for lab, col in present:
            m = summarize(sub["NEE_VUT_REF"].to_numpy(float), sub[col].to_numpy(float)) if len(sub) else None
            if m is None:
                continue
            rows.append({"subset": subset_label, "method": lab, "column": col, **m})
            print(f"  {lab:<46} R2={m['R2']:.3f}  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}  Bias={m['Bias']:+.3f}")
    pd.DataFrame(rows).to_csv(OUT_WHOLE_RECORD_CSV, index=False)
    print(f"\nSaved: {OUT_WHOLE_RECORD_CSV}")

    boot_rows = []
    for subset_label, mask in subsets[:3]:
        boot_rows += bootstrap_differences(df.loc[mask], BOOTSTRAP_PAIRS, subset_label)
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(OUT_BOOTSTRAP_CSV, index=False)
    print(f"\nDay-block bootstrap ({N_BOOTSTRAP} resamples), A minus B, 95% CI:")
    for _, r in boot.iterrows():
        print(f"  [{r['subset']}] {r['A']} - {r['B']}: dR2 {r['delta_R2']:+.3f} "
              f"[{r['delta_R2_lo95']:+.3f}, {r['delta_R2_hi95']:+.3f}]   dRMSE {r['delta_RMSE']:+.3f} "
              f"[{r['delta_RMSE_lo95']:+.3f}, {r['delta_RMSE_hi95']:+.3f}]")
    print(f"Saved: {OUT_BOOTSTRAP_CSV}")
    print("NOTE: FluxPulse was run on ERA5 precipitation (P_ERA), which runs 6-14x the gauge totals here; "
          "the D1 output below shows how many FluxPulse-only pulses have no gauge rain at all.")

    # --- whole-record R2 gap: evaluated half-hours in neither training set ---
    print("\n" + "-" * 70)
    print("Evaluated half-hours that are in neither training set (legacy Table 4 set)")
    print("-" * 70)
    if "in_baseline_training" not in df.columns or "in_pulse_training" not in df.columns:
        print("  in_baseline_training / in_pulse_training not found - re-run steps 4 and 5.")
        return
    ev = legacy.copy()
    in_base = ev["in_baseline_training"].fillna(False).astype(bool)
    in_pul = ev["in_pulse_training"].fillna(False).astype(bool)
    in_win = ev["pulse_id"].notna()
    pulse_day = ev["is_pulse_PET_method"].fillna(False).astype(bool) if "is_pulse_PET_method" in ev else False
    reason = np.select(
        [in_base, in_pul,
         ev["NEE_VUT_REF"] <= MIN_RECO,
         in_win,
         pulse_day & ~in_win],
        ["baseline training", "pulse-stage training",
         f"not trained: NEE <= {MIN_RECO} (Gamma cut-off)",
         "not trained: inside pulse window, soil QC failed or predictor missing",
         "not trained: pulse calendar day but outside SOP-EOP (e.g. hours before SOP)"],
        default="not trained: outside pulses, soil QC failed or predictor missing (e.g. SWC_antecedent)")
    ev["training_status"] = reason
    rows = []
    for status, g in ev.groupby("training_status"):
        m = summarize(g["NEE_VUT_REF"].to_numpy(float), g["RECO_P"].to_numpy(float))
        rows.append({"training_status": status, **m})
    gap = pd.DataFrame(rows).sort_values("n", ascending=False)
    total_untrained = int((~in_base & ~in_pul).sum())
    print(gap.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Total in neither training set: {total_untrained} of {len(ev)}")
    gap.to_csv(OUT_GAP_CSV, index=False)
    print(f"Saved: {OUT_GAP_CSV}")


def main():
    banner("Step 9: comparison with FluxPulse (Nguyen et al. 2025)")
    # ============================================================
    # LOAD PULSE SETS
    # ============================================================
    print(f"Loading Slevin pulses from {SLEVIN_PULSES_CSV} ...")
    slevin = pd.read_csv(SLEVIN_PULSES_CSV, parse_dates=["pulse_active_start", "pulse_active_end"])
    slevin = slevin.rename(columns={"pulse_active_start": "start", "pulse_active_end": "end"})
    print(f"  {len(slevin)} confirmed pulses.")

    print(f"Loading Nguyen pulses from {NGUYEN_SOP_EOP_CSV} ...")
    nguyen = pd.read_csv(NGUYEN_SOP_EOP_CSV, parse_dates=["SOP", "EOP"])
    nguyen = nguyen.rename(columns={"SOP": "start", "EOP": "end"}).reset_index().rename(columns={"index": "nguyen_id"})
    nguyen["nguyen_id"] = nguyen["nguyen_id"] + 1
    print(f"  {len(nguyen)} RF-detected pulses.")

    # ============================================================
    # C. PULSE-SET COMPARISON
    # ============================================================
    print("\n" + "=" * 70)
    print("C. PULSE-SET COMPARISON")
    print("=" * 70)

    slevin["matched_nguyen_ids"] = [[] for _ in range(len(slevin))]
    nguyen["matched_slevin_ids"] = [[] for _ in range(len(nguyen))]

    for i, srow in slevin.iterrows():
        for j, nrow in nguyen.iterrows():
            if intervals_overlap(srow["start"], srow["end"], nrow["start"], nrow["end"]):
                slevin.at[i, "matched_nguyen_ids"].append(int(nrow["nguyen_id"]))
                nguyen.at[j, "matched_slevin_ids"].append(int(srow["pulse_id"]))

    slevin["status"] = slevin["matched_nguyen_ids"].apply(lambda ids: "matched" if ids else "Slevin-only (Nguyen missed)")
    nguyen["status"] = nguyen["matched_slevin_ids"].apply(lambda ids: "matched" if ids else "Nguyen-only (not confirmed by P/ET detector)")

    n_matched = int((slevin["status"] == "matched").sum())
    n_slevin_only = len(slevin) - n_matched
    n_nguyen_only = int((nguyen["status"] != "matched").sum())

    print(f"\nSlevin pulses: {len(slevin)}  ->  {n_matched} matched, {n_slevin_only} Slevin-only (Nguyen missed)")
    print(f"Nguyen pulses: {len(nguyen)}  ->  {n_matched} matched, {n_nguyen_only} Nguyen-only (not P/ET-confirmed)")

    print("\n--- Slevin pulses ---")
    print(slevin[["pulse_id", "start", "end", "status", "matched_nguyen_ids"]].to_string(index=False))
    print("\n--- Nguyen pulses ---")
    print(nguyen[["nguyen_id", "start", "end", "status", "matched_slevin_ids"]].to_string(index=False))

    comparison_rows = []
    for _, r in slevin.iterrows():
        comparison_rows.append({"source": "Slevin", "id": r["pulse_id"], "start": r["start"], "end": r["end"],
                                 "status": r["status"], "matched_ids": r["matched_nguyen_ids"]})
    for _, r in nguyen.iterrows():
        comparison_rows.append({"source": "Nguyen", "id": r["nguyen_id"], "start": r["start"], "end": r["end"],
                                 "status": r["status"], "matched_ids": r["matched_slevin_ids"]})
    pd.DataFrame(comparison_rows).to_csv(OUT_PULSE_COMPARISON_CSV, index=False)
    print(f"\nSaved: {OUT_PULSE_COMPARISON_CSV}")

    # ============================================================
    # LOAD RECO SERIES FOR BOTH METHODS + OBSERVED NEE
    # ============================================================
    print("\n" + "=" * 70)
    print("Loading Reco series for both methods")
    print("=" * 70)

    print(f"  {NGUYEN_RECO_CSV.name} ...")
    ngu = pd.read_csv(NGUYEN_RECO_CSV,
                       usecols=["TIMESTAMP_START", "RECO_pulse", "NEE_VUT_REF", "NEE_VUT_REF_QC", "NIGHT"],
                       na_values=MISSING_VALUE_SENTINEL)
    ngu["TIMESTAMP_START"] = pd.to_datetime(ngu["TIMESTAMP_START"], format="%Y%m%d%H%M")

    print(f"  {BLENDED_CSV.name} ...")
    slv_want = ["TIMESTAMP_START", "RECO_P", "RECO_P_UNSEEN", "RECO_P_CV", "RECO_BASE", "RECO_BASE_CV",
                "RECO_BASE_LOYO",
                "pulse_id", "in_baseline_training", "in_pulse_training", "is_pulse_PET_method"]
    slv_cols = pd.read_csv(BLENDED_CSV, nrows=0).columns
    slv = pd.read_csv(BLENDED_CSV, usecols=[c for c in slv_want if c in slv_cols], parse_dates=["TIMESTAMP_START"])

    print(f"  {FLUXNET_FILE.name} (RECO_NT_VUT_REF) ...")
    nt = pd.read_csv(FLUXNET_FILE, usecols=["TIMESTAMP_START", "RECO_NT_VUT_REF"], na_values=MISSING_VALUE_SENTINEL)
    nt["TIMESTAMP_START"] = pd.to_datetime(nt["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")

    df = ngu.merge(slv, on="TIMESTAMP_START", how="left").merge(nt, on="TIMESTAMP_START", how="left")

    night_good = (df["NIGHT"] == 1) & df["NEE_VUT_REF_QC"].isin(GOOD_QC_VALUES)
    print(f"  {night_good.sum()} nighttime, QC-good half-hours available for residual comparison.")

    ts = df["TIMESTAMP_START"]
    in_slevin_pulse = pd.Series(False, index=df.index)
    for _, r in slevin.iterrows():
        in_slevin_pulse |= (ts >= r["start"]) & (ts <= r["end"])
    in_nguyen_pulse = pd.Series(False, index=df.index)
    for _, r in nguyen.iterrows():
        in_nguyen_pulse |= (ts >= r["start"]) & (ts <= r["end"])

    whole_record_comparison(df, night_good, in_slevin_pulse, in_nguyen_pulse)

    # ============================================================
    # B1. NIGHTTIME NEE RESIDUAL COMPARISON
    # ============================================================
    print("\n" + "=" * 70)
    print("B1. NIGHTTIME NEE RESIDUAL COMPARISON")
    print("=" * 70)

    def eval_window(mask, label):
        sub = df.loc[mask & night_good].dropna(subset=["NEE_VUT_REF", "RECO_pulse", "RECO_P"])
        if len(sub) == 0:
            print(f"{label}: no valid observations.")
            return None
        m_ngu = summarize(sub["NEE_VUT_REF"].values, sub["RECO_pulse"].values)
        m_slv = summarize(sub["NEE_VUT_REF"].values, sub["RECO_P"].values)
        print(f"\n{label} (n={len(sub)}):")
        print(f"  Nguyen RECO_pulse  : R2={m_ngu['R2']:.3f}  RMSE={m_ngu['RMSE']:.3f}  "
              f"MAE={m_ngu['MAE']:.3f}  Bias={m_ngu['Bias']:.3f}")
        print(f"  Slevin RECO_P: R2={m_slv['R2']:.3f}  RMSE={m_slv['RMSE']:.3f}  "
              f"MAE={m_slv['MAE']:.3f}  Bias={m_slv['Bias']:.3f}")
        return m_ngu, m_slv

    in_matched_pulse = pd.Series(False, index=df.index)
    for _, r in slevin[slevin["status"] == "matched"].iterrows():
        in_matched_pulse |= (ts >= r["start"]) & (ts <= r["end"])

    eval_window(in_slevin_pulse, "On Slevin's confirmed pulse windows")
    eval_window(in_nguyen_pulse, "On Nguyen's RF-flagged pulse windows")
    eval_window(in_matched_pulse, "On MATCHED (overlapping) pulse windows only")

    # ============================================================
    # B1 (per-pulse) - matched pulses, paired comparison
    # ============================================================
    print("\n" + "=" * 70)
    print("Per matched pulse (Slevin's own window)")
    print("=" * 70)

    per_pulse_rows = []
    for _, r in slevin[slevin["status"] == "matched"].iterrows():
        mask = (ts >= r["start"]) & (ts <= r["end"]) & night_good
        sub = df.loc[mask].dropna(subset=["NEE_VUT_REF", "RECO_pulse", "RECO_P"])
        if len(sub) == 0:
            continue
        m_ngu = summarize(sub["NEE_VUT_REF"].values, sub["RECO_pulse"].values)
        m_slv = summarize(sub["NEE_VUT_REF"].values, sub["RECO_P"].values)
        per_pulse_rows.append({
            "pulse_id": r["pulse_id"], "n": len(sub),
            "RMSE_Nguyen": m_ngu["RMSE"], "RMSE_Slevin": m_slv["RMSE"],
            "MAE_Nguyen": m_ngu["MAE"], "MAE_Slevin": m_slv["MAE"],
            "Bias_Nguyen": m_ngu["Bias"], "Bias_Slevin": m_slv["Bias"],
            "Slevin_better_RMSE": m_slv["RMSE"] < m_ngu["RMSE"],
        })
    per_pulse_df = pd.DataFrame(per_pulse_rows)
    per_pulse_df.to_csv(OUT_RESIDUAL_CSV, index=False)
    print(per_pulse_df.to_string(index=False))
    if len(per_pulse_df):
        print(f"\nSlevin has lower nighttime-NEE RMSE in {int(per_pulse_df['Slevin_better_RMSE'].sum())}/"
              f"{len(per_pulse_df)} matched pulses.")
    print(f"Saved: {OUT_RESIDUAL_CSV}")

    # ============================================================
    # B2. SHAPE COMPARISON - matched pulses, NEE vs both Reco estimates
    # ============================================================
    print("\n" + "=" * 70)
    print("B2. Building shape-comparison plot for matched pulses")
    print("=" * 70)

    matched = slevin[slevin["status"] == "matched"].reset_index(drop=True)
    n = len(matched)
    if n > 0:
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows), squeeze=False)
        for i, r in matched.iterrows():
            ax = axes[i // ncols][i % ncols]
            lo, hi = r["start"] - pd.Timedelta(days=1), r["end"] + pd.Timedelta(days=1)
            sub = df[(ts >= lo) & (ts <= hi)]
            night_sub = sub[(sub["NIGHT"] == 1) & sub["NEE_VUT_REF_QC"].isin(GOOD_QC_VALUES)]
            ax.scatter(night_sub["TIMESTAMP_START"], night_sub["NEE_VUT_REF"], s=6, color="black",
                       label="Obs NEE (night)", zorder=3)
            ax.plot(sub["TIMESTAMP_START"], sub["RECO_pulse"], color="darkorange", linewidth=1.2, label="Nguyen RECO_pulse")
            ax.plot(sub["TIMESTAMP_START"], sub["RECO_P"], color="crimson", linewidth=1.2, label="Slevin RECO_P")
            ax.axvspan(r["start"], r["end"], color="grey", alpha=0.1)
            ax.set_title(f"Pulse {int(r['pulse_id'])}: {r['start'].date()} - {r['end'].date()}", fontsize=9)
            ax.tick_params(axis="x", labelrotation=30, labelsize=7)
            if i == 0:
                ax.legend(fontsize=7)
        for j in range(n, nrows * ncols):
            axes[j // ncols][j % ncols].axis("off")
        fig.suptitle("Matched pulses: observed nighttime NEE vs Nguyen's and Slevin's Reco corrections")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(OUT_SHAPE_PNG, dpi=150)
        print(f"Saved: {OUT_SHAPE_PNG}")
    else:
        print("No matched pulses to plot.")

    # ============================================================
    # D1. NGUYEN-ONLY PULSES - real signal, or not?
    # For each pulse Nguyen's RF flagged but the P/ET detector didn't
    # confirm: does it overlap a candidate the P/ET detector actually
    # considered and rejected (and why), or was there no P/ET candidate
    # there at all? And does nighttime NEE actually run above the
    # non-pulse baseline model's prediction there (independent evidence
    # of a real anomaly, using neither method's own machinery)?
    # ============================================================
    print("\n" + "=" * 70)
    print("D1. NGUYEN-ONLY PULSES - real signal, or not?")
    print("=" * 70)

    print(f"Loading unconfirmed P/ET candidates from {UNCONFIRMED_CSV.name} ...")
    unconfirmed = pd.read_csv(UNCONFIRMED_CSV, parse_dates=["onset", "offset"])

    if "RECO_BASE" in df.columns:
        df_d = df  # already carried through from step 5's blended output
    else:
        print(f"Loading non-pulse baseline (RECO_BASE) from {BASELINE_RECO_CSV.name} ...")
        baseline = pd.read_csv(BASELINE_RECO_CSV, usecols=["TIMESTAMP_START", "RECO_BASE"])
        baseline["TIMESTAMP_START"] = pd.to_datetime(baseline["TIMESTAMP_START"])
        df_d = df.merge(baseline, on="TIMESTAMP_START", how="left")
    ts_d = df_d["TIMESTAMP_START"]
    night_good_d = (df_d["NIGHT"] == 1) & df_d["NEE_VUT_REF_QC"].isin(GOOD_QC_VALUES)

    nguyen_only_rows = []
    for _, r in nguyen[nguyen["status"] != "matched"].iterrows():
        cand_mask = (unconfirmed["onset"] <= r["end"]) & (unconfirmed["offset"] >= r["start"])
        cands = unconfirmed[cand_mask]
        if len(cands):
            reasons = "; ".join(sorted(cands["reason_unconfirmed"].unique()))
            precip = cands["total_precip_mm"].sum()
        else:
            reasons = "no P/ET candidate found here at all (gauge rain never crossed the 5mm/6h trigger)"
            precip = np.nan

        mask = (ts_d >= r["start"]) & (ts_d <= r["end"]) & night_good_d
        sub = df_d.loc[mask].dropna(subset=["NEE_VUT_REF", "RECO_BASE"])
        excess = (sub["NEE_VUT_REF"] - sub["RECO_BASE"]).mean() if len(sub) else np.nan

        nguyen_only_rows.append({
            "nguyen_id": r["nguyen_id"], "start": r["start"], "end": r["end"],
            "why_not_confirmed": reasons, "P/ET candidate precip_mm": precip,
            "n_night_obs": len(sub), "mean_NEE_minus_baseline_Reco": excess,
        })
    nguyen_only_df = pd.DataFrame(nguyen_only_rows, columns=["nguyen_id", "start", "end", "why_not_confirmed",
                                                             "P/ET candidate precip_mm", "n_night_obs",
                                                             "mean_NEE_minus_baseline_Reco"])
    nguyen_only_df.to_csv(OUT_NGUYEN_ONLY_CSV, index=False)
    print(nguyen_only_df.to_string(index=False))
    n_no_candidate = int((nguyen_only_df["why_not_confirmed"] == "no P/ET candidate found here at all "
                          "(gauge rain never crossed the 5mm/6h trigger)").sum())
    print(f"\n{n_no_candidate}/{len(nguyen_only_df)} Nguyen-only pulses have NO measurable gauge rain event "
          f"nearby at all.")
    print(f"Saved: {OUT_NGUYEN_ONLY_CSV}")

    # ============================================================
    # D2. SLEVIN-ONLY PULSES - how close was the RF's miss?
    # For each pulse the P/ET detector confirmed but Nguyen's RF didn't
    # flag: reconstruct the RF's own input features for those dates and
    # check the vote fraction across all 100 trees (a confidence proxy
    # that's immune to the predict_proba normalization quirk, since it's
    # a straight count of each tree's discrete predict() call).
    # ============================================================
    print("\n" + "=" * 70)
    print("D2. SLEVIN-ONLY PULSES - how close was the RF's miss?")
    print("=" * 70)

    slevin_only = slevin[slevin["status"] != "matched"]
    rf_ok = all(f is not None and Path(f).exists() for f in (NGUYEN_DF_PULSE_CSV, NGUYEN_RF_MODEL))
    if len(slevin_only) and not rf_ok:
        print("FluxPulse feature table / classifier not given (site_config.FLUXPULSE) - D2 skipped.")
    elif len(slevin_only):
        print(f"Loading {NGUYEN_DF_PULSE_CSV.name} to reconstruct RF input features ...")
        dfp = pd.read_csv(NGUYEN_DF_PULSE_CSV,
                           usecols=["Time_full", "Time", "Month", "RECO_NT_VUT_REF", "NEE_VUT_REF", "Daily_EF", "P_ERA"],
                           parse_dates=["Time_full"])
        dfp["Time"] = pd.to_datetime(dfp["Time"])
        dfp = index_ef(dfp)
        dfp = change_nee(dfp)

        print(f"Loading RF classifier from {NGUYEN_RF_MODEL} ...")
        clf = load_compat(str(NGUYEN_RF_MODEL))

        slevin_only_rows = []
        for _, r in slevin_only.iterrows():
            mask = (dfp["Time_full"] >= r["start"]) & (dfp["Time_full"] <= r["end"])
            sub = dfp.loc[mask, RF_FEATURE_SELECT].dropna()
            if len(sub) == 0:
                continue
            X = sub.to_numpy()
            votes = np.stack([est.predict(X) for est in clf.estimators_])  # (100, n_timesteps)
            vote_fraction = votes.mean(axis=0)  # fraction of trees voting "pulse" per timestep
            slevin_only_rows.append({
                "pulse_id": r["pulse_id"], "start": r["start"], "end": r["end"],
                "n_halfhours_with_features": len(sub),
                "mean_RF_vote_fraction": float(vote_fraction.mean()),
                "max_RF_vote_fraction": float(vote_fraction.max()),
                "n_halfhours_majority_voted_pulse": int((vote_fraction >= 0.5).sum()),
            })
        slevin_only_df = pd.DataFrame(slevin_only_rows)
        slevin_only_df.to_csv(OUT_SLEVIN_ONLY_CSV, index=False)
        print(slevin_only_df.to_string(index=False))
        print("\n(mean_RF_vote_fraction close to 0.5 = a near-miss; close to 0 = a confident non-pulse call)")
        print(f"Saved: {OUT_SLEVIN_ONLY_CSV}")
    else:
        print("No Slevin-only pulses.")


if __name__ == "__main__":
    main()
