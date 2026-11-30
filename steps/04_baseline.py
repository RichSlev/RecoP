"""
04_baseline.py - pipeline step 4: the non-pulse baseline and the moisture-corrected baseline B_mc.

    Reco ~ te(TS_3, SWC_3) + s(SWC_antecedent) + s(time)        Gamma GAM, log link

Fitted on MEASURED night NEE (NEE_VUT_REF_QC = 0, NEE > 0.01) outside the confirmed pulse windows
of step 01 (excluded by timestamp), with soil QC 0/1. Drivers are clamped to the training range;
the baseline is left blank more than 10 days from the nearest training night. Applied to every
half-hour (day and night). Full description: recop/baseline.py and docs/METHOD.md.

Writes (same files as before, so steps 05-14 run unchanged):
  reco_baseline<tag>.csv
      RECO_BASE        baseline, in-sample (actual drivers)
      RECO_BASE_CV     baseline, 10-day blocks left out (out-of-sample; main validation)
      RECO_BASE_LOYO   baseline, leave-one-year-out (side result)
      RECO_MC         B_mc, moisture-corrected baseline inside pulse windows (soil water held at pre-rain value)
      RECO_NO_PULSE         the no-pulse counterfactual: dry baseline inside windows, baseline outside
      in_baseline_training, baseline_gap_guard, pulse_id, in_window
  reco_baseline_metrics<tag>.json   fit, EDF, 10-day-block CV, LOYO
  reco_baseline_model<tag>.pkl              the fitted GAM (step 05 uses it for the uncertainty band)

Requires pygam. ~5-10 min (grid search + 10 block refits + LOYO refits).
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import baseline as M  # noqa: E402
from recop.config import FLUXNET_FILE, PATHS, SOP_MODE, banner  # noqa: E402

RUN_LOYO = False    # OFF (9 Nov 2026): with s(time), a left-out year has no data to set its time level, so the
                    # log-link prediction explodes (laptop: R2 -3.8e22). Not a meaningful test for this model;
                    # the 10-day-block test is the validation (as the moving-window NT method). True = re-check.


def main():
    banner("Step 4: baseline and moisture-corrected baseline B_mc")
    t0 = time.time()
    df = M.add_time_columns(M.load_fluxnet(FLUXNET_FILE))
    pulses = M.load_pulses(PATHS["pulses_csv"])
    if "sop_mode" in pulses.columns and str(pulses["sop_mode"].iloc[0]) != SOP_MODE:
        raise SystemExit(f"ERROR: {PATHS['pulses_csv'].name} was written with SOP_MODE={pulses['sop_mode'].iloc[0]}, "
                         f"this run is SOP_MODE={SOP_MODE}. Re-run step 01.")
    df = M.add_pulse_windows(df, pulses)
    try:   # pulse calendar days of step 01 (kept in the output for step 09's gap breakdown)
        pet = pd.read_csv(PATHS["pet_method_csv"], parse_dates=["date"])
        flag = dict(zip(pet["date"].dt.date, pet["is_pulse_PET_method"].astype(bool)))
        df["is_pulse_PET_method"] = df["timestamp"].dt.date.map(flag).fillna(False).astype(bool)
    except (FileNotFoundError, KeyError):
        df["is_pulse_PET_method"] = False

    train = M.baseline_train_mask(df).to_numpy()
    X, y = M.design(df), df[M.NEE].to_numpy(float)
    print(f"Training rows: {train.sum():,} measured (QC 0) night half-hours outside {len(pulses)} pulse windows.")
    print(f"Fitting {M.BASELINE_FORMULA} ...")
    g, lo, hi = M.fit_baseline(X, y, train)
    base = M.predict_clamped(g, X, lo, hi)
    ins = M.metrics(y[train], base[train])
    edf = M.edf_report(g)
    print(f"  in-sample:               R2 {ins['R2']:.3f}  RMSE {ins['RMSE']:.3f}  Bias {ins['Bias']:+.3f}  "
          f"(n {ins['n']:,}, EDF {edf['total_edf']:.1f})")

    print(f"10-day blocks left out ({M.N_FOLDS} folds) ...")
    cv = M.block_cv(g, X, y, train, df["t_days"].to_numpy())
    m_cv = M.metrics(y[train], cv[train])
    print(f"  10-day blocks left out:  R2 {m_cv['R2']:.3f}  RMSE {m_cv['RMSE']:.3f}  Bias {m_cv['Bias']:+.3f}")

    years = df["timestamp"].dt.year.to_numpy()
    loyo, per_year, m_loyo = np.full(len(df), np.nan), [], None
    if RUN_LOYO:
        print("Leave-one-year-out (side result) ...")
        loyo, per_year = M.loyo(g, X, y, train, years)
        m_loyo = M.metrics(y[train], loyo[train])
        print(f"  leave-one-year-out:      R2 {m_loyo['R2']:.3f}  RMSE {m_loyo['RMSE']:.3f}")

    dry = M.dry_baseline(df, pulses, g, lo, hi)
    guard = M.gap_guard(df["t_days"].to_numpy(), train)
    for arr in (base, cv, loyo, dry):
        arr[guard] = np.nan
    print(f"Gap guard: {guard.sum():,} half-hours more than {M.GAP_GUARD_D} d from a training night left blank.")

    df["RECO_BASE"], df["RECO_BASE_CV"], df["RECO_BASE_LOYO"] = base, cv, loyo
    df["RECO_MC"] = dry
    df["RECO_NO_PULSE"] = np.where(df["in_window"], dry, base)
    df["in_baseline_training"] = train
    df["baseline_gap_guard"] = guard

    out_cols = ["timestamp", "TIMESTAMP_END", M.NIGHT, M.TS3, M.SWC3, M.TS5, M.SWC2, "SWC_ANTECEDENT", "t_days",
                M.NEE, M.NEE_QC, "is_pulse_PET_method", "pulse_id", "in_window", "hours_since_onset",
                "RECO_BASE", "RECO_BASE_CV", "RECO_BASE_LOYO", "RECO_MC", "RECO_NO_PULSE",
                "in_baseline_training", "baseline_gap_guard"]
    out = df[[c for c in out_cols if c in df.columns]].rename(columns={"timestamp": "TIMESTAMP_START"})
    out.to_csv(PATHS["baseline_csv"], index=False)

    with open(PATHS["baseline_model_pkl"], "wb") as f:
        pickle.dump({"gam": g, "lo": lo, "hi": hi, "cols": M.BASE_COLS, "t0": str(df["timestamp"].min())}, f)

    PATHS["baseline_metrics_json"].write_text(json.dumps({
        "sop_mode": SOP_MODE, "model": M.BASELINE_FORMULA,
        "training": "night, NEE_VUT_REF_QC = 0, NEE > 0.01, soil QC 0/1, outside pulse windows (timestamp)",
        "in_sample": ins, "edf": edf,
        "block_cv": {"block_days": M.BLOCK_DAYS, "folds": M.N_FOLDS, "out_of_fold": m_cv},
        "loyo": {"out_of_fold": m_loyo, "per_year": per_year},
        "gap_guard_days": M.GAP_GUARD_D, "n_gap_guard_halfhours": int(guard.sum()),
    }, indent=2, default=float), encoding="utf-8")
    print(f"Saved: {PATHS['baseline_csv'].name}, {PATHS['baseline_metrics_json'].name}, "
          f"{PATHS['baseline_model_pkl'].name}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
