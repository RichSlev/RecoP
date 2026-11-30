"""
01_detect_pulses.py - Birch pulse detection from precipitation and ET alone (NEE is never read
for detection or windowing).

  Step 1  candidate rewetting events: rolling 6-h gauge rain >= 5 mm; onset traced back to the
          first wet half-hour
  Step 2  antecedent dryness: P-ET deficit clock at onset >= its 50th percentile in the record
  Step 3  ET evidence: post-rain daily ET z-score vs a 14-day pre-event baseline, confirmed when
          above the 95th percentile of an empirical null (random background days)
  Step 4  active window: rain onset (SOP) to the end of the ET evidence (EOP); overlapping
          windows merged

Outputs (read by every later step): pulse_events.csv, unconfirmed_rain_events.csv,
pulse_events_PET_method_gauge.csv, diagnostics and plots.

Notes on the FLUXNET product (kept from the development history):

WHAT CHANGED, AND WHY (read this before trusting the output):

1. Missing-value sentinel: FLUXNET-standard files use -9999 for missing data,
   not NaN. Loaded with na_values=-9999 so masking/aggregation behaves
   correctly. (Every column that matters here still exists; -9999 is not a
   "column missing" problem, just a "read it right" problem.)

2. Precipitation channel: this file's RAW gauge column (P) is 100% missing
   (-9999 on every single row, checked). The only continuously-populated
   precip series is P_F, and its own QC flag (P_F_QC) is 2 on every single
   row - meaning P_F is entirely ERA5 reanalysis, not this tower's tipping-
   bucket gauge. CAVEAT: reanalysis precipitation is coarser and less exact
   about event timing than a real gauge. Candidate rewetting events detected
   here may not line up as tightly with actual rainfall onset/offset as
   v2's postprocessed-data pipeline (which uses the real gauge, P_RAIN_1_1_1).
   Worth keeping in mind if this detector's confirmed-pulse count or windows
   diverge noticeably from the postprocessed-data pipeline's.

3. ET is not a native column in this product - it reports latent heat flux
   instead. Derived here as:
       ET_mm_per_step = LE_CORR * TIMESTEP_SECONDS / LATENT_HEAT_VAPORIZATION_J_KG
   using LE_CORR (the energy-balance-corrected flux, FLUXNET's recommended
   variable for real flux magnitude - not LE_F_MDS, which is only the MDS
   gap-filling target) and a fixed latent heat of vaporization of 2.45 MJ/kg
   (the standard approximation used across FLUXNET/AmeriFlux processing;
   the small temperature dependence isn't worth the added complexity here).

4. ET usability mask: the postprocessed-data script combines SIX flags
   (QC-pass, LE spike, LE range, precip-contamination, downtime, low-
   turbulence). None of those six exist individually in this product -
   instead it reports one composite QC code per half-hour (LE_F_MDS_QC:
   0=measured, 1=good-quality gapfill, 2=medium, 3=poor/long-gap gapfill),
   which already absorbs turbulence/spike/downtime quality into the gap-
   filling rank it was assigned during ONEFlux processing. Using QC==0 only
   (ET_QC_MAX=0, i.e. keep actually-measured half-hours, drop every gap-
   filled one) is the closest equivalent to the original's strict multi-flag
   AND, and lands at a similar overall usable fraction (~45% here vs ~55%
   there - checked). Loosen via ET_QC_MAX below if more coverage is wanted.
   Nothing here needs a separate rain-contamination gate: v2 of the
   postprocessed pipeline already established rain doesn't contaminate this
   tower's IRGA, and this product doesn't expose that flag anyway - so this
   script never had a contamination gate to remove in the first place.

5. Night flag: this product ships a ready-made NIGHT column (solar-geometry
   based), used directly instead of reconstructing one from a PPFD
   threshold - more reliable, and simpler.

6. NEE diagnostics (never used in detection - attached to confirmed pulses
   afterward, purely descriptive): NEE_VUT_REF / NEE_VUT_REF_QC instead of
   FC_1_1_1 / fc_usable_flag. QC in {0, 1} (measured or good gapfill) counts
   as usable, matching Current Nighttime Reco Predictor.py's own
   GOOD_QC_VALUES for consistency across the FLUXNET-side scripts.

7. NEW: also writes pulse_events_PET_method.csv (date, P_daily_mm,
   ET_daily_mm, P_over_ET, is_pulse_PET_method) - the per-day flag table
   Current Nighttime Reco Predictor.py reads to exclude pulse days from its
   baseline Reco fit. The existing file under that name was NOT a real
   product of this detection method (ET_daily_mm was 0.0 throughout and
   47% of all days were flagged "pulse", versus ~5% from genuine confirmed-
   pulse windows). This script writes a per-source file instead
   (pulse_events_PET_method_era5.csv / _gauge.csv) rather than overwriting
   the canonical name directly - promote whichever is chosen once both have
   been compared.

8. PRECIP_SOURCE toggle: "ERA5" (P_F/P_ERA, identical, threshold recalibrated
   to 40mm/6h after a threshold sweep found the original 5mm/6h setting
   produced 399 candidates - 4.6x the gauge's 86 - because ERA5 shows 6-14x
   the gauge's annual rainfall here) or "GAUGE" (the tower's own P_RAIN_1_1_1,
   merged onto this file's timestamps from the postprocessed pipeline; kept
   at the original 5mm/6h threshold since it's the same measurement v1 used).
   See the PRECIP_SOURCE constant below for the full calibration/caveat notes.

Steps 1-4 themselves (candidate detection, deficit clock, ET-evidence-vs-
null confirmation, active window) are UNCHANGED from precip_et_pulse_
detection.py - copied verbatim, since none of that logic depends on which
product the canonical columns came from.

Run: F5 (or run_all.py). Inputs come from step 00 (site_config.py).
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop.config import SOP_MODE, RUN_TAG, banner, cwd_precip  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

# ========================================================================
# SETTINGS
# ========================================================================

SCRIPT_DIR = Path(__file__).parent
import sys as _sys; _sys.path.insert(0, str(SCRIPT_DIR.resolve().parent))
from recop import paths as P  # all data/output paths (site_config.py)
DATA_DIR = P.ROOT  # paths come from site_config.py via paths.py
INPUT_FILE = P.FLUXNET_CSV

# --- PRECIP_SOURCE selects which precipitation record drives Step 1.
# "ERA5"  = P_F / P_ERA from the FLUXNET file (KE-Kpt: CONFIRMED IDENTICAL
#           (checked: byte-for-byte equal across all 122,736 rows - P_F applies
#           no bias correction to precip, whatever the file's name suggests).
#           Also checked against the tower gauge: ERA5 annual totals run 6-14x
#           higher every year (e.g. 2018: 4107mm ERA5 vs 301mm gauge) - well
#           beyond typical ERA5 tropical wet bias (10-30%) and beyond what the
#           gauge's own ~29% missingness could explain. At the original 5mm/6h
#           threshold this produced 399 candidates (median 2.5 days apart, vs
#           the gauge's 86 over the same period) - not usable as-is. Recalibrated
#           here to PRECIP_THRESHOLD_MM_ERA5=40, chosen from a threshold sweep
#           (5/10/15/20/25/30/40/50/75/100mm) as the point candidate count (73)
#           and spacing (median 7.2 days) both land close to the gauge's own
#           climatology, without cherry-picking down to an arbitrarily small
#           "sane-looking" count.
# "GAUGE" = P_RAIN_1_1_1, the tower's own rain gauge, from this site's
#           postprocessed EddyPro output (birch_pulse_pipeline_v2's
#           KE_kpt_postprocessed_v2.csv), merged onto this file's timestamp
#           index. Known limitation: ~29% missing overall and a full dead year
#           (2021 sums to 0.000mm - almost certainly sensor downtime, not a
#           rain-free year) - gaps are treated as 0 precip for that half-hour
#           (same convention as the rest of this algorithm), which will
#           under-detect real storms during those gaps. Coverage also only
#           starts 2018-07-27 (postprocessing's own record start), ~7 months
#           later than the FLUXNET file.
#
#           CALIBRATION HISTORY (2026-09-08): a hand-reviewed ground-truth set
#           was built in the Birch Pulse Explorer artifact against this run's
#           original 21-pulse output (5.0mm threshold) - 7 duplicates removed,
#           boundaries dragged to match the real NEE trace. A follow-up
#           attempt lowered PRECIP_THRESHOLD_MM to 0.05mm to also catch pulses
#           the reviewer found by eye but the algorithm missed entirely
#           (candidates 86 -> 224, confirmed 21 -> 71). That went too far:
#           even after merging overlapping active windows it left 45 confirmed
#           pulses against an 18-pulse reviewed set - 27 extra, and neither a
#           combined ET+EF evidence threshold nor a 7-feature logistic-
#           regression classifier (leave-one-out CV: 61% recall, 69% precision
#           at best) could separate true from extra without either losing most
#           of the reviewed pulses or admitting several extras - real overlap
#           in P/ET/EF feature space, not a tuning failure. Reverted back to
#           the original 5.0mm threshold and 14/5-day baseline/evidence
#           windows on that basis - see merge_overlapping_active_windows() and
#           find_active_window()'s peak-anchored SOP for the two rules that
#           came out of the reviewed set instead:
#             1. Every one of the 7 duplicates the reviewer removed had
#                OVERLAPPING ACTIVE WINDOWS with its neighbor (2.8-5.3 days of
#                overlap, 7 for 7) - not a candidate-merging problem (their
#                raw onset gaps ranged 9.5h to 73.5h, too inconsistent for one
#                MERGE_GAP_HOURS value to fix). Handled by a post-confirmation
#                step, merge_overlapping_active_windows(), run after
#                classify_candidates().
#             2. The reviewer's boundary edits skewed the confirmed pulses'
#                start (SOP) later than the algorithm's rain-onset-based
#                placement - consistent with marking where the ecosystem
#                response itself is centered, not when it started raining.
#                find_active_window() now anchors pulse_active_start on
#                et_evidence_peak_date (the day the ET-evidence z-score peaks
#                within the confirmed window) instead of the candidate's rain
#                onset - still P/ET-only, no NEE read, so non-circularity is
#                unchanged.
PRECIP_SOURCE = "GAUGE"                    # "ERA5" or "GAUGE"
PRECIP_THRESHOLD_MM_ERA5 = 40.0            # see calibration note above
PRECIP_THRESHOLD_MM_GAUGE = 5.0            # back to original - see calibration history above

GAUGE_SOURCE_CSV = P.GAUGE_CSV
GAUGE_COL_TIMESTAMP = "datetime"
GAUGE_COL_PRECIP = "P_RAIN_1_1_1"

# RUN_TAG comes from pipeline_config.py: "" for SOP_MODE="RAIN_ONSET" (default, plain
# file names), "_sopnee" for the original NEE-peak SOP (sensitivity run).
OUTPUT_DIR = P.OUT_DIR / f"precip_et_pulse_outputs_fluxnet_{PRECIP_SOURCE.lower()}{RUN_TAG}"
PET_METHOD_CSV = P.OUT_DIR / f"pulse_events_PET_method_{PRECIP_SOURCE.lower()}{RUN_TAG}.csv"

# --- column mapping: FLUXNET-standard names (step 00 writes the standardised flux file) ---
COL_TIMESTAMP = "TIMESTAMP_START"          # int, e.g. 201801010000 -> %Y%m%d%H%M
COL_PRECIP_ERA5 = "P_F"                    # identical to P_ERA - see PRECIP_SOURCE note
COL_LE = "LE_CORR"                         # energy-balance-corrected latent heat, W m-2
COL_LE_QC = "LE_F_MDS_QC"                  # 0=measured,1=good gapfill,2=medium,3=poor
COL_NIGHT = "NIGHT"                        # 1 = nighttime (solar-geometry based)
COL_NEE = "NEE_VUT_REF"
COL_NEE_QC = "NEE_VUT_REF_QC"
MISSING_VALUE_SENTINEL = -9999

ET_QC_MAX = 0                              # keep only LE_F_MDS_QC <= this (0 = measured only)
NEE_GOOD_QC_VALUES = [0, 1]                # measured or good-quality gapfill

LATENT_HEAT_VAPORIZATION_J_KG = 2.45e6     # standard FLUXNET/AmeriFlux approximation

# --- Step 1: candidate rewetting events (precipitation only) ---
PRECIP_THRESHOLD_MM = PRECIP_THRESHOLD_MM_ERA5 if PRECIP_SOURCE == "ERA5" else PRECIP_THRESHOLD_MM_GAUGE
PRECIP_AGG_WINDOW_HOURS = 6.0
MEASURABLE_PRECIP_MM = 0.1
MERGE_GAP_HOURS = 6.0
TRACE_MAX_GAP_STEPS = 1
OFFSET_DRY_GAP_HOURS = 3.0

# --- Step 2: water-balance deficit clock -> antecedent-dryness precondition ---
DEFICIT_WARMUP_DAYS = 30.0
DEFICIT_PERCENTILE_MIN = 50.0

# --- Step 3: post-rain ET evidence, at daily resolution ---
BASELINE_DAYS = 14.0
EVIDENCE_LAG_DAYS = 1.0
EVIDENCE_DAYS = 5.0
MIN_DAILY_ET_COVERAGE = 0.5
MIN_BASELINE_DAYS_AVAILABLE = 5
MIN_EVIDENCE_DAYS_AVAILABLE = 2
ET_BASELINE_SIGMA_FLOOR_MM = 0.1
RETURN_TO_BASELINE_Z = 1.0

# --- statistical confirmation against an empirical background null ---
SUGGEST_NULL_PERCENTILE_MODE = False
N_BACKGROUND_SAMPLES = 200
NULL_PERCENTILE = 95.0
NULL_MIN_SPACING_DAYS = 7.0
RANDOM_SEED = 42

SAVE_OVERVIEW_PLOT = True

# ----------------------------------------------------------------------
# Canonical internal column names (Steps 1-4 read only these).
# ----------------------------------------------------------------------
TIMESTAMP = "timestamp"
PRECIP = "precip_mm"
ET = "et_mm"
NEE = "nee_raw"
NEE_USABLE = "nee_usable"
IS_NIGHT = "is_night"


@dataclass
class Config:
    precip_threshold_mm: float = 5.0
    precip_agg_window_hours: float = 6.0
    measurable_precip_mm: float = 0.1
    merge_gap_hours: float = 6.0
    trace_max_gap_steps: int = 1
    offset_dry_gap_hours: float = 3.0

    deficit_warmup_days: float = 30.0
    deficit_percentile_min: float = 50.0

    baseline_days: float = 14.0
    evidence_lag_days: float = 1.0
    evidence_days: float = 5.0
    min_daily_et_coverage: float = 0.5
    min_baseline_days_available: int = 5
    min_evidence_days_available: int = 2
    et_baseline_sigma_floor_mm: float = 0.1
    return_to_baseline_z: float = 1.0

    n_background_samples: int = 200
    null_percentile: float = 95.0
    null_min_spacing_days: float = 7.0
    random_seed: int = 42

    timestep_minutes: float = 30.0


# ========================================================================
# LOADING / MASKING (the FLUXNET-specific part)
# ========================================================================

def load_gauge_precip(index_timestamps: pd.Series) -> pd.Series:
    """Loads the tower's own rain gauge (P_RAIN_1_1_1) from this site's
    postprocessed EddyPro output and aligns it onto the FLUXNET file's own
    timestamp index. Left join - timestamps in the FLUXNET file with no
    match in the postprocessed record (it starts 2018-07-27, ~7 months later)
    come back NaN, same as any other instrument gap."""
    if not GAUGE_SOURCE_CSV.exists():
        raise SystemExit(f"ERROR: gauge source file not found: {GAUGE_SOURCE_CSV}")
    gauge = pd.read_csv(GAUGE_SOURCE_CSV, usecols=[GAUGE_COL_TIMESTAMP, GAUGE_COL_PRECIP])
    gauge[GAUGE_COL_TIMESTAMP] = pd.to_datetime(gauge[GAUGE_COL_TIMESTAMP])
    gauge = gauge.drop_duplicates(subset=[GAUGE_COL_TIMESTAMP], keep="first").set_index(GAUGE_COL_TIMESTAMP)
    merged = gauge[GAUGE_COL_PRECIP].reindex(index_timestamps).to_numpy(dtype=float)
    n_missing = int(np.isnan(merged).sum())
    print(f"NOTE: precip channel is the tower's own rain gauge (P_RAIN_1_1_1) from "
          f"{GAUGE_SOURCE_CSV.name}, merged onto this file's timestamps. "
          f"{n_missing}/{len(merged)} steps have no gauge reading (gauge gaps count as no rain for the "
          f"trigger; see CWD_GAP_FILL in site_config.py for the deficit clock).")
    return pd.Series(merged, index=index_timestamps.index)


def load_and_resolve_columns(input_file: Path) -> pd.DataFrame:
    path = Path(input_file)
    if not path.exists():
        raise SystemExit(f"ERROR: input file not found: {path}")

    required = [COL_TIMESTAMP, COL_PRECIP_ERA5, COL_LE, COL_LE_QC, COL_NIGHT, COL_NEE, COL_NEE_QC]
    df = pd.read_csv(path, na_values=MISSING_VALUE_SENTINEL)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(
            f"ERROR: missing required column(s) in {path.name}: {missing}\n"
            f"Available columns:\n  " + ", ".join(sorted(df.columns))
        )

    df[TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP].astype("int64").astype(str), format="%Y%m%d%H%M")
    df[NEE] = df[COL_NEE].astype(float)
    df[NEE_USABLE] = df[COL_NEE_QC].isin(NEE_GOOD_QC_VALUES)
    df[IS_NIGHT] = df[COL_NIGHT].astype(float) >= 0.5

    n_before = len(df)
    df = df.dropna(subset=[TIMESTAMP]).drop_duplicates(subset=[TIMESTAMP], keep="first")
    df = df.sort_values(TIMESTAMP).reset_index(drop=True)
    if len(df) < n_before:
        print(f"NOTE: dropped {n_before - len(df)} rows with missing/duplicate timestamps.")

    if PRECIP_SOURCE == "GAUGE":
        df[PRECIP] = load_gauge_precip(df[TIMESTAMP]).to_numpy()
    else:
        df[PRECIP] = df[COL_PRECIP_ERA5].astype(float)
        n_precip_bad = int((df[PRECIP].isna()).sum())
        print(f"NOTE: precip channel is P_F/P_ERA (identical, ERA5-reanalysis-derived - see "
              f"PRECIP_SOURCE note, threshold recalibrated to {PRECIP_THRESHOLD_MM_ERA5}mm/6h). "
              f"{n_precip_bad}/{len(df)} steps missing.")

    return df


def infer_timestep_minutes(df: pd.DataFrame) -> float:
    diffs = pd.DatetimeIndex(df[TIMESTAMP]).to_series().diff().dt.total_seconds().dropna()
    return float(diffs.median() / 60.0)


def derive_et_and_mask(df: pd.DataFrame, timestep_minutes: float) -> pd.DataFrame:
    """ET_mm = LE_CORR * timestep_seconds / latent_heat_of_vaporization, then
    set to NaN wherever LE_F_MDS_QC exceeds ET_QC_MAX (default: keep only
    actually-measured half-hours). See module docstring caveats #3-#4."""
    df = df.copy()
    timestep_seconds = timestep_minutes * 60.0
    et_mm = df[COL_LE].astype(float) * timestep_seconds / LATENT_HEAT_VAPORIZATION_J_KG

    qc = df[COL_LE_QC]
    usable = qc.notna() & (qc <= ET_QC_MAX)
    df[ET] = et_mm.where(usable)

    n_usable = df[ET].notna().sum()
    print(f"ET usability mask (LE_F_MDS_QC <= {ET_QC_MAX}): "
          f"{n_usable}/{len(df)} steps ({100 * n_usable / len(df):.1f}%) usable.")
    return df


# ========================================================================
# SHARED HELPERS (unchanged from precip_et_pulse_detection.py)
# ========================================================================

def true_runs(mask: np.ndarray) -> List[tuple]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(edges[0::2].tolist(), (edges[1::2] - 1).tolist()))


def rolling_precip_sum(df: pd.DataFrame, window_hours: float) -> np.ndarray:
    s = pd.Series(df[PRECIP].fillna(0).to_numpy(dtype=float), index=pd.DatetimeIndex(df[TIMESTAMP]))
    return s.rolling(f"{window_hours}h", min_periods=1).sum().to_numpy()


# ========================================================================
# STEP 1 - CANDIDATE REWETTING EVENTS (precipitation only)
# ========================================================================

def trace_true_onset(precip: np.ndarray, ts: pd.DatetimeIndex, run_start_idx: int,
                      lookback_hours: float, measurable_mm: float, max_gap_steps: int) -> int:
    limit_time = ts[run_start_idx] - pd.Timedelta(hours=lookback_hours)
    onset_idx = run_start_idx
    i = run_start_idx - 1
    gap = 0
    while i >= 0 and ts[i] >= limit_time:
        if precip[i] > measurable_mm:
            onset_idx = i
            gap = 0
        else:
            gap += 1
            if gap > max_gap_steps:
                break
        i -= 1
    return onset_idx


def trace_true_offset(precip: np.ndarray, ts: pd.DatetimeIndex, run_end_idx: int,
                       dry_gap_hours: float, measurable_mm: float) -> int:
    n = len(precip)
    offset_idx = run_end_idx
    j = run_end_idx + 1
    dry_since = None
    while j < n:
        if precip[j] > measurable_mm:
            offset_idx = j
            dry_since = None
        else:
            if dry_since is None:
                dry_since = ts[j]
            elif (ts[j] - dry_since) >= pd.Timedelta(hours=dry_gap_hours):
                break
        j += 1
    return offset_idx


def build_candidate_rain_events(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    ts = pd.DatetimeIndex(df[TIMESTAMP])
    precip = df[PRECIP].fillna(0).to_numpy(dtype=float)

    rolling_sum = rolling_precip_sum(df, cfg.precip_agg_window_hours)
    triggered = rolling_sum >= cfg.precip_threshold_mm
    runs = true_runs(triggered)
    if not runs:
        return pd.DataFrame(columns=["rain_event_id", "onset", "offset", "total_precip_mm",
                                     "trigger_max_6h_mm", "precip_6h_before_to_offset_mm"])

    traced = []
    for start_idx, end_idx in runs:
        onset_idx = trace_true_onset(precip, ts, start_idx, cfg.precip_agg_window_hours,
                                      cfg.measurable_precip_mm, cfg.trace_max_gap_steps)
        offset_idx = trace_true_offset(precip, ts, end_idx, cfg.offset_dry_gap_hours,
                                        cfg.measurable_precip_mm)
        traced.append([onset_idx, offset_idx])

    merge_gap = pd.Timedelta(hours=cfg.merge_gap_hours)
    merged = [traced[0]]
    for onset_idx, offset_idx in traced[1:]:
        prev_offset_idx = merged[-1][1]
        if ts[onset_idx] - ts[prev_offset_idx] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], offset_idx)
        else:
            merged.append([onset_idx, offset_idx])

    rows = []
    for rain_event_id, (onset_idx, offset_idx) in enumerate(merged, start=1):
        rows.append({
            "rain_event_id": rain_event_id,
            "onset": ts[onset_idx],
            "offset": ts[offset_idx],
            "onset_idx": int(onset_idx),
            "offset_idx": int(offset_idx),
            "total_precip_mm": float(np.nansum(precip[onset_idx:offset_idx + 1])),
            # Issue D2: the trigger is the 6-h rolling sum, which can include rain from an earlier
            # shower that the onset trace stops before (TRACE_MAX_GAP_STEPS); so total_precip_mm can be
            # < the threshold. Report the triggering amount too (reporting only; detection unchanged).
            "trigger_max_6h_mm": float(np.nanmax(rolling_sum[onset_idx:offset_idx + 1])),
            "precip_6h_before_to_offset_mm": float(np.nansum(precip[
                max(int(np.searchsorted(ts, ts[onset_idx] - pd.Timedelta(hours=cfg.precip_agg_window_hours))), 0)
                :offset_idx + 1])),
        })
    return pd.DataFrame(rows)


# ========================================================================
# STEP 2 - WATER-BALANCE DEFICIT CLOCK -> ANTECEDENT-DRYNESS PRECONDITION
# ========================================================================

def build_deficit_clock(df: pd.DataFrame) -> np.ndarray:
    # Issue D1: gauge gaps optionally filled with scaled ERA5 for the clock only (pipeline_config.CWD_GAP_FILL)
    rain = df[PRECIP] if PRECIP_SOURCE == "ERA5" else cwd_precip(df[PRECIP], df[COL_PRECIP_ERA5], "_step01")
    precip = np.nan_to_num(np.asarray(rain, dtype=float), nan=0.0)
    et = df[ET].to_numpy(dtype=float)

    deficit = np.empty(len(df), dtype=float)
    running = 0.0
    for i in range(len(df)):
        delta = (et[i] if np.isfinite(et[i]) else 0.0) - precip[i]
        running = max(0.0, running + delta)
        deficit[i] = running
    return deficit


def attach_deficit_precondition(candidates_df: pd.DataFrame, df: pd.DataFrame,
                                 deficit: np.ndarray, cfg: Config) -> pd.DataFrame:
    if len(candidates_df) == 0:
        return candidates_df

    ts = pd.DatetimeIndex(df[TIMESTAMP])
    record_start = ts.min()
    min_history = pd.Timedelta(days=cfg.deficit_warmup_days)

    onset_deficit, deficit_pct, precondition_pass, precondition_reason, history_days = [], [], [], [], []
    for _, cand in candidates_df.iterrows():
        onset_idx = int(cand["onset_idx"])
        d = deficit[max(onset_idx - 1, 0)]
        onset_deficit.append(float(d))

        history_span = cand["onset"] - record_start
        history_days.append(float(history_span.total_seconds() / 86400.0))

        history_vals = deficit[:onset_idx]
        history_vals = history_vals[np.isfinite(history_vals)]

        if history_span < min_history or len(history_vals) < 10:
            deficit_pct.append(np.nan)
            precondition_pass.append(False)
            precondition_reason.append("insufficient_deficit_history")
            continue

        pct = float(100.0 * np.mean(history_vals <= d)) if np.isfinite(d) else np.nan
        deficit_pct.append(pct)
        passed = np.isfinite(pct) and pct >= cfg.deficit_percentile_min
        precondition_pass.append(bool(passed))
        precondition_reason.append("ok" if passed else "antecedent_deficit_below_percentile_min")

    out = candidates_df.copy()
    out["antecedent_deficit_mm"] = onset_deficit
    out["antecedent_deficit_percentile"] = deficit_pct
    out["deficit_precondition_pass"] = precondition_pass
    out["deficit_precondition_reason"] = precondition_reason
    out["deficit_history_days"] = history_days
    return out


# ========================================================================
# STEP 3 - POST-RAIN ET EVIDENCE (daily resolution)
# ========================================================================

def compute_daily_et(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    ts = pd.DatetimeIndex(df[TIMESTAMP])
    et = df[ET].to_numpy(dtype=float)
    steps_per_day = 24.0 * 60.0 / cfg.timestep_minutes

    tmp = pd.DataFrame({"date": ts.date, "et": et})
    grouped = tmp.groupby("date")["et"]
    n_valid = grouped.apply(lambda s: int(np.isfinite(s).sum()))
    mean_valid = grouped.apply(lambda s: float(np.nanmean(s)) if np.isfinite(s).sum() > 0 else np.nan)

    daily = pd.DataFrame({"n_valid": n_valid})
    daily["coverage_frac"] = daily["n_valid"] / steps_per_day
    daily["daily_et_mm"] = mean_valid * steps_per_day
    daily["trustworthy"] = daily["coverage_frac"] >= cfg.min_daily_et_coverage
    daily.index = pd.to_datetime(daily.index)
    daily = daily.sort_index()
    return daily


def et_evidence(daily_et: pd.DataFrame, onset_date: pd.Timestamp, offset_date: pd.Timestamp,
                 cfg: Config) -> dict:
    baseline_end = onset_date - pd.Timedelta(days=1)
    baseline_start = onset_date - pd.Timedelta(days=cfg.baseline_days)
    bmask = (daily_et.index >= baseline_start) & (daily_et.index <= baseline_end) & daily_et["trustworthy"]
    baseline_vals = daily_et.loc[bmask, "daily_et_mm"].dropna()

    result = {
        "baseline_mean_mm": np.nan, "baseline_std_mm": np.nan,
        "n_baseline_days": int(len(baseline_vals)), "n_evidence_days": 0,
        "evidence_zscore": np.nan, "evidence_peak_date": pd.NaT,
        "evidence_daily_excess_mm": None, "evidence_daily_zscore": None,
    }
    if len(baseline_vals) < cfg.min_baseline_days_available:
        return result

    baseline_mean = float(baseline_vals.mean())
    baseline_std = max(float(baseline_vals.std(ddof=0)), cfg.et_baseline_sigma_floor_mm)
    result["baseline_mean_mm"] = baseline_mean
    result["baseline_std_mm"] = baseline_std

    ev_start = offset_date + pd.Timedelta(days=cfg.evidence_lag_days)
    ev_end = ev_start + pd.Timedelta(days=cfg.evidence_days - 1)
    emask = (daily_et.index >= ev_start) & (daily_et.index <= ev_end) & daily_et["trustworthy"]
    ev_vals = daily_et.loc[emask, "daily_et_mm"].dropna()
    result["n_evidence_days"] = int(len(ev_vals))
    if len(ev_vals) < cfg.min_evidence_days_available:
        return result

    excess = ev_vals - baseline_mean
    z = excess / baseline_std
    result["evidence_zscore"] = float(z.max())
    result["evidence_peak_date"] = z.idxmax()
    result["evidence_daily_excess_mm"] = excess
    result["evidence_daily_zscore"] = z
    return result


def sample_background_anchor_dates(daily_et: pd.DataFrame, candidates_df: pd.DataFrame,
                                    cfg: Config, seed: int) -> List[pd.Timestamp]:
    all_dates = daily_et.index
    pad_days = cfg.baseline_days + cfg.evidence_lag_days + cfg.evidence_days
    pad = pd.Timedelta(days=pad_days)

    excluded = pd.Series(False, index=all_dates)
    for _, cand in candidates_df.iterrows():
        excluded |= (all_dates >= cand["onset"].normalize() - pad) & (all_dates <= cand["offset"].normalize() + pad)

    min_time = all_dates.min() + pd.Timedelta(days=cfg.baseline_days)
    max_time = all_dates.max() - pd.Timedelta(days=cfg.evidence_lag_days + cfg.evidence_days)
    eligible = all_dates[(~excluded.to_numpy()) & (all_dates >= min_time) & (all_dates <= max_time)]
    if len(eligible) == 0:
        return []

    rng = np.random.default_rng(seed)
    eligible = eligible[rng.permutation(len(eligible))]

    min_spacing = pd.Timedelta(days=cfg.null_min_spacing_days)
    chosen: List[pd.Timestamp] = []
    for d in eligible:
        if all(abs(d - c) >= min_spacing for c in chosen):
            chosen.append(d)
            if len(chosen) >= cfg.n_background_samples:
                break
    return chosen


def build_null_distribution(daily_et: pd.DataFrame, cfg: Config,
                             anchor_dates: List[pd.Timestamp]) -> np.ndarray:
    zs = [et_evidence(daily_et, d, d, cfg)["evidence_zscore"] for d in anchor_dates]
    zs = np.array(zs, dtype=float)
    return zs[np.isfinite(zs)]


def percentile_rank(value: float, distribution: np.ndarray) -> float:
    distribution = np.asarray(distribution, dtype=float)
    distribution = distribution[np.isfinite(distribution)]
    if len(distribution) == 0 or not np.isfinite(value):
        return np.nan
    return float(100.0 * np.mean(distribution <= value))


def find_active_window(evidence: dict, onset: pd.Timestamp, cfg: Config) -> dict:
    """pulse_active_start stays onset-anchored here - the duplicate-merge
    decision (merge_overlapping_active_windows(), run right after
    classify_candidates()) needs the full onset-to-decay span to correctly
    recognise two candidates as the same storm response (ground truth
    validated that merge rule against onset-anchored windows, 7/7 overlap).
    The reported SOP is repositioned to the NEE peak in a separate,
    post-confirmation step - see reposition_sop_to_nee_peak() and the
    calibration-history note by PRECIP_SOURCE for why."""
    z = evidence["evidence_daily_zscore"]
    excess = evidence["evidence_daily_excess_mm"]
    peak_date = evidence["evidence_peak_date"]
    if z is None or pd.isna(peak_date):
        return {"pulse_active_start": pd.NaT, "pulse_active_end": pd.NaT,
                "pulse_active_duration_days": np.nan, "cumulative_excess_et_mm": np.nan}

    after_peak = z.loc[z.index >= peak_date]
    below = after_peak[after_peak < cfg.return_to_baseline_z]
    end_date = below.index[0] if len(below) else z.index[-1]

    window_mask = (excess.index >= peak_date) & (excess.index <= end_date)
    cum_excess = float(excess.loc[window_mask].clip(lower=0).sum())

    return {
        "pulse_active_start": onset,
        "pulse_active_end": end_date + pd.Timedelta(hours=23, minutes=30),
        "pulse_active_duration_days": float((end_date - onset.normalize()).days) + 1.0,
        "cumulative_excess_et_mm": cum_excess,
    }


# ========================================================================
# CLASSIFICATION
# ========================================================================

def classify_candidates(df: pd.DataFrame, candidates_df: pd.DataFrame, daily_et: pd.DataFrame,
                         cfg: Config) -> tuple:
    if len(candidates_df) == 0:
        return pd.DataFrame(), pd.DataFrame(), {
            "n_background_requested": cfg.n_background_samples, "n_background_used": 0,
            "null_percentile": cfg.null_percentile, "null_threshold_zscore": np.nan,
            "null_distribution_mean": np.nan, "null_distribution_std": np.nan,
            "random_seed": cfg.random_seed,
        }

    anchor_dates = sample_background_anchor_dates(daily_et, candidates_df, cfg, cfg.random_seed)
    null_distribution = build_null_distribution(daily_et, cfg, anchor_dates)
    if len(null_distribution) < 30:
        raise SystemExit(
            f"ERROR: only {len(null_distribution)} usable background samples were found to build the "
            "null distribution (need >= 30). Widen the record, lower N_BACKGROUND_SAMPLES, or reduce "
            "NULL_MIN_SPACING_DAYS/BASELINE_DAYS/EVIDENCE_DAYS."
        )
    threshold = float(np.percentile(null_distribution, cfg.null_percentile))

    pulses, unconfirmed = [], []
    pulse_id = 1
    for _, cand in candidates_df.iterrows():
        evidence = et_evidence(daily_et, cand["onset"].normalize(), cand["offset"].normalize(), cfg)

        record = {
            "onset": cand["onset"], "offset": cand["offset"],
            "total_precip_mm": cand["total_precip_mm"],
            "trigger_max_6h_mm": cand["trigger_max_6h_mm"],
            "precip_6h_before_to_offset_mm": cand["precip_6h_before_to_offset_mm"],
            "antecedent_deficit_mm": cand["antecedent_deficit_mm"],
            "antecedent_deficit_percentile": cand["antecedent_deficit_percentile"],
            "deficit_precondition_pass": cand["deficit_precondition_pass"],
            "n_baseline_days": evidence["n_baseline_days"],
            "n_evidence_days": evidence["n_evidence_days"],
            "et_baseline_mean_mm": evidence["baseline_mean_mm"],
            "et_baseline_std_mm": evidence["baseline_std_mm"],
            "et_evidence_zscore": evidence["evidence_zscore"],
            "et_evidence_peak_date": evidence["evidence_peak_date"],
            "et_evidence_percentile_rank": percentile_rank(evidence["evidence_zscore"], null_distribution),
        }

        clears_null = np.isfinite(evidence["evidence_zscore"]) and evidence["evidence_zscore"] >= threshold
        confirmed = bool(cand["deficit_precondition_pass"]) and clears_null

        if confirmed:
            window = find_active_window(evidence, cand["onset"], cfg)
            record["pulse_id"] = pulse_id
            record.update(window)
            record["category"] = "birch_pulse_confirmed"
            pulses.append(record)
            pulse_id += 1
        else:
            record["rain_event_id"] = int(cand["rain_event_id"])
            if not cand["deficit_precondition_pass"]:
                record["reason_unconfirmed"] = cand["deficit_precondition_reason"]
            elif not np.isfinite(evidence["evidence_zscore"]):
                record["reason_unconfirmed"] = "insufficient_et_evidence_data"
            else:
                record["reason_unconfirmed"] = "et_zscore_below_null_threshold"
            record["category"] = "rain_event_no_confirmed_pulse"
            unconfirmed.append(record)

    pulses_df = pd.DataFrame(pulses)
    if len(pulses_df):
        pulses_df = pulses_df[["pulse_id"] + [c for c in pulses_df.columns if c != "pulse_id"]]
    unconfirmed_df = pd.DataFrame(unconfirmed)
    if len(unconfirmed_df):
        unconfirmed_df = unconfirmed_df[["rain_event_id"] + [c for c in unconfirmed_df.columns if c != "rain_event_id"]]

    null_summary = {
        "n_background_requested": cfg.n_background_samples,
        "n_background_used": len(null_distribution),
        "null_percentile": cfg.null_percentile,
        "null_threshold_zscore": threshold,
        "null_distribution_mean": float(np.mean(null_distribution)),
        "null_distribution_std": float(np.std(null_distribution)),
        "random_seed": cfg.random_seed,
    }
    return pulses_df, unconfirmed_df, null_summary


def suggest_null_percentile(df: pd.DataFrame, candidates_df: pd.DataFrame, daily_et: pd.DataFrame,
                             cfg: Config) -> None:
    anchor_dates = sample_background_anchor_dates(daily_et, candidates_df, cfg, cfg.random_seed)
    null_distribution = build_null_distribution(daily_et, cfg, anchor_dates)

    print(f"\nSUGGEST_NULL_PERCENTILE_MODE diagnostic: {len(candidates_df)} candidate rain events; "
          f"null distribution built from {len(null_distribution)} background anchor days.")
    if len(null_distribution) < 30:
        print("Too few background samples - widen the record, lower N_BACKGROUND_SAMPLES, or reduce "
              "NULL_MIN_SPACING_DAYS/BASELINE_DAYS/EVIDENCE_DAYS.")
        return

    percentiles = [50, 75, 90, 95, 97.5, 99]
    print("\nBackground (null) ET evidence z-score distribution:")
    for p, v in zip(percentiles, np.percentile(null_distribution, percentiles)):
        print(f"  p{p:>4}: {v:.2f}")

    cand_zs = np.array([
        et_evidence(daily_et, c["onset"].normalize(), c["offset"].normalize(), cfg)["evidence_zscore"]
        for _, c in candidates_df.iterrows()
    ], dtype=float)
    valid = cand_zs[np.isfinite(cand_zs)]
    print(f"\nCandidate ET evidence z-scores: {len(valid)} of {len(candidates_df)} finite.")
    for p in percentiles:
        thresh = np.percentile(null_distribution, p)
        n_clear = int(np.sum(valid >= thresh))
        print(f"  at NULL_PERCENTILE={p}: {n_clear}/{len(candidates_df)} candidates clear z >= {thresh:.2f} "
              f"(before the deficit precondition gate).")


# ========================================================================
# POST-CONFIRMATION MERGE - two confirmed pulses whose ACTIVE WINDOWS
# overlap get combined into one. Added after ground-truth review (see the
# recalibration note by PRECIP_SOURCE) found every one of 7 manually-removed
# "duplicate" pulses had this exact property (2.8-5.3 days of active-window
# overlap, 7 for 7) - their raw candidate onset gaps were too inconsistent
# (9.5h to 73.5h) for any single MERGE_GAP_HOURS to catch at the candidate
# stage, but the active-window overlap test was unanimous.
# ========================================================================

def merge_overlapping_active_windows(pulses_df: pd.DataFrame) -> pd.DataFrame:
    if len(pulses_df) <= 1:
        return pulses_df

    rows = pulses_df.sort_values("pulse_active_start").to_dict("records")
    merged = [dict(rows[0])]
    for row in rows[1:]:
        prev = merged[-1]
        if row["pulse_active_start"] <= prev["pulse_active_end"]:
            # Combine: earliest onset/active-start, latest offset/active-end.
            # Precondition/baseline stats are carried over from whichever of
            # the two cleared a higher ET evidence z-score, since that's the
            # trigger that actually drove the confirmed response.
            stronger, weaker = (prev, row) if prev["et_evidence_zscore"] >= row["et_evidence_zscore"] else (row, prev)
            combined = dict(stronger)
            combined["onset"] = min(prev["onset"], row["onset"])
            combined["offset"] = max(prev["offset"], row["offset"])
            combined["pulse_active_start"] = min(prev["pulse_active_start"], row["pulse_active_start"])
            combined["pulse_active_end"] = max(prev["pulse_active_end"], row["pulse_active_end"])
            combined["pulse_active_duration_days"] = float(
                (combined["pulse_active_end"].normalize() - combined["pulse_active_start"].normalize()).days
            ) + 1.0
            combined["total_precip_mm"] = prev["total_precip_mm"] + row["total_precip_mm"]
            combined["trigger_max_6h_mm"] = max(prev["trigger_max_6h_mm"], row["trigger_max_6h_mm"])
            combined["precip_6h_before_to_offset_mm"] = (prev["precip_6h_before_to_offset_mm"]
                                                         + row["precip_6h_before_to_offset_mm"])
            combined["cumulative_excess_et_mm"] = prev["cumulative_excess_et_mm"] + row["cumulative_excess_et_mm"]
            prev_ids = str(prev.get("merged_from_pulse_ids") or prev.get("pulse_id", "")).split(";")
            row_ids = str(row.get("merged_from_pulse_ids") or row.get("pulse_id", "")).split(";")
            combined["merged_from_pulse_ids"] = ";".join(sorted(set(prev_ids + row_ids), key=lambda x: int(x)))
            merged[-1] = combined
        else:
            merged.append(dict(row))

    out = pd.DataFrame(merged).sort_values("pulse_active_start").reset_index(drop=True)
    out["pulse_id"] = range(1, len(out) + 1)
    cols = ["pulse_id"] + [c for c in out.columns if c != "pulse_id"]
    return out[cols]


# ========================================================================
# START OF PULSE (SOP) = RAIN ONSET. No NEE is read to place any window.
# ========================================================================

def set_sop_rain_onset(pulses_df: pd.DataFrame) -> pd.DataFrame:
    """Active window starts at rain onset (Step 1, precipitation only)."""
    if len(pulses_df) == 0:
        return pulses_df
    out = pulses_df.copy()
    out["sop_rain_onset"] = pd.to_datetime(out["onset"])
    out["pulse_active_start"] = out["sop_rain_onset"]
    out["sop_mode"] = SOP_MODE
    out["pulse_active_duration_days"] = (
        out["pulse_active_end"].dt.normalize() - out["pulse_active_start"].dt.normalize()
    ).dt.days + 1.0
    print("SOP = rain onset for every pulse (no NEE used to place any window).")
    return out


# ========================================================================
# NEE DIAGNOSTICS - descriptive only, never feeds detection.
# ========================================================================

def attach_nee_diagnostics(df: pd.DataFrame, pulses_df: pd.DataFrame) -> pd.DataFrame:
    if len(pulses_df) == 0:
        pulses_df = pulses_df.copy()
        for col in ["nee_mean_nighttime_during_pulse", "nee_peak_nighttime_during_pulse",
                    "nee_n_night_obs_during_pulse"]:
            pulses_df[col] = pd.Series(dtype=float)
        return pulses_df

    ts = pd.DatetimeIndex(df[TIMESTAMP])
    nee = df[NEE].where(df[NEE_USABLE]).to_numpy(dtype=float)
    is_night = df[IS_NIGHT].to_numpy(dtype=bool)

    means, peaks, n_obs = [], [], []
    for _, row in pulses_df.iterrows():
        mask = (ts >= row["pulse_active_start"]) & (ts <= row["pulse_active_end"]) & is_night
        vals = nee[mask]
        vals = vals[np.isfinite(vals)]
        means.append(float(np.mean(vals)) if len(vals) else np.nan)
        peaks.append(float(np.max(vals)) if len(vals) else np.nan)
        n_obs.append(int(len(vals)))

    pulses_df = pulses_df.copy()
    pulses_df["nee_mean_nighttime_during_pulse"] = means
    pulses_df["nee_peak_nighttime_during_pulse"] = peaks
    pulses_df["nee_n_night_obs_during_pulse"] = n_obs
    return pulses_df


def export_pulse_nee_traces(df: pd.DataFrame, pulses_df: pd.DataFrame, cfg: Config,
                             context_hours: float = 24.0) -> pd.DataFrame:
    if len(pulses_df) == 0:
        return pd.DataFrame(columns=["pulse_id", "datetime", "hours_since_onset", "is_night",
                                      "nee_raw", "nee_usable", "precip_mm", "et_mm",
                                      "in_active_window"])

    ts = pd.DatetimeIndex(df[TIMESTAMP])
    context = pd.Timedelta(hours=context_hours)

    rows = []
    for _, row in pulses_df.iterrows():
        window_start = row["pulse_active_start"] - context
        window_end = row["pulse_active_end"] + context
        mask = (ts >= window_start) & (ts <= window_end)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue

        sub = df.iloc[idx]
        hrs = (ts[idx] - row["onset"]).total_seconds() / 3600.0
        in_active = (ts[idx] >= row["pulse_active_start"]) & (ts[idx] <= row["pulse_active_end"])

        rows.append(pd.DataFrame({
            "pulse_id": int(row["pulse_id"]),
            "datetime": ts[idx],
            "hours_since_onset": hrs,
            "is_night": sub[IS_NIGHT].to_numpy(),
            "nee_raw": sub[NEE].to_numpy(dtype=float),
            "nee_usable": sub[NEE_USABLE].to_numpy(),
            "precip_mm": sub[PRECIP].to_numpy(dtype=float),
            "et_mm": sub[ET].to_numpy(dtype=float),
            "in_active_window": in_active,
        }))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def save_pulse_nee_plot(trace_df: pd.DataFrame, pulses_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    n = len(pulses_df)
    if n == 0:
        return
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)

    for i, (_, row) in enumerate(pulses_df.iterrows()):
        ax = axes[i // ncols][i % ncols]
        sub = trace_df[trace_df["pulse_id"] == row["pulse_id"]]

        good = sub[sub["nee_usable"]]
        bad = sub[~sub["nee_usable"]]
        ax.plot(good["datetime"], good["nee_raw"], color="black", linewidth=1.0, marker=".", markersize=3)
        ax.plot(bad["datetime"], bad["nee_raw"], color="black", linewidth=0.6, alpha=0.25)
        ax.axvspan(row["pulse_active_start"], row["pulse_active_end"], color="pink", alpha=0.25)
        ax.axvline(row["pulse_active_start"], color="darkorange", linestyle="--", linewidth=1.2)
        ax.axvline(row["pulse_active_end"], color="purple", linestyle="--", linewidth=1.2)
        ax.axhline(0, color="grey", linewidth=0.5)

        ax2 = ax.twinx()
        ax2.bar(sub["datetime"], sub["precip_mm"], width=0.02, color="steelblue", alpha=0.5)
        ax2.set_yticks([])

        ax.set_title(f"Pulse {int(row['pulse_id'])}: SOP {row['pulse_active_start']}", fontsize=8)
        ax.tick_params(axis="x", labelrotation=45, labelsize=6)
        ax.tick_params(axis="y", labelsize=7)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    legend_handles = [
        plt.Line2D([0], [0], color="black", marker=".", linewidth=1.0, label="NEE"),
        plt.Rectangle((0, 0), 1, 1, facecolor="pink", alpha=0.25, label="active window (SOP→EOP)"),
        plt.Line2D([0], [0], color="darkorange", linestyle="--", label="SOP"),
        plt.Line2D([0], [0], color="purple", linestyle="--", label="EOP"),
        plt.Rectangle((0, 0), 1, 1, facecolor="steelblue", alpha=0.5, label="precip (gauge)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"Confirmed pulses (n={n}): NEE (black) with precip (blue), SOP/EOP marked", y=0.995)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_overview_plot(df: pd.DataFrame, deficit: np.ndarray, daily_et: pd.DataFrame,
                        pulses_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    ts = df[TIMESTAMP]

    axes[0].bar(ts, df[PRECIP].fillna(0), width=0.02, color="steelblue")
    axes[0].set_ylabel("P_F\n(mm/30min)")

    axes[1].plot(ts, deficit, color="darkorange", linewidth=0.8)
    axes[1].set_ylabel("P-ET deficit\n(mm)")

    axes[2].plot(daily_et.index, daily_et["daily_et_mm"].where(daily_et["trustworthy"]),
                 color="seagreen", linewidth=0.8, marker=".", markersize=2)
    axes[2].set_ylabel("Daily ET\n(mm/day, from LE_CORR)")

    for ax in axes:
        for _, row in pulses_df.iterrows():
            ax.axvspan(row["pulse_active_start"], row["pulse_active_end"], color="red", alpha=0.15)

    axes[0].set_title(f"Precip-ET Birch pulse detection (FLUXNET product): "
                       f"{len(pulses_df)} confirmed pulse(s) shaded red")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ========================================================================
# pulse_events_PET_method.csv - per-day flag table for downstream scripts
# ========================================================================

def build_daily_pet_method_table(df: pd.DataFrame, daily_et: pd.DataFrame,
                                  pulses_df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day across the full record: daily P and ET
    totals, their ratio, and whether that day falls inside any confirmed
    pulse's active window (inclusive of both endpoints' calendar dates).
    This is what Current Nighttime Reco Predictor.py reads to exclude pulse
    days from its baseline Reco fit."""
    ts = pd.DatetimeIndex(df[TIMESTAMP])
    daily_p = df.groupby(ts.date)[PRECIP].sum()
    daily_p.index = pd.to_datetime(daily_p.index)

    table = pd.DataFrame({"date": daily_et.index})
    table["P_daily_mm"] = table["date"].map(daily_p).fillna(0.0)
    table["ET_daily_mm"] = table["date"].map(daily_et["daily_et_mm"])
    table["P_over_ET"] = table["P_daily_mm"] / table["ET_daily_mm"]

    is_pulse = pd.Series(False, index=table["date"])
    for _, row in pulses_df.iterrows():
        start = pd.Timestamp(row["pulse_active_start"]).normalize()
        end = pd.Timestamp(row["pulse_active_end"]).normalize()
        is_pulse.loc[(is_pulse.index >= start) & (is_pulse.index <= end)] = True
    table["is_pulse_PET_method"] = is_pulse.to_numpy()

    return table.sort_values("date").reset_index(drop=True)


# ========================================================================
# MAIN
# ========================================================================

def make_config(timestep_minutes: float) -> Config:
    """The detection settings above, as one Config (also used by the figures step)."""
    return Config(
        precip_threshold_mm=PRECIP_THRESHOLD_MM,
        precip_agg_window_hours=PRECIP_AGG_WINDOW_HOURS,
        measurable_precip_mm=MEASURABLE_PRECIP_MM,
        merge_gap_hours=MERGE_GAP_HOURS,
        trace_max_gap_steps=TRACE_MAX_GAP_STEPS,
        offset_dry_gap_hours=OFFSET_DRY_GAP_HOURS,
        deficit_warmup_days=DEFICIT_WARMUP_DAYS,
        deficit_percentile_min=DEFICIT_PERCENTILE_MIN,
        baseline_days=BASELINE_DAYS,
        evidence_lag_days=EVIDENCE_LAG_DAYS,
        evidence_days=EVIDENCE_DAYS,
        min_daily_et_coverage=MIN_DAILY_ET_COVERAGE,
        min_baseline_days_available=MIN_BASELINE_DAYS_AVAILABLE,
        min_evidence_days_available=MIN_EVIDENCE_DAYS_AVAILABLE,
        et_baseline_sigma_floor_mm=ET_BASELINE_SIGMA_FLOOR_MM,
        return_to_baseline_z=RETURN_TO_BASELINE_Z,
        n_background_samples=N_BACKGROUND_SAMPLES,
        null_percentile=NULL_PERCENTILE,
        null_min_spacing_days=NULL_MIN_SPACING_DAYS,
        random_seed=RANDOM_SEED,
        timestep_minutes=timestep_minutes,
    )


def main() -> None:
    banner("Step 1: precipitation + ET pulse detection")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_resolve_columns(INPUT_FILE)
    timestep_minutes = infer_timestep_minutes(df)
    df = derive_et_and_mask(df, timestep_minutes)

    cfg = make_config(timestep_minutes)
    print(f"Inferred timestep: {timestep_minutes:.1f} min.")

    deficit = build_deficit_clock(df)
    daily_et = compute_daily_et(df, cfg)
    print(f"Daily ET: {daily_et['trustworthy'].sum()}/{len(daily_et)} days trustworthy "
          f"(coverage >= {cfg.min_daily_et_coverage:.0%}).")

    candidates_df = build_candidate_rain_events(df, cfg)
    print(f"Step 1: {len(candidates_df)} candidate rewetting events "
          f"(precip >= {cfg.precip_threshold_mm} mm / {cfg.precip_agg_window_hours}h).")

    candidates_df = attach_deficit_precondition(candidates_df, df, deficit, cfg)
    n_precondition_pass = int(candidates_df["deficit_precondition_pass"].sum()) if len(candidates_df) else 0
    print(f"Step 2: {n_precondition_pass}/{len(candidates_df)} candidates pass the antecedent-dryness "
          f"precondition (P-ET deficit percentile >= {cfg.deficit_percentile_min}).")

    if SUGGEST_NULL_PERCENTILE_MODE:
        suggest_null_percentile(df, candidates_df, daily_et, cfg)
        return

    pulses_df, unconfirmed_df, null_summary = classify_candidates(df, candidates_df, daily_et, cfg)
    print(f"Step 3: {len(pulses_df)} confirmed Birch pulses (ET evidence z-score >= "
          f"{null_summary['null_threshold_zscore']:.2f}, the {cfg.null_percentile}th percentile of "
          f"{null_summary['n_background_used']} background days); {len(unconfirmed_df)} candidates not confirmed.")

    n_before_merge = len(pulses_df)
    pulses_df = merge_overlapping_active_windows(pulses_df)
    if len(pulses_df) < n_before_merge:
        print(f"Step 4: merged {n_before_merge - len(pulses_df)} pulse(s) with overlapping active windows "
              f"-> {len(pulses_df)} final confirmed pulses.")

    pulses_df = set_sop_rain_onset(pulses_df)

    pulses_df = attach_nee_diagnostics(df, pulses_df)
    nee_trace_df = export_pulse_nee_traces(df, pulses_df, cfg)

    # Issue D2: rain inside the traced event vs the 6-h amount that triggered it (reporting only).
    if len(pulses_df):
        low = pulses_df[pulses_df["total_precip_mm"] < cfg.precip_threshold_mm]
        print(f"Rain per pulse: traced event total vs triggering 6-h sum (>= {cfg.precip_threshold_mm:g} mm). "
              f"{len(low)} pulse(s) have a traced total below the trigger - earlier rain in the 6-h window "
              f"falls before the traced onset (onset trace stops after {cfg.trace_max_gap_steps} dry step(s))"
              + (":" if len(low) else "."))
        for _, r in low.iterrows():
            print(f"   pulse {int(r['pulse_id'])}  onset {r['onset']:%Y-%m-%d %H:%M}  traced total "
                  f"{r['total_precip_mm']:.1f} mm  trigger 6-h max {r['trigger_max_6h_mm']:.1f} mm  "
                  f"rain from 6 h before onset to offset {r['precip_6h_before_to_offset_mm']:.1f} mm")

    metadata = {
        "config": {
            "input_file": str(INPUT_FILE),
            "output_dir": str(OUTPUT_DIR),
            "et_qc_max": ET_QC_MAX,
            "precip_source": PRECIP_SOURCE,
            "precip_threshold_mm": PRECIP_THRESHOLD_MM,
            "sop_mode": SOP_MODE,
            **{k: v for k, v in cfg.__dict__.items()},
        },
        "null_distribution_summary": null_summary,
        "n_rows_input": len(df),
        "n_candidate_rain_events": len(candidates_df),
        "n_precondition_pass": n_precondition_pass,
        "n_confirmed_pulses": len(pulses_df),
        "n_unconfirmed": len(unconfirmed_df),
    }

    pulses_df.to_csv(OUTPUT_DIR / "pulse_events.csv", index=False)
    unconfirmed_df.to_csv(OUTPUT_DIR / "unconfirmed_rain_events.csv", index=False)
    nee_trace_df.to_csv(OUTPUT_DIR / "pulse_nee_traces.csv", index=False)
    (OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved pulse_events.csv, unconfirmed_rain_events.csv, pulse_nee_traces.csv, "
          f"run_metadata.json to {OUTPUT_DIR}")

    if SAVE_OVERVIEW_PLOT:
        save_overview_plot(df, deficit, daily_et, pulses_df, OUTPUT_DIR / "overview_plot.png")
        print(f"Saved overview_plot.png to {OUTPUT_DIR}")

    if len(pulses_df):
        save_pulse_nee_plot(nee_trace_df, pulses_df, OUTPUT_DIR / "pulse_nee_diagnostic.png")
        print(f"Saved pulse_nee_diagnostic.png to {OUTPUT_DIR}")

    # --- per-source pulse_events_PET_method_<source>.csv (not the canonical
    # pulse_events_PET_method.csv - both sources are written side by side so
    # they can be compared before either is promoted to canonical) ---
    pet_table = build_daily_pet_method_table(df, daily_et, pulses_df)
    pet_table.to_csv(PET_METHOD_CSV, index=False)
    print(f"Saved {PET_METHOD_CSV} ({int(pet_table['is_pulse_PET_method'].sum())}/{len(pet_table)} "
          f"days flagged as pulse days, from {len(pulses_df)} confirmed pulses).")


if __name__ == "__main__":
    main()
