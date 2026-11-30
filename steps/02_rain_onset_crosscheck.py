# ================================================================
# KAPITI - RAIN PULSE DETECTION MODEL (Python port)
#
# Python translation of Rain_Pulse_Detection_Model.Rmd (the R
# version from the Kapiti-Reco GitHub repo). Same logic, same
# parameters, same column names - just pandas/numpy instead of
# dplyr, and matplotlib instead of plotly for the diagnostic plots.
#
# Stages (mirrors the R chunks):
#   0. Load data, force a strict 30-min calendar
#   1. Coarse wet-window detection (6-hour scale)
#   2. Refine wet periods at 30-min resolution
#   3. Onset/offset adjustment + merge close-together events
#   4. Antecedent dry period assignment
#   5. Canonical pulse ID assignment (wet + its preceding dry)
#   6. Build pulse_df, run audit checks, save rain_pulse.csv
# ================================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ================================================================
# SETTINGS
# ================================================================

# Pipeline step 2. Runs on the same FLUXNET2015/ONEFlux product and
# gauge-merge lineage as step 1 (KE-Kpt-bias-correction (1).csv, with the
# tower's own rain gauge P_RAIN_1_1_1 merged onto its timestamps from
# birch_pulse_pipeline_v2's postprocessed output) - an independent,
# precipitation-only wet/dry-window detector used to cross-check step 1's
# rain-onset timing (see step 3, 03_onset_alignment_check.py).
SCRIPT_DIR = Path(__file__).parent
import sys as _sys; _sys.path.insert(0, str(SCRIPT_DIR.resolve().parent))
from recop import paths as P  # all data/output paths (site_config.py)
import recop.config  # noqa: E402,F401  sets P.OUT_DIR for the active variant (CWD_GAP_FILL)
DATA_DIR = P.ROOT  # paths come from site_config.py via paths.py

FLUXNET_FILE = P.FLUXNET_CSV
GAUGE_SOURCE_CSV = P.GAUGE_CSV
FLUXNET_TIMESTAMP_COL = "TIMESTAMP_START"
GAUGE_COL_TIMESTAMP = "datetime"

RAIN_COL = "P_RAIN_1_1_1"

OUTPUT_DIR = P.OUT_DIR / "rain_pulse_outputs_fluxnet_gauge"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---- Minimal parameters (same as the R version - edit if needed) ----
agg_hours = 6
window_days = 0.25
precip_threshold_mm = 3
allow_one_zero_gap = True
precip_min_step_mm = 0.15
min_wet_steps = 1
min_wet_total_mm = 1.0
time_step_minutes = 30
tz_name = "Africa/Nairobi"
merge_gap_hours = 5.5


# ================================================================
# HELPER FUNCTIONS
# ================================================================

def true_runs(mask):
    """Return (start, end) inclusive index pairs for each contiguous
    run of True in a boolean array - the numpy equivalent of R's rle()."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    starts = edges[0::2]
    ends = edges[1::2] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def expand_with_zero_allow(x, start_idx, end_idx, allow_zero, zero_thresh):
    """Expand a seed [start_idx, end_idx] span backward/forward through
    rain values, allowing at most one 'zero-ish' step on each side if
    allow_zero is True. Mirrors the R helper of the same name."""
    n = len(x)

    back_idxs = []
    i = start_idx - 1
    zeros_used = 0
    while i >= 0:
        val = x[i]
        if np.isnan(val):
            break
        if val < zero_thresh:
            zeros_used += 1
            if not allow_zero or zeros_used > 1:
                break
        back_idxs.append(i)
        i -= 1
    back_idxs.reverse()

    fwd_idxs = []
    j = end_idx + 1
    zeros_used = 0
    while j < n:
        val = x[j]
        if np.isnan(val):
            break
        if val < zero_thresh:
            zeros_used += 1
            if not allow_zero or zeros_used > 1:
                break
        fwd_idxs.append(j)
        j += 1

    return back_idxs, fwd_idxs


def load_fluxnet_gauge_source():
    """Loads the standardised FLUXNET file from step 00 (FLUXNET2015/ONEFlux product)
    and merges the tower's own rain gauge (P_RAIN_1_1_1) onto its timestamps
    from birch_pulse_pipeline_v2's postprocessed output - the same merge
    precip_et_pulse_detection_fluxnet.py uses for PRECIP_SOURCE="GAUGE"."""
    if not FLUXNET_FILE.exists():
        raise SystemExit(f"ERROR: FLUXNET file not found: {FLUXNET_FILE}")
    if not GAUGE_SOURCE_CSV.exists():
        raise SystemExit(f"ERROR: gauge source file not found: {GAUGE_SOURCE_CSV}")

    df = pd.read_csv(FLUXNET_FILE, na_values=-9999)
    df["datetime"] = pd.to_datetime(
        df[FLUXNET_TIMESTAMP_COL].astype("int64").astype(str), format="%Y%m%d%H%M"
    )

    gauge = pd.read_csv(GAUGE_SOURCE_CSV, usecols=[GAUGE_COL_TIMESTAMP, RAIN_COL])
    gauge[GAUGE_COL_TIMESTAMP] = pd.to_datetime(gauge[GAUGE_COL_TIMESTAMP])
    gauge = gauge.drop_duplicates(subset=[GAUGE_COL_TIMESTAMP], keep="first").set_index(GAUGE_COL_TIMESTAMP)
    df[RAIN_COL] = gauge[RAIN_COL].reindex(df["datetime"]).to_numpy(dtype=float)

    n_missing = int(df[RAIN_COL].isna().sum())
    print(
        f"Reading: {FLUXNET_FILE.name} (FLUXNET product), precip merged from "
        f"{GAUGE_SOURCE_CSV.name} (tower gauge, {RAIN_COL}). "
        f"{n_missing}/{len(df)} steps have no gauge reading.\n"
    )
    return df


# ================================================================
# STAGE 0 - LOAD DATA & ENFORCE 30-MIN CADENCE
# ================================================================

flux_all_raw = load_fluxnet_gauge_source()

flux_all_raw["datetime"] = pd.to_datetime(flux_all_raw["datetime"], errors="coerce")

n_bad_dt = flux_all_raw["datetime"].isna().sum()
if n_bad_dt > 0:
    print(f"Stage 0: Dropping {n_bad_dt} row(s) with unreadable datetime.")

df0 = flux_all_raw.dropna(subset=["datetime"]).copy()
df0["datetime"] = df0["datetime"].dt.tz_localize(tz_name)
df0[RAIN_COL] = pd.to_numeric(df0[RAIN_COL], errors="coerce")

neg_n = (df0[RAIN_COL] < 0).sum()
if neg_n > 0:
    print(f"Stage 0: Found {neg_n} negative {RAIN_COL} values; leaving as-is.")

dup_n = df0.duplicated(subset="datetime").sum()
if dup_n > 0:
    df0 = df0.drop_duplicates(subset="datetime", keep="first")
    print(f"Stage 0: Collapsed {dup_n} duplicate timestamp row(s).")

# Build the strict 30-min calendar and left-join the real data onto it
dt_min, dt_max = df0["datetime"].min(), df0["datetime"].max()
full_index = pd.DataFrame({
    "datetime": pd.date_range(dt_min, dt_max, freq=f"{time_step_minutes}min")
})

flux_df = full_index.merge(df0, on="datetime", how="left").sort_values("datetime")
flux_df = flux_df.reset_index(drop=True)

# Empty columns required by later stages
flux_df["WET_WINDOW_ID"] = pd.array([pd.NA] * len(flux_df), dtype="Int64")
flux_df["WET_ID"] = pd.array([pd.NA] * len(flux_df), dtype="Int64")
flux_df["PULSE_DRY_ID"] = pd.array([pd.NA] * len(flux_df), dtype="Int64")
flux_df["PULSE_SEQUENCE_ID"] = pd.array([pd.NA] * len(flux_df), dtype="Int64")

for col in ["PULSE_WET_ONSET", "PULSE_WET_OFFSET", "PULSE_DRY_ONSET", "PULSE_DRY_OFFSET"]:
    flux_df[col] = pd.NaT
    flux_df[col] = flux_df[col].dt.tz_localize(tz_name)

flux_df["PULSE_IS_WET_WINDOW"] = False
flux_df["PULSE_IS_WET"] = False
flux_df["PULSE_IS_WET_OFFSET_STEP"] = False
flux_df["PULSE_IS_DRY"] = False

if "BIOMET_DOWNTIME_FLAG" not in flux_df.columns:
    flux_df["BIOMET_DOWNTIME_FLAG"] = 0
flux_df["BIOMET_DOWNTIME_FLAG"] = flux_df["BIOMET_DOWNTIME_FLAG"].fillna(0).astype(int)

step_mins = flux_df["datetime"].diff().dt.total_seconds().dropna() / 60
modal_step = step_mins.mode().iloc[0] if len(step_mins) else np.nan
if len(flux_df) > 1 and not np.isclose(modal_step, time_step_minutes):
    print(f"Stage 0: Modal step is {modal_step} min, not {time_step_minutes}. Proceeding anyway.")

print(
    f"Stage 0 complete: {flux_df['datetime'].min()} to {flux_df['datetime'].max()}, "
    f"{len(flux_df):,} rows @{time_step_minutes}-min cadence.\n"
)


# ================================================================
# STAGE 1 - COARSE WET-WINDOW DETECTION (6-HOUR SCALE)
# ================================================================

assert {"datetime", RAIN_COL}.issubset(flux_df.columns)

# Aggregate precipitation into 6-hour bins (naive floor is safe here -
# Africa/Nairobi has a fixed UTC+3 offset with no daylight saving)
flux_df["AGG_TIME"] = flux_df["datetime"].dt.tz_localize(None).dt.floor(f"{agg_hours}h")
flux_df["AGG_PRECIP_6H"] = flux_df.groupby("AGG_TIME")[RAIN_COL].transform(
    lambda s: s.sum(skipna=True)
)

coarse_sum_threshold_mm = precip_threshold_mm
step_thresh_mm = precip_min_step_mm

# Rolling trigger metric over the aggregated (6-hourly) series
roll_width = max(1, round(window_days * (24 / agg_hours)))

agg_keys = (
    flux_df[["AGG_TIME", "AGG_PRECIP_6H"]]
    .drop_duplicates()
    .sort_values("AGG_TIME")
    .reset_index(drop=True)
)
agg_keys["ROLLING_SUM_PRECIP_6H"] = (
    agg_keys["AGG_PRECIP_6H"].rolling(window=roll_width, min_periods=roll_width).sum()
)

flux_df = flux_df.merge(
    agg_keys[["AGG_TIME", "ROLLING_SUM_PRECIP_6H"]], on="AGG_TIME", how="left"
)

flux_df["FLAG_SUM"] = flux_df["ROLLING_SUM_PRECIP_6H"].notna() & (
    flux_df["ROLLING_SUM_PRECIP_6H"] >= coarse_sum_threshold_mm
)
flux_df["STEP_SPIKE"] = flux_df[RAIN_COL] >= step_thresh_mm
flux_df["PULSE_IS_WET_WINDOW"] = flux_df["FLAG_SUM"] | flux_df["STEP_SPIKE"]

sum_only = (flux_df["FLAG_SUM"] & ~flux_df["STEP_SPIKE"]).sum()
step_only = (flux_df["STEP_SPIKE"] & ~flux_df["FLAG_SUM"]).sum()
both = (flux_df["FLAG_SUM"] & flux_df["STEP_SPIKE"]).sum()
print(f"Detector breakdown: sum-only={sum_only}, step-only={step_only}, both={both}")

# Group contiguous flagged steps into WET_WINDOW_ID (time-gap aware)
wet_idx = np.flatnonzero(flux_df["PULSE_IS_WET_WINDOW"].to_numpy())
wet_window_id = np.full(len(flux_df), np.nan)
dt_arr = flux_df["datetime"].to_numpy()

if len(wet_idx) > 0:
    current_id = 1
    wet_window_id[wet_idx[0]] = current_id
    for k in range(1, len(wet_idx)):
        gap_h = (dt_arr[wet_idx[k]] - dt_arr[wet_idx[k - 1]]) / np.timedelta64(1, "h")
        if gap_h > agg_hours:
            current_id += 1
        wet_window_id[wet_idx[k]] = current_id

flux_df["WET_WINDOW_ID"] = pd.array(wet_window_id, dtype="Int64")

# Drop trivial windows (too short or too little rain)
if min_wet_steps > 0 or min_wet_total_mm > 0:
    win_summary = (
        flux_df[flux_df["WET_WINDOW_ID"].notna() & flux_df["PULSE_IS_WET_WINDOW"]]
        .groupby("WET_WINDOW_ID")
        .agg(n_flag_steps=(RAIN_COL, "size"), sum_precip_mm=(RAIN_COL, lambda s: s.sum(skipna=True)))
        .reset_index()
    )
    to_drop = win_summary.loc[
        (win_summary["n_flag_steps"] < min_wet_steps)
        | (win_summary["sum_precip_mm"] < min_wet_total_mm),
        "WET_WINDOW_ID",
    ]
    if len(to_drop) > 0:
        drop_mask = flux_df["WET_WINDOW_ID"].isin(to_drop)
        flux_df.loc[drop_mask, "PULSE_IS_WET_WINDOW"] = False
        flux_df.loc[drop_mask, "WET_WINDOW_ID"] = pd.NA
        print(f"Stage 1: Dropped {len(to_drop)} trivial wet window(s).")

n_windows = flux_df["WET_WINDOW_ID"].dropna().nunique()
print(f"Stage 1 complete: identified {n_windows} wet window(s) at coarse scale.\n")

# Diagnostic plot - coarse wet windows shaded
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(flux_df["datetime"], flux_df[RAIN_COL], linewidth=0.4, color="steelblue")
win_bounds = (
    flux_df[flux_df["WET_WINDOW_ID"].notna() & flux_df["PULSE_IS_WET_WINDOW"]]
    .groupby("WET_WINDOW_ID")["datetime"]
    .agg(["min", "max"])
)
for _, row in win_bounds.iterrows():
    ax.axvspan(row["min"], row["max"], color="tab:blue", alpha=0.15)
ax.set_title("Precipitation with coarse wet windows shaded")
ax.set_xlabel("Datetime")
ax.set_ylabel(f"{RAIN_COL} (mm / 30 min)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "coarse_wet_windows.png", dpi=150)
plt.close(fig)


# ================================================================
# STAGE 2 - REFINE WET PERIODS AT 30-MIN RESOLUTION
# ================================================================

assert {"datetime", RAIN_COL, "WET_WINDOW_ID"}.issubset(flux_df.columns)

flux_df["WET_ID"] = pd.array([pd.NA] * len(flux_df), dtype="Int64")

roll_steps = max(1, round(window_days * (24 / agg_hours)))
new_id = 0

rain_arr = flux_df[RAIN_COL].to_numpy(dtype=float)
wet_window_arr = flux_df["WET_WINDOW_ID"].to_numpy()
wet_id_arr = np.full(len(flux_df), np.nan)


def should_merge(gap_len, gap_vals, a_n, a_sum, b_n, b_sum, min_steps, min_sum, zero_thresh):
    is_single_gap = gap_len == 1
    is_zeroish = len(gap_vals) == 1 and np.isfinite(gap_vals[0]) and gap_vals[0] <= zero_thresh
    both_tiny = (a_n < min_steps or a_sum < min_sum) and (b_n < min_steps or b_sum < min_sum)
    return is_single_gap and is_zeroish and both_tiny


window_ids = pd.unique(flux_df["WET_WINDOW_ID"].dropna())
for wid in window_ids:
    idxs = np.flatnonzero(wet_window_arr == wid)
    if len(idxs) == 0:
        continue

    sub_rain = rain_arr[idxs]

    roll_series = pd.Series(sub_rain).rolling(window=roll_steps, min_periods=roll_steps).mean()
    roll_vals = roll_series.to_numpy()

    is_wet_local = np.nan_to_num(roll_vals, nan=-np.inf) >= precip_threshold_mm

    runs = true_runs(is_wet_local)
    if not runs:
        continue

    intervals = []
    for start, end in runs:
        n_steps = end - start + 1
        sum_mm = np.nansum(sub_rain[start:end + 1])
        intervals.append({"start": start, "end": end, "n_steps": n_steps, "sum_mm": sum_mm})

    # Merge adjacent tiny sub-events separated by a single (near-)zero step
    k = 0
    while k < len(intervals) - 1:
        a, b = intervals[k], intervals[k + 1]
        gap_start, gap_end = a["end"] + 1, b["start"] - 1
        gap_len = max(0, gap_end - gap_start + 1)
        gap_vals = sub_rain[gap_start:gap_end + 1] if gap_len > 0 else np.array([])

        if should_merge(
            gap_len, gap_vals, a["n_steps"], a["sum_mm"], b["n_steps"], b["sum_mm"],
            min_wet_steps, min_wet_total_mm, precip_min_step_mm
        ):
            a["end"] = b["end"]
            a["n_steps"] = a["end"] - a["start"] + 1
            a["sum_mm"] = np.nansum(sub_rain[a["start"]:a["end"] + 1])
            del intervals[k + 1]
            continue  # re-check this merged interval against its new neighbour
        k += 1

    # Discard tiny sub-events
    intervals = [
        iv for iv in intervals
        if not (iv["n_steps"] < min_wet_steps or iv["sum_mm"] < min_wet_total_mm)
    ]

    for iv in intervals:
        new_id += 1
        wet_id_arr[idxs[iv["start"]:iv["end"] + 1]] = new_id

flux_df["WET_ID"] = pd.array(wet_id_arr, dtype="Int64")

n_wets = flux_df["WET_ID"].dropna().nunique()
print(f"Stage 2 complete: created {n_wets} refined wet sub-event(s) within coarse windows.\n")


# ================================================================
# STAGE 3 - ONSET/OFFSET ADJUSTMENT AT 30-MIN RESOLUTION
# ================================================================

assert {"datetime", RAIN_COL, "WET_ID"}.issubset(flux_df.columns)

flux_df["PULSE_IS_WET"] = False
flux_df["PULSE_IS_WET_OFFSET_STEP"] = False
flux_df["PULSE_WET_ONSET"] = pd.NaT
flux_df["PULSE_WET_OFFSET"] = pd.NaT
flux_df["PULSE_WET_ONSET"] = flux_df["PULSE_WET_ONSET"].dt.tz_localize(tz_name)
flux_df["PULSE_WET_OFFSET"] = flux_df["PULSE_WET_OFFSET"].dt.tz_localize(tz_name)

rain_arr = flux_df[RAIN_COL].to_numpy(dtype=float)
dt_arr = flux_df["datetime"].to_numpy()
wet_id_arr = flux_df["WET_ID"].to_numpy()

wet_ids = pd.unique(flux_df["WET_ID"].dropna())

bounds = []
for wid in wet_ids:
    idxs = np.flatnonzero(wet_id_arr == wid)
    seed_start, seed_end = idxs.min(), idxs.max()

    back_idxs, fwd_idxs = expand_with_zero_allow(
        rain_arr, seed_start, seed_end, allow_one_zero_gap, precip_min_step_mm
    )
    cand = np.array(back_idxs + list(range(seed_start, seed_end + 1)) + fwd_idxs)

    keep = cand[rain_arr[cand] >= precip_min_step_mm]
    if len(keep) == 0:
        continue

    onset_idx, offset_idx = int(keep.min()), int(keep.max())
    bounds.append({
        "WET_ID": wid,
        "onset_idx": onset_idx,
        "offset_idx": offset_idx,
        "TOTAL_MM": float(np.nansum(rain_arr[onset_idx:offset_idx + 1])),
    })

bounds_df = pd.DataFrame(bounds).sort_values("onset_idx").reset_index(drop=True)

# Merge events whose gap is <= merge_gap_hours (this also absorbs any
# true overlaps, since an overlap gives a negative gap <= merge_gap_hours)
merged_rows = []
i = 0
records = bounds_df.to_dict("records")
while i < len(records):
    cur = records[i]
    j = i + 1
    while j < len(records):
        nxt = records[j]
        gap_hours = (dt_arr[nxt["onset_idx"]] - dt_arr[cur["offset_idx"]]) / np.timedelta64(1, "h")
        if gap_hours <= merge_gap_hours:
            cur["offset_idx"] = max(cur["offset_idx"], nxt["offset_idx"])
            cur["onset_idx"] = min(cur["onset_idx"], nxt["onset_idx"])
            cur["TOTAL_MM"] = float(np.nansum(rain_arr[cur["onset_idx"]:cur["offset_idx"] + 1]))
            j += 1
        else:
            break
    merged_rows.append(cur)
    i = j

bounds_df = pd.DataFrame(merged_rows).sort_values("onset_idx").reset_index(drop=True)
bounds_df["PULSE_WET_ONSET"] = flux_df["datetime"].to_numpy()[bounds_df["onset_idx"]]
bounds_df["PULSE_WET_OFFSET"] = flux_df["datetime"].to_numpy()[bounds_df["offset_idx"]]
bounds_df["PULSE_WET_ID"] = np.arange(1, len(bounds_df) + 1)

# Write results back to flux_df
is_wet = flux_df["PULSE_IS_WET"].to_numpy().copy()
is_offset_step = flux_df["PULSE_IS_WET_OFFSET_STEP"].to_numpy().copy()
onset_col = flux_df["PULSE_WET_ONSET"].to_numpy(copy=True)
offset_col = flux_df["PULSE_WET_OFFSET"].to_numpy(copy=True)
pulse_wet_id_arr = np.full(len(flux_df), np.nan)

for row in bounds_df.itertuples():
    i0, i1 = row.onset_idx, row.offset_idx
    is_wet[i0:i1 + 1] = True
    onset_col[i0:i1 + 1] = row.PULSE_WET_ONSET
    offset_col[i0:i1 + 1] = row.PULSE_WET_OFFSET
    is_offset_step[i1] = True
    pulse_wet_id_arr[i0:i1 + 1] = row.PULSE_WET_ID

flux_df["PULSE_IS_WET"] = is_wet
flux_df["PULSE_IS_WET_OFFSET_STEP"] = is_offset_step
flux_df["PULSE_WET_ONSET"] = onset_col
flux_df["PULSE_WET_OFFSET"] = offset_col
flux_df["PULSE_WET_ID"] = pd.array(pulse_wet_id_arr, dtype="Int64")

bad_bounds = (bounds_df["PULSE_WET_ONSET"] >= bounds_df["PULSE_WET_OFFSET"]).sum()
if bad_bounds > 0:
    print(f"Stage 3: WARNING - {bad_bounds} wet interval(s) with non-increasing bounds.")

overlaps = (bounds_df["PULSE_WET_OFFSET"].iloc[:-1].to_numpy()
            >= bounds_df["PULSE_WET_ONSET"].iloc[1:].to_numpy()).sum()
if overlaps > 0:
    print(f"Stage 3: WARNING - {overlaps} overlap(s) remain between adjusted wet intervals.")

print(f"Stage 3 complete: adjusted {len(bounds_df)} wet interval(s); flags set in flux_df.\n")


# ================================================================
# STAGE 4 - ANTECEDENT DRY ASSIGNMENT (STRICTLY BACKWARD)
#           + downtime-aware truncation of dry start
# ================================================================

flux_df["PULSE_IS_DRY"] = False
flux_df["PULSE_DRY_ONSET"] = pd.NaT
flux_df["PULSE_DRY_OFFSET"] = pd.NaT
flux_df["PULSE_DRY_ONSET"] = flux_df["PULSE_DRY_ONSET"].dt.tz_localize(tz_name)
flux_df["PULSE_DRY_OFFSET"] = flux_df["PULSE_DRY_OFFSET"].dt.tz_localize(tz_name)
flux_df["PULSE_DRY_ID"] = pd.array([pd.NA] * len(flux_df), dtype="Int64")

downtime_arr = flux_df["BIOMET_DOWNTIME_FLAG"].to_numpy()
is_wet_arr = flux_df["PULSE_IS_WET"].to_numpy()
dt_arr = flux_df["datetime"].to_numpy()

is_dry = np.zeros(len(flux_df), dtype=bool)
dry_onset_col = np.full(len(flux_df), np.datetime64("NaT"), dtype="datetime64[ns]")
dry_offset_col = np.full(len(flux_df), np.datetime64("NaT"), dtype="datetime64[ns]")
dry_id_arr = np.full(len(flux_df), np.nan)

bd = bounds_df.sort_values("onset_idx").reset_index(drop=True)
dry_id_counter = 0

for r in range(len(bd)):
    wet_on_idx = bd.loc[r, "onset_idx"]
    dry_end_idx = wet_on_idx - 1
    if dry_end_idx < 0:
        continue

    dry_start_idx = 0 if r == 0 else bd.loc[r - 1, "offset_idx"] + 1

    if dry_start_idx <= dry_end_idx:
        span = downtime_arr[dry_start_idx:dry_end_idx + 1]
        dt_positions = np.flatnonzero(span == 1)
        if len(dt_positions) > 0:
            last_dt_idx = dry_start_idx + dt_positions.max()
            dry_start_idx = last_dt_idx + 1

    if dry_start_idx <= dry_end_idx:
        dry_id_counter += 1
        idxs = np.arange(dry_start_idx, dry_end_idx + 1)
        idxs = idxs[~is_wet_arr[idxs]]  # exclusivity guard
        if len(idxs) > 0:
            is_dry[idxs] = True
            dry_onset_col[idxs] = dt_arr[dry_start_idx]
            dry_offset_col[idxs] = dt_arr[dry_end_idx]
            dry_id_arr[idxs] = dry_id_counter
        else:
            dry_id_counter -= 1

flux_df["PULSE_IS_DRY"] = is_dry
flux_df["PULSE_DRY_ONSET"] = pd.Series(dry_onset_col).dt.tz_localize("UTC").dt.tz_convert(tz_name).to_numpy()
flux_df["PULSE_DRY_OFFSET"] = pd.Series(dry_offset_col).dt.tz_localize("UTC").dt.tz_convert(tz_name).to_numpy()
flux_df["PULSE_DRY_ID"] = pd.array(dry_id_arr, dtype="Int64")

overlap_n = (flux_df["PULSE_IS_WET"] & flux_df["PULSE_IS_DRY"]).sum()
excl_ok = overlap_n == 0

print("Stage 4 complete.")
print(f"Dry blocks assigned: {int(np.nanmax(dry_id_arr)) if dry_id_counter > 0 else 0}")
print(f"Exclusivity (wet vs dry): {'OK' if excl_ok else 'FAIL'}\n")


# ================================================================
# STAGE 5 - CANONICAL PULSE ID ASSIGNMENT
# ================================================================

seq_id_arr = np.full(len(flux_df), np.nan)
dry_id_arr = flux_df["PULSE_DRY_ID"].to_numpy(dtype="float")

bd = bounds_df.sort_values("onset_idx").reset_index(drop=True)

for r in range(len(bd)):
    i0, i1 = bd.loc[r, "onset_idx"], bd.loc[r, "offset_idx"]
    seq_id_arr[i0:i1 + 1] = bd.loc[r, "PULSE_WET_ID"]

for r in range(len(bd)):
    on_idx = bd.loc[r, "onset_idx"]
    de = on_idx - 1
    if de >= 0 and is_dry[de]:
        pdid = dry_id_arr[de]
        dry_rows = np.flatnonzero(dry_id_arr == pdid)
        to_write = dry_rows[np.isnan(seq_id_arr[dry_rows])]
        seq_id_arr[to_write] = bd.loc[r, "PULSE_WET_ID"]

flux_df["PULSE_SEQUENCE_ID"] = pd.array(seq_id_arr, dtype="Int64")

wet_ok = flux_df.loc[flux_df["PULSE_IS_WET"], "PULSE_SEQUENCE_ID"].notna().all()
print("Stage 5 complete.")
print(f"All wet rows have a PULSE_SEQUENCE_ID: {'OK' if wet_ok else 'FAIL'}\n")


# ================================================================
# STAGE 6 - PULSE SUMMARY TABLE (pulse_df)
# ================================================================

pulse_df = bd.copy()
pulse_df = pulse_df.rename(columns={"PULSE_WET_ID": "PULSE_SEQUENCE_ID"})
pulse_df["WET_ONSET"] = pulse_df["PULSE_WET_ONSET"]
pulse_df["WET_OFFSET"] = pulse_df["PULSE_WET_OFFSET"]
pulse_df["WET_DURATION_H"] = (
    (pulse_df["WET_OFFSET"] - pulse_df["WET_ONSET"]).dt.total_seconds() / 3600
)

min_dt = flux_df["datetime"].min()
dry_id_col = flux_df["PULSE_DRY_ID"]
dry_onset_series = flux_df["PULSE_DRY_ONSET"]
datetime_series = flux_df["datetime"]

dry_onsets, dry_offsets, dry_durations = [], [], []
for _, row in pulse_df.iterrows():
    wet_onset = row["WET_ONSET"]
    if wet_onset > min_dt:
        dry_offset = wet_onset - pd.Timedelta(minutes=30)
    else:
        dry_offset = pd.NaT

    dry_onset = pd.NaT
    if pd.notna(dry_offset):
        match = flux_df.index[datetime_series == dry_offset]
        if len(match) == 1 and flux_df.loc[match[0], "PULSE_IS_DRY"]:
            did = dry_id_col.loc[match[0]]
            dry_onset = dry_onset_series[dry_id_col == did].min()

    dry_duration = (
        (dry_offset - dry_onset).total_seconds() / 3600
        if pd.notna(dry_onset) and pd.notna(dry_offset)
        else np.nan
    )

    dry_onsets.append(dry_onset)
    dry_offsets.append(dry_offset)
    dry_durations.append(dry_duration)

pulse_df["DRY_ONSET"] = dry_onsets
pulse_df["DRY_OFFSET"] = dry_offsets
pulse_df["DRY_DURATION_H"] = dry_durations

pulse_df = pulse_df[[
    "PULSE_SEQUENCE_ID", "WET_ONSET", "WET_OFFSET", "WET_DURATION_H", "TOTAL_MM",
    "DRY_ONSET", "DRY_OFFSET", "DRY_DURATION_H",
]]

print(f"Pulse summary table built: {len(pulse_df)} pulse(s).\n")

# Diagnostic plot - final wet (blue) / dry (orange) periods
fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(flux_df["datetime"], flux_df[RAIN_COL], width=0.02, color="steelblue")
for _, row in bounds_df.iterrows():
    ax.axvspan(row["PULSE_WET_ONSET"], row["PULSE_WET_OFFSET"], color="tab:blue", alpha=0.20)
dry_bounds = (
    flux_df[flux_df["PULSE_IS_DRY"]]
    .groupby("PULSE_DRY_ID")
    .agg(x0=("PULSE_DRY_ONSET", "min"), x1=("PULSE_DRY_OFFSET", "max"))
)
for _, row in dry_bounds.iterrows():
    ax.axvspan(row["x0"], row["x1"], color="tab:orange", alpha=0.22)
ax.set_title("Precipitation with wet (blue) and dry (orange) periods")
ax.set_xlabel("Datetime")
ax.set_ylabel(f"{RAIN_COL} (mm / 30 min)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "wet_dry_periods.png", dpi=150)
plt.close(fig)


# ================================================================
# AUDIT
# ================================================================

step_minutes_actual = flux_df["datetime"].diff().dt.total_seconds().median() / 60

wet_mask_from_pulses = np.zeros(len(flux_df), dtype=bool)
for _, row in pulse_df.iterrows():
    oi = flux_df.index[flux_df["datetime"] == row["WET_ONSET"]]
    fi = flux_df.index[flux_df["datetime"] == row["WET_OFFSET"]]
    if len(oi) and len(fi):
        wet_mask_from_pulses[oi[0]:fi[0] + 1] = True

uncovered = (rain_arr >= precip_min_step_mm) & ~wet_mask_from_pulses
n_uncovered = int(np.nansum(uncovered))
mm_uncovered = float(np.nansum(rain_arr[uncovered]))
mm_total = float(np.nansum(rain_arr))
frac_uncovered = (mm_uncovered / mm_total * 100) if mm_total > 0 else np.nan

dry_rule_viol = (pulse_df["DRY_DURATION_H"] <= merge_gap_hours).sum()
n_mm_mismatch = 0  # TOTAL_MM is recalculated in-place in this port, so always consistent

print("=== Audit ===")
print(f"Pulses (n): {len(pulse_df)}")
print(
    "Wet duration (h): "
    f"min={pulse_df['WET_DURATION_H'].min():.2f} "
    f"median={pulse_df['WET_DURATION_H'].median():.2f} "
    f"max={pulse_df['WET_DURATION_H'].max():.2f}"
)
print(
    "Wet total (mm):   "
    f"min={pulse_df['TOTAL_MM'].min():.2f} "
    f"median={pulse_df['TOTAL_MM'].median():.2f} "
    f"max={pulse_df['TOTAL_MM'].max():.2f}"
)
print(f"\nCoverage (rain >= {precip_min_step_mm} mm inside wet intervals):")
print(f"  Uncovered rainy steps: {n_uncovered}")
print(f"  Uncovered rain (mm):   {mm_uncovered:.2f}")
print(f"  Share of all rain:     {frac_uncovered:.2f}%")
print(f"\nRule checks:")
print(f"  Dry gaps <= {merge_gap_hours} h: {dry_rule_viol}")
print("=== End Audit ===\n")


# ================================================================
# FINAL - MERGE PULSE COLUMNS BACK INTO flux_all AND SAVE
# ================================================================

final_pulse_cols = [
    "PULSE_WET_ID", "PULSE_DRY_ID", "PULSE_SEQUENCE_ID",
    "PULSE_IS_WET", "PULSE_IS_WET_OFFSET_STEP", "PULSE_IS_DRY",
    "PULSE_WET_ONSET", "PULSE_WET_OFFSET", "PULSE_DRY_ONSET", "PULSE_DRY_OFFSET",
]

pulse_export = flux_df[["datetime"] + final_pulse_cols]

rain_pulse = flux_all_raw.dropna(subset=["datetime"]).copy()
rain_pulse["datetime"] = rain_pulse["datetime"].dt.tz_localize(tz_name)
rain_pulse = rain_pulse.merge(pulse_export, on="datetime", how="left")

print(
    "wet_rows =", int(rain_pulse["PULSE_IS_WET"].fillna(False).sum()),
    " dry_rows =", int(rain_pulse["PULSE_IS_DRY"].fillna(False).sum()),
    " rows_with_sequence_id =", int(rain_pulse["PULSE_SEQUENCE_ID"].notna().sum()),
)

out_file = OUTPUT_DIR.parent / "rain_pulse_fluxnet_gauge.csv"
rain_pulse.to_csv(out_file, index=False)

pulse_df.to_csv(OUTPUT_DIR / "pulse_summary.csv", index=False)

print(f"\nSaved: {out_file}")
print(f"Saved: {OUTPUT_DIR / 'pulse_summary.csv'}")
print(f"Saved plots to: {OUTPUT_DIR}")
print(f"\nFinal columns: {list(rain_pulse.columns)}")
