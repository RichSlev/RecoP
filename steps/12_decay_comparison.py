"""
12_decay_comparison.py - Nguyen et al.'s decay comparison, tweaked one step at a time.

Keeps the structure of the original Fig. 3 method (Nguyen et al., 2025; _poster_diagram_decay_curve_comparison.py):
  per pulse, one value per calendar day since the start of the pulse  ->  combine across pulses per day
  ->  fit a*exp(-b*day). The same procedure is applied to this study's pulses and to FluxPulse's windows.

The tweaks, each fixing one flaw of the original:
  1  CAP       fit only the days on which >= CAP_MIN_FRACTION of each method's pulses still contribute
               (the original fitted to day 10, where 1 of 14 of our pulses is left)
  2  24H DAYS  count days as 24-h periods from the pulse start, not calendar dates (with calendar dates, day 1 of
               a pulse starting at 7 pm includes that morning's pre-rain hours, so day 1 reads low)
  3  NIGHT     nighttime NEE only (the original averaged day + night, so photosynthesis leaks in)
  4  BASELINE  subtract each pulse's pre-event baseline (mean measured nighttime NEE in the 72 h before the
               rain), so the curve decays towards 0 = back to baseline (the original forced it to 0 NEE)
  5  MEDIAN    median across pulses instead of the maximum (the maximum is set by one large event and drops
               as pulses run out)
Uncertainty: 95% bootstrap intervals (resampling pulses with replacement) for b and the difference in b.

Outputs (<ROOT>/outputs/decay_tweaks/):
  decay_tweak_ladder.csv        tweaks added cumulatively (stage 0 = exact original ... stage 5 = all tweaks)
  decay_tweak_single.csv        each tweak applied on its own to the original (point estimates)
  decay_tweaked_points.csv      the final (all tweaks) composite, per day and method
  decay_onset_excess_matched.csv  the same, paired on events both methods found (needs step 11)
  decay_onset_excess.csv        size of the response at onset: per-pulse excess in the first 24 h / 48 h,
                                median per method, bootstrap 95% CI of the difference, Mann-Whitney p
  Figure_S_decay_comparison.png/.pdf  final (all tweaks) composite, this study vs FluxPulse, + caption .txt
  Table_S_decay_tweaks.csv      b with 95% CI at every stage (for the supplement / response letter), + caption .txt
  decay_onset_per_window.csv    first-24-h response of every window vs a background (null) 95th percentile
  decay_onset_clear_response.csv, decay_onset_group_tests.csv, decay_fit_by_group.csv, decay_tweaks_report.txt

Reads only: the FLUXNET file, step 01's pulse_events.csv, the FluxPulse windows. Changes nothing else.
FluxPulse windows follow FluxPulse's own day rule (sunrise to sunrise; recop.fluxpulse): a window starts at its first
half-hour, not at midnight of its SOP date. Run after step 11 (run_all.py runs it).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
from recop import paths as P  # noqa: E402
P.require_fluxpulse("step 12")   # stops cleanly when site_config.FLUXPULSE is None
import recop.config  # noqa: E402,F401  sets P.OUT_DIR for the active variant (CWD_GAP_FILL)
from recop import fluxpulse as FP  # noqa: E402

# =============================================================================
# SETTINGS
# =============================================================================
ORIGINAL_CAP_DAY = 10        # the original Fig. 3 fit
CAP_MIN_FRACTION = 0.60      # tweak 1: last day on which >= 60% of each method's pulses contribute
PRE_EVENT_HOURS = 72         # tweak 3: baseline window before rain onset (FluxPulse: before its SOP)
MIN_BASELINE_OBS = 12        # minimum measured night half-hours for a baseline
NEE_ABS_MAX = 30             # outlier guard, as in Nguyen et al.'s script
N_BOOT = 2000
SEED = 42
DISPLAY_MIN_PULSES = 3       # figure: show composite points only for days with >= 3 pulses
ONSET_DAYS = (1, 2)          # onset test: excess in the first 24 h, and mean of the first 48 h
FIG_WIDTH_CM = 17.0

OUT = P.OUT_DIR / "decay_tweaks"
OUT.mkdir(parents=True, exist_ok=True)
C = {"slevin": "#eb6834", "fluxpulse": "#2a78d6"}     # same colours as step 11 (colour-blind safe pair)
SHORT = {"slevin": "This study", "fluxpulse": "FluxPulse"}
KEYS = ("slevin", "fluxpulse")
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 220, "display.max_columns", 30)

LOG: list[str] = []
def log(s=""):
    print(s, flush=True)
    LOG.append(str(s))

def model(x, a, b):
    return a * np.exp(-b * x)

# =============================================================================
# DATA
# =============================================================================
log(f"STEP 12 - decay comparison, tweaked step by step   ROOT = {P.ROOT}\noutputs -> {OUT}\n")
flux = pd.read_csv(P.FLUXNET_CSV, usecols=["TIMESTAMP_START", "NEE_VUT_REF", "NEE_VUT_REF_QC", "NIGHT"], na_values=-9999)
flux["ts"] = pd.to_datetime(flux["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")
flux = flux.drop_duplicates("ts").set_index("ts").sort_index()
measured = (flux["NEE_VUT_REF_QC"] == 0) & (flux["NEE_VUT_REF"].abs() < NEE_ABS_MAX)
nee_all = flux["NEE_VUT_REF"].where(measured)
nee_night = flux["NEE_VUT_REF"].where(measured & (flux["NIGHT"] == 1))
daily_all = nee_all.groupby(nee_all.index.date).mean()
daily_night = nee_night.groupby(nee_night.index.date).mean()

pulses_csv = next(iter(sorted(P.OUT_DIR.rglob("precip_et_pulse_outputs_fluxnet_gauge/pulse_events.csv"))), None)
if pulses_csv is None:
    raise SystemExit("pulse_events.csv not found - run step 01 first.")
slv = pd.read_csv(pulses_csv)
for c in ["onset", "pulse_active_start", "pulse_active_end"]:
    slv[c] = pd.to_datetime(slv[c])
fp = FP.window_table(flux.index, flux["NIGHT"])     # fp_id, SOP, EOP (dates), start, end (half-hours)

# cal_start / cal_days: the calendar days of the original composite (Nguyen et al.'s script); unchanged for this study
WINDOWS = {
    "slevin": pd.DataFrame({"sop": slv["pulse_active_start"], "eop": slv["pulse_active_end"], "onset": slv["onset"],
                            "end": slv["pulse_active_end"] + pd.Timedelta(minutes=30),
                            "cal_start": slv["pulse_active_start"],
                            "cal_days": (slv["pulse_active_end"] - slv["pulse_active_start"]).dt.days + 1}),
    "fluxpulse": pd.DataFrame({"sop": fp["start"], "eop": fp["end"] - pd.Timedelta(minutes=30), "onset": fp["start"],
                               "end": fp["end"], "cal_start": fp["SOP"],
                               "cal_days": (fp["EOP"] - fp["SOP"]).dt.days + 1}),
}
log(f"this study: {len(WINDOWS['slevin'])} pulses; FluxPulse: {len(WINDOWS['fluxpulse'])} windows")


def pulse_matrix(method: str, night: bool, baseline: bool, periods24: bool = False) -> np.ndarray:
    """rows = pulses, columns = day index 1..N.
    periods24 = False: calendar days from the SOP date, as in Nguyen et al.'s script.
    periods24 = True : 24-h periods counted from the SOP itself (a final period shorter than 12 h is dropped)."""
    daily = daily_night if night else daily_all
    series = nee_night if night else nee_all
    rows = []
    for _, w in WINDOWS[method].iterrows():
        if periods24:
            n = int(np.ceil((w["end"] - w["sop"]) / pd.Timedelta(hours=24)))
            if (w["end"] - (w["sop"] + pd.Timedelta(hours=24 * (n - 1)))) < pd.Timedelta(hours=12):
                n -= 1
            seg = series.loc[w["sop"]:w["sop"] + pd.Timedelta(hours=24 * n) - pd.Timedelta(minutes=30)]
            k = ((seg.index - w["sop"]) // pd.Timedelta(hours=24)).astype(int)
            vals = seg.groupby(k).mean().reindex(range(n)).to_numpy(float)
        else:
            vals = np.array([daily.get(d, np.nan) for d in
                             pd.date_range(start=w["cal_start"], periods=int(w["cal_days"])).date], float)
        if baseline:
            pre = nee_night.loc[w["onset"] - pd.Timedelta(hours=PRE_EVENT_HOURS):w["onset"] - pd.Timedelta(minutes=30)]
            vals = vals - pre.mean() if pre.count() >= MIN_BASELINE_OBS else np.full_like(vals, np.nan)
        rows.append(vals)
    width = max(len(r) for r in rows)
    return np.array([np.concatenate([r, np.full(width - len(r), np.nan)]) for r in rows])


def combine(M: np.ndarray, how: str) -> np.ndarray:
    return np.nanmax(M, axis=0) if how == "max" else np.nanmedian(M, axis=0)


def fit_b(curve: np.ndarray, cap: int):
    d = np.arange(1, len(curve) + 1)
    ok = (d <= cap) & np.isfinite(curve)
    if ok.sum() < 3:
        return np.nan, np.nan
    y = curve[ok]
    try:
        (a, b), _ = curve_fit(model, d[ok], y, p0=[y.max() if y.max() > 0 else 1.0, 0.1], maxfev=20000)
        return float(a), float(b)
    except Exception:
        return np.nan, np.nan


def contributing(M: np.ndarray) -> np.ndarray:
    return np.sum(np.isfinite(M), axis=0)


def common_cap(mats: dict) -> int:
    caps = []
    for M in mats.values():
        frac = contributing(M) / M.shape[0]
        ok = np.where(frac >= CAP_MIN_FRACTION)[0]
        caps.append(int(ok.max() + 1) if len(ok) else 1)
    return max(3, min(caps))


def run_variant(name, use_cap, periods24, night, baseline, how, boot=True):
    mats = {m: pulse_matrix(m, night, baseline, periods24) for m in KEYS}
    cap = common_cap(mats) if use_cap else ORIGINAL_CAP_DAY
    row = {"variant": name, "cap_day": cap, "days_24h_from_start": periods24, "nighttime_only": night, "baseline_subtracted": baseline,
           "combine_across_pulses": how}
    curves, bootb = {}, {}
    rng = np.random.default_rng(SEED)
    for m in KEYS:
        M = mats[m]
        curves[m] = combine(M, how)
        a, b = fit_b(curves[m], cap)
        row[f"n_{m}"] = int(np.isfinite(M).any(axis=1).sum())
        row[f"b_{m}"] = b
        row[f"a_{m}"] = a
        if boot:
            bb = np.full(N_BOOT, np.nan)
            for i in range(N_BOOT):
                bb[i] = fit_b(combine(M[rng.integers(0, M.shape[0], M.shape[0])], how), cap)[1]
            bootb[m] = bb
            ok = bb[np.isfinite(bb)]
            row[f"b_{m}_lo"], row[f"b_{m}_hi"] = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
    row["b_difference"] = row["b_slevin"] - row["b_fluxpulse"]
    if boot:
        dd = bootb["slevin"] - bootb["fluxpulse"]
        dd = dd[np.isfinite(dd)]
        row["diff_lo"], row["diff_hi"] = np.percentile(dd, [2.5, 97.5]) if len(dd) else (np.nan, np.nan)
        row["diff_ci_includes_0"] = bool(row["diff_lo"] <= 0 <= row["diff_hi"]) if len(dd) else None
    return row, mats, curves, cap


# =============================================================================
# LADDER (cumulative) and SINGLE tweaks
# =============================================================================
#            name                                         cap    24h    night  baseline combine
LADDER = [("0  original (Nguyen et al.)",                  False, False, False, False, "max"),
          ("1  + fit only where most pulses contribute",   True,  False, False, False, "max"),
          ("2  + days counted from pulse start (24 h)",    True,  True,  False, False, "max"),
          ("3  + nighttime NEE only",                      True,  True,  True,  False, "max"),
          ("4  + minus pre-event baseline",                True,  True,  True,  True,  "max"),
          ("5  + median across pulses (all tweaks)",       True,  True,  True,  True,  "median")]
SINGLE = [("original",            False, False, False, False, "max"),
          ("cap only",            True,  False, False, False, "max"),
          ("24-h days only",      False, True,  False, False, "max"),
          ("nighttime only",      False, False, True,  False, "max"),
          ("baseline only",       False, False, False, True,  "max"),
          ("median only",         False, False, False, False, "median")]
B_PLAUSIBLE = 5.0      # |b| above this (per day) = the fit is not meaningful for that variant

log("\n=== Tweaks added one after another (95% bootstrap intervals, "
    f"{N_BOOT} resamples of pulses) ===")
ladder_rows, final = [], None
for spec in LADDER:
    row, mats, curves, cap = run_variant(*spec)
    ladder_rows.append(row)
    final = (mats, curves, cap)
ladder = pd.DataFrame(ladder_rows)
ladder.to_csv(OUT / "decay_tweak_ladder.csv", index=False)
show = ["variant", "cap_day", "b_slevin", "b_slevin_lo", "b_slevin_hi", "b_fluxpulse", "b_fluxpulse_lo", "b_fluxpulse_hi",
        "b_difference", "diff_lo", "diff_hi", "diff_ci_includes_0"]
log(ladder[show].round(3).to_string(index=False))
orig = ladder.iloc[0]
log(f"\ncheck: original variant gives b = {orig.b_slevin:.3f} / {orig.b_fluxpulse:.3f} "
    "(manuscript Fig. 3: 0.226 / 0.119)")

log("\n=== Each tweak applied on its own to the original (point estimates) ===")
single = pd.DataFrame([run_variant(*spec, boot=False)[0] for spec in SINGLE])
single["note"] = np.where((single[["b_slevin", "b_fluxpulse"]].abs() > B_PLAUSIBLE).any(axis=1),
                          "fit not meaningful (e.g. day+night mean minus a night baseline is mostly negative)", "")
single.to_csv(OUT / "decay_tweak_single.csv", index=False)
log(single[["variant", "cap_day", "b_slevin", "b_fluxpulse", "b_difference", "note"]].round(3).to_string(index=False))

mats, curves, cap = final
pts = pd.DataFrame({"day_index": np.arange(1, max(len(curves[m]) for m in KEYS) + 1)})
for m in KEYS:
    pts[f"median_excess_night_NEE_{m}"] = pd.Series(curves[m])
    pts[f"n_pulses_{m}"] = pd.Series(contributing(mats[m]))
    pts[f"pct_pulses_{m}"] = 100 * pts[f"n_pulses_{m}"] / mats[m].shape[0]
pts.to_csv(OUT / "decay_tweaked_points.csv", index=False)
log("\n=== Final (all tweaks) composite: median nighttime NEE above pre-event baseline ===")
log(pts.head(12).round(3).to_string(index=False))

# ---- size of the response at onset (first 24 h, and mean of the first 48 h), final variant
from scipy.stats import mannwhitneyu
log("\n=== Size of the response at onset: nighttime NEE above pre-event baseline (final variant) ===")
onset_rows, onset_vals = [], {}
rng_on = np.random.default_rng(SEED + 1)
for label, days in (("first 24 h", ONSET_DAYS[:1]), ("first 48 h (mean)", ONSET_DAYS)):
    vals = {m: np.nanmean(mats[m][:, [d - 1 for d in days]], axis=1) for m in KEYS}
    vals = {m: v[np.isfinite(v)] for m, v in vals.items()}
    onset_vals[label] = vals
    boot = np.array([np.median(rng_on.choice(vals["slevin"], len(vals["slevin"]))) -
                     np.median(rng_on.choice(vals["fluxpulse"], len(vals["fluxpulse"]))) for _ in range(N_BOOT)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_mw = mannwhitneyu(vals["slevin"], vals["fluxpulse"], alternative="two-sided").pvalue
    onset_rows.append({"period": label, "n_slevin": len(vals["slevin"]), "n_fluxpulse": len(vals["fluxpulse"]),
                       "median_slevin": np.median(vals["slevin"]), "median_fluxpulse": np.median(vals["fluxpulse"]),
                       "median_difference": np.median(vals["slevin"]) - np.median(vals["fluxpulse"]),
                       "diff_ci95_lo": lo, "diff_ci95_hi": hi, "mannwhitney_p": p_mw})
onset = pd.DataFrame(onset_rows)
onset.to_csv(OUT / "decay_onset_excess.csv", index=False)
log(onset.round(3).to_string(index=False))
log("(per pulse; unpaired across all windows of each method. Bootstrap = resampling pulses within each method.)")

# paired version on the events both methods detected (matching from step 11), isolating the effect of timing
pairs_csv = P.OUT_DIR / "method_comparison" / "matched_pairs.csv"
if pairs_csv.exists():
    from scipy.stats import wilcoxon
    pairs = pd.read_csv(pairs_csv)
    slv_row = {pid: i for i, pid in enumerate(slv["pulse_id"])}
    fp_row = {int(i): k for k, i in enumerate(fp["fp_id"])}       # fp_id (step 11) -> row of the FluxPulse matrix
    rows_p = []
    for label, days in (("first 24 h", ONSET_DAYS[:1]), ("first 48 h (mean)", ONSET_DAYS)):
        cols = [d - 1 for d in days]
        a_ = np.array([np.nanmean(mats["slevin"][slv_row[s], cols]) for s in pairs["slevin_id"]])
        b_ = np.array([np.nanmean(mats["fluxpulse"][fp_row[f], cols]) for f in pairs["fp_id"]])
        ok = np.isfinite(a_) & np.isfinite(b_)
        d_ = a_[ok] - b_[ok]
        rows_p.append({"period": label, "n_pairs": int(ok.sum()), "median_slevin": np.median(a_[ok]),
                       "median_fluxpulse": np.median(b_[ok]), "median_paired_difference": np.median(d_),
                       "n_slevin_higher": int((d_ > 0).sum()),
                       "wilcoxon_p": wilcoxon(a_[ok], b_[ok]).pvalue if ok.sum() >= 5 else np.nan})
    onset_paired = pd.DataFrame(rows_p)
    onset_paired.to_csv(OUT / "decay_onset_excess_matched.csv", index=False)
    log("\nSame, paired on the events detected by both methods (isolates window timing):")
    log(onset_paired.round(3).to_string(index=False))
else:
    onset_paired = None
    log("\n(matched_pairs.csv from step 11 not found - run step 11 first for the paired onset comparison)")

# =============================================================================
# FluxPulse split: windows shared with this study vs found by FluxPulse only (matching from step 11)
# =============================================================================
GROUPS = ("slevin", "fp_shared", "fp_only")
GLABEL = {"slevin": "This study", "fp_shared": "FluxPulse, shared events", "fp_only": "FluxPulse only"}
GCOL = {"slevin": "#eb6834", "fp_shared": "#2a78d6", "fp_only": "#1baf7a"}   # validated set (all pairs)
GMARK = {"slevin": "o", "fp_shared": "o", "fp_only": "s"}
aw_csv = P.OUT_DIR / "method_comparison" / "all_windows.csv"
fp_shared_mask = None
if aw_csv.exists():
    aw = pd.read_csv(aw_csv, parse_dates=["start"])
    kcol = "method_key" if "method_key" in aw else "method"
    fpw = aw[aw[kcol].astype(str).str.contains("fluxpulse|FluxPulse", regex=True)]
    shared_sops = set(fpw.loc[fpw["matched"].astype(bool), "start"])
    fp_shared_mask = WINDOWS["fluxpulse"]["sop"].isin(shared_sops).to_numpy()
    log(f"\nFluxPulse windows shared with this study: {int(fp_shared_mask.sum())}; FluxPulse only: "
        f"{int((~fp_shared_mask).sum())} (from step 11's all_windows.csv)")
else:
    log("\n(all_windows.csv from step 11 not found - FluxPulse is not split into shared / only; run step 11 first)")

GM = {"slevin": mats["slevin"]}
GWIN = {"slevin": WINDOWS["slevin"].reset_index(drop=True)}
if fp_shared_mask is not None:
    GM["fp_shared"], GM["fp_only"] = mats["fluxpulse"][fp_shared_mask], mats["fluxpulse"][~fp_shared_mask]
    GWIN["fp_shared"] = WINDOWS["fluxpulse"][fp_shared_mask].reset_index(drop=True)
    GWIN["fp_only"] = WINDOWS["fluxpulse"][~fp_shared_mask].reset_index(drop=True)
else:
    GM["fp_shared"], GWIN["fp_shared"] = mats["fluxpulse"], WINDOWS["fluxpulse"].reset_index(drop=True)
    GLABEL["fp_shared"] = "FluxPulse"
groups = [g for g in GROUPS if g in GM]


def n_windows(M):
    return int(np.isfinite(M).any(axis=1).sum())

# =============================================================================
# Does each window show a clear response? Compared with a background (null) distribution
# =============================================================================
N_NULL = 1000
EXCLUDE_DAYS = 10            # null start times are drawn >= 10 days from any window of either method


def excess_first24(start, onset):
    """mean measured nighttime NEE in the first 24 h of a window minus the mean in the 72 h before onset."""
    w1 = nee_night.loc[start:start + pd.Timedelta(hours=24) - pd.Timedelta(minutes=30)]
    b0 = nee_night.loc[onset - pd.Timedelta(hours=PRE_EVENT_HOURS):onset - pd.Timedelta(minutes=30)]
    if w1.count() < 4 or b0.count() < MIN_BASELINE_OBS:
        return np.nan
    return float(w1.mean() - b0.mean())


all_starts = pd.concat([WINDOWS[m][["sop", "end"]] for m in KEYS])
blocked = pd.Series(False, index=nee_night.index)
for s0, e0 in zip(all_starts["sop"], all_starts["end"]):
    blocked.loc[s0 - pd.Timedelta(days=EXCLUDE_DAYS):e0 + pd.Timedelta(days=EXCLUDE_DAYS)] = True
cand = nee_night.index[(~blocked.to_numpy()) & (nee_night.index.hour == 18) & (nee_night.index.minute == 0)]
rng_null = np.random.default_rng(SEED + 2)
null = np.array([excess_first24(t, t) for t in rng_null.choice(cand, size=min(N_NULL, len(cand)), replace=False)])
null = null[np.isfinite(null)]
thr = float(np.percentile(null, 95)) if len(null) else np.nan
log(f"\n=== Does each window show a clear response? ===\nbackground: {len(null)} random 18:00 starts >= "
    f"{EXCLUDE_DAYS} d from any window; 95th percentile of their first-24-h excess = {thr:.2f} µmol m⁻² s⁻¹")

per_win = []
for g in groups:
    for i, w in GWIN[g].iterrows():
        x = excess_first24(w["sop"], w["onset"])
        per_win.append({"group": GLABEL[g], "group_key": g, "start": w["sop"], "first24h_excess": x,
                        "clear_response": bool(np.isfinite(x) and x > thr) if np.isfinite(x) else None})
per_win = pd.DataFrame(per_win)
per_win.to_csv(OUT / "decay_onset_per_window.csv", index=False)
resp = (per_win.dropna(subset=["first24h_excess"]).groupby("group_key")
        .agg(n=("first24h_excess", "size"), n_clear=("clear_response", "sum"),
             median_first24h=("first24h_excess", "median")))
resp["pct_clear"] = 100 * resp["n_clear"] / resp["n"]
resp.index = resp.index.map(GLABEL)
resp.to_csv(OUT / "decay_onset_clear_response.csv")
log(resp.round(2).to_string())

group_tests = []
vals = {g: per_win.loc[(per_win.group_key == g), "first24h_excess"].dropna().to_numpy() for g in groups}
for a_, b_ in (("slevin", "fp_only"), ("fp_shared", "fp_only"), ("slevin", "fp_shared")):
    if a_ in vals and b_ in vals and len(vals[a_]) >= 3 and len(vals[b_]) >= 3:
        group_tests.append({"comparison": f"{GLABEL[a_]} vs {GLABEL[b_]}",
                            "median_a": np.median(vals[a_]), "median_b": np.median(vals[b_]),
                            "mannwhitney_p": mannwhitneyu(vals[a_], vals[b_], alternative="two-sided").pvalue})
group_tests = pd.DataFrame(group_tests)
group_tests.to_csv(OUT / "decay_onset_group_tests.csv", index=False)
log("\nFirst-24-h excess between groups (Mann-Whitney, unpaired):")
log(group_tests.round(3).to_string(index=False))

# =============================================================================
# FIGURE - single panel (this study vs FluxPulse) at print size, PNG 600 dpi + PDF
# =============================================================================
import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silence "Arial not found" where it is absent
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK, INK2, MUTED, GRID, SHADE = "#0b0b0b", "#52514e", "#8a8984", "#e6e6e3", "#f3f3f1"
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "savefig.dpi": 600, "savefig.facecolor": "white", "pdf.fonttype": 42})
CM = 1 / 2.54
FIG_W_SINGLE = 12.0          # cm

fig = plt.figure(figsize=(FIG_W_SINGLE * CM, 8.2 * CM), layout="constrained")
gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1])
ax = fig.add_subplot(gs[0])
axn = fig.add_subplot(gs[1], sharex=ax)

# final tweaked composite (this study vs FluxPulse) with bootstrap band - the design of the earlier panel (a)
rng = np.random.default_rng(SEED)
shown = {m: contributing(mats[m]) >= DISPLAY_MIN_PULSES for m in KEYS}
last_day = int(max(np.where(shown[m])[0].max() + 1 for m in KEYS))
xs = np.linspace(1, cap, 60)
for a_ in (ax, axn):
    a_.axvspan(cap + 0.5, last_day + 0.6, color=SHADE, lw=0, zorder=0)
    a_.yaxis.grid(True, color=GRID, lw=0.5)
    a_.set_axisbelow(True)
ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
ax.text(0.45, 0, "pre-event baseline", color=INK2, fontsize=6.3, va="bottom", ha="left")
fin = ladder.iloc[-1]
for m, dxo in (("slevin", -0.12), ("fluxpulse", 0.12)):
    M = mats[m]
    bc = []
    for _ in range(N_BOOT):
        a_b, b_b = fit_b(combine(M[rng.integers(0, M.shape[0], M.shape[0])], "median"), cap)
        if np.isfinite(b_b):
            bc.append(model(xs, a_b, b_b))
    if bc:
        bc = np.array(bc)
        ax.fill_between(xs, np.percentile(bc, 2.5, 0), np.percentile(bc, 97.5, 0), color=C[m], alpha=0.14, lw=0)
    ax.plot(xs, model(xs, fin[f"a_{m}"], fin[f"b_{m}"]), color=C[m], lw=1.4, solid_capstyle="round", zorder=3)
    d = np.arange(1, len(curves[m]) + 1)
    sel = shown[m]
    fitted = sel & (d <= cap)
    ax.scatter(d[fitted] + dxo, curves[m][fitted], s=16, color=C[m], edgecolor="white", linewidth=0.5, zorder=4)
    ax.scatter(d[sel & (d > cap)] + dxo, curves[m][sel & (d > cap)], s=13, facecolor="white", edgecolor=C[m],
               linewidth=0.9, zorder=4)
    pct = 100 * contributing(M) / M.shape[0]
    axn.plot(d[sel], pct[sel], color=C[m], lw=1.1, marker="o", ms=2.4, markeredgecolor="white", markeredgewidth=0.4)
ax.set_xlim(0.4, last_day + 0.6)
ylo, yhi = ax.get_ylim()
ax.text(cap + 0.7, yhi, f"not fitted (< {CAP_MIN_FRACTION:.0%} of pulses)", color=INK2, fontsize=6.3, va="top")
ax.set_ylabel("Nighttime NEE above pre-event\nbaseline, median (µmol m⁻² s⁻¹)")
ax.tick_params(labelbottom=False)
ax.legend(handles=[Line2D([], [], color=C[m], lw=1.4, marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.5,
                          label=f"{SHORT[m]} (n = {int(fin[f'n_{m}'])})") for m in KEYS],
          loc="upper right", bbox_to_anchor=(1.0, 0.9))
axn.axhline(100 * CAP_MIN_FRACTION, color=MUTED, lw=0.6)
axn.text(last_day + 0.55, 100 * CAP_MIN_FRACTION + 5, f"{CAP_MIN_FRACTION:.0%}", color=INK2, fontsize=6.3, ha="right",
         va="bottom")
axn.set_ylim(0, 108)
axn.set_yticks([0, 50, 100])
axn.set_ylabel("Pulses (%)")
axn.set_xlabel("Day since start of pulse")
axn.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1 if last_day <= 15 else 2))

for ext in ("png", "pdf"):
    name = f"Figure_S_decay_comparison.{ext}"
    try:
        fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    except OSError:
        name = f"Figure_S_decay_comparison_{pd.Timestamp.now():%H%M%S}.{ext}"
        fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
        log(f"WARNING: figure file locked (open in another program?) - saved {name} instead")
    log(f"saved {name}")
plt.close(fig)
for stale in ("Figure_S_decay_tweaks.png", "Figure_S_decay_tweaks.pdf", "Figure_S_decay_tweaks_caption.txt"):
    try:
        (OUT / stale).unlink(missing_ok=True)       # earlier two-panel layout
    except OSError:
        pass

# =============================================================================
# CAPTION + TABLE + REPORT
# =============================================================================
def ci(r, m):
    return f"{r[f'b_{m}']:.3f} d⁻¹ (95% CI {r[f'b_{m}_lo']:.3f} to {r[f'b_{m}_hi']:.3f})"

o1 = onset.iloc[0]
cap_txt = (
    f"Figure S#. Decay of the respiration pulse compared between this study's pulses and FluxPulse windows (Nguyen et "
    f"al., 2025), using the composite method of Nguyen et al. with five changes. For each pulse and each 24-h period "
    f"since the start of the pulse, the mean of measured nighttime NEE (QC = 0) minus that pulse's pre-event baseline "
    f"(mean measured nighttime NEE in the {PRE_EVENT_HOURS} h before rain onset; for FluxPulse windows, before the window "
    f"start); points show the median across pulses on each day (offset slightly for visibility) and lines a fit of "
    f"a·exp(−b·day) to days 1–{cap}, the last day on which at least {CAP_MIN_FRACTION:.0%} of each method's pulses "
    f"contribute (lower panel); shading = 95% bootstrap interval ({N_BOOT} resamples of pulses). Later days (shaded, open "
    f"points) are shown but not fitted; days with fewer than {DISPLAY_MIN_PULSES} pulses are omitted. This study: "
    f"b = {ci(fin, 'slevin')}; FluxPulse: b = {ci(fin, 'fluxpulse')}; difference {fin.b_difference:.3f} "
    f"({fin.diff_lo:.3f} to {fin.diff_hi:.3f}). Response in the first 24 h (per-pulse excess, median): this study "
    f"{o1.median_slevin:.2f} vs FluxPulse {o1.median_fluxpulse:.2f} µmol m⁻² s⁻¹; difference {o1.median_difference:.2f} "
    f"(95% bootstrap CI {o1.diff_ci95_lo:.2f} to {o1.diff_ci95_hi:.2f}; Mann–Whitney p = {o1.mannwhitney_p:.3f}).")
if onset_paired is not None:
    q = onset_paired.iloc[0]
    cap_txt += (f" For the {int(q.n_pairs)} events detected by both methods (paired): {q.median_slevin:.2f} vs "
                f"{q.median_fluxpulse:.2f}; this study higher in {int(q.n_slevin_higher)} of {int(q.n_pairs)} events "
                f"(Wilcoxon signed-rank p = {q.wilcoxon_p:.3f}).")
(OUT / "Figure_S_decay_comparison_caption.txt").write_text(cap_txt, encoding="utf-8")
log("\n" + cap_txt)

tab = ladder[["variant", "cap_day", "b_slevin", "b_slevin_lo", "b_slevin_hi", "b_fluxpulse", "b_fluxpulse_lo",
              "b_fluxpulse_hi", "b_difference", "diff_lo", "diff_hi"]].copy()
tab_txt = ("Table S#. Decay rate b (d⁻¹) of the composite pulse for this study and FluxPulse, starting from the method of "
           "Nguyen et al. (2025) (row 0) and adding one change per row; 95% bootstrap intervals in brackets. ")
sig_rows = ladder.loc[~ladder["diff_ci_includes_0"].astype(bool), "variant"].tolist()
tab_txt += ("No row shows a difference whose interval excludes zero." if not sig_rows else
            "Rows whose difference interval excludes zero: " + "; ".join(sig_rows) + ".")
tab["this study"] = [f"{r.b_slevin:.3f} [{r.b_slevin_lo:.3f}, {r.b_slevin_hi:.3f}]" for r in tab.itertuples()]
tab["FluxPulse"] = [f"{r.b_fluxpulse:.3f} [{r.b_fluxpulse_lo:.3f}, {r.b_fluxpulse_hi:.3f}]" for r in tab.itertuples()]
tab["difference"] = [f"{r.b_difference:.3f} [{r.diff_lo:.3f}, {r.diff_hi:.3f}]" for r in tab.itertuples()]
tab[["variant", "cap_day", "this study", "FluxPulse", "difference"]].to_csv(OUT / "Table_S_decay_tweaks.csv", index=False,
                                                                         encoding="utf-8-sig")
(OUT / "Table_S_decay_tweaks_caption.txt").write_text(tab_txt, encoding="utf-8")
log("\n" + tab_txt)
log(tab[["variant", "this study", "FluxPulse", "difference"]].to_string(index=False))
(OUT / "decay_tweaks_report.txt").write_text("\n".join(LOG), encoding="utf-8")
log(f"\nSaved tables, figure and report to {OUT}")