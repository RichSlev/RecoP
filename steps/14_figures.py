"""
14_figures.py - every figure of the paper and its appendix, from this run. Read-only on the data.

Writes PNG (600 dpi) + PDF, 17 cm wide, to <outputs>/<site>/figures/:
  main/
    Fig1_method              detection + partitioning on one real pulse: (a) 6-h rain vs trigger, (b) deficit
                             clock vs its 50th percentile, (c) daily ET vs the 14-day baseline, (d) Reco
    Fig2_timeseries          whole record: rain + deficit, soil water + temperature, nightly NEE vs Reco
    Fig3_model               the model: baseline response to soil temperature x water, antecedent water, time;
                             soil water in pulse windows vs the baseline training range; pulse shape
    Fig4_composite           all pulses aligned on rain onset + three single pulses
    Fig5_detection_comparison   (from step 11, FluxPulse only)
    Fig6_light_response      GPP (Reco - NEE, no light used) vs FLUXNET GPP_DT
  appendix/
    FigA1_all_pulses         every pulse, night half-hours (from step 05)
    FigA2_pulse_pages.pdf    one page per pulse, day and night, with rain, soil water and the 95% band
                             (PNG per pulse in appendix/pulses/)
    FigA3_timeseries_by_year nightly means per year
    FigA4_nightly_skill      measured vs modelled nightly means, every series on the same nights
    FigB1_threshold_sensitivity   (from step 13)
    FigS1_decay_comparison   (from step 12, FluxPulse only)
  captions.md                every caption with the numbers of this run
"""
from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

if "spyder" not in sys.modules and "IPython" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recop import paths as P  # noqa: E402
from recop import baseline as M  # noqa: E402
from recop.config import PATHS  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

PULSE_FOR_FIG1 = None        # pulse id for Fig. 1; None = the pulse with most measured night NEE in its first 72 h
COMPOSITE_HOURS = (-24, 168)
COMPOSITE_BIN_H = 3
PPFD_MIN = 10.0
FIG_DIR = P.OUT_DIR / "figures"
MAIN, APP = FIG_DIR / "main", FIG_DIR / "appendix"
CM = 1 / 2.54
UNIT = "µmol m⁻² s⁻¹"

C_STUDY, C_FP, C_NT, C_BASE = "#eb6834", "#2a78d6", "#1baf7a", "#5f6368"
INK, INK2, MUTED, GRID = "#1f1f1f", "#5f6368", "#9aa0a6", "#e3e3e3"
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 600, "savefig.facecolor": "white", "figure.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, folder: Path, stem: str, pdf=True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for ext in (("png", "pdf") if pdf else ("png",)):
        f = folder / f"{stem}.{ext}"
        try:
            fig.savefig(f, bbox_inches="tight", pad_inches=0.02)
        except OSError:
            f = folder / f"{stem}_{pd.Timestamp.now():%H%M%S}.{ext}"
            fig.savefig(f, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {folder.name}/{stem}")
    return folder / f"{stem}.png"


def letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=8.5, ha="right", va="bottom")


def load_step(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def window(series: pd.Series, t0, h0, h1):
    return series.loc[t0 + pd.Timedelta(hours=h0):t0 + pd.Timedelta(hours=h1)]


# ============================================================================ data
def load_all():
    pul = pd.read_csv(PATHS["pulses_csv"], parse_dates=["onset", "offset", "pulse_active_start", "pulse_active_end"])
    reco = pd.read_csv(PATHS["reco_p_csv"], parse_dates=["TIMESTAMP_START"]).set_index("TIMESTAMP_START")
    f = M.load_fluxnet(P.FLUXNET_CSV).set_index("timestamp")
    f["precip_mm"] = pd.read_csv(P.GAUGE_CSV, parse_dates=["datetime"]).drop_duplicates("datetime").set_index(
        "datetime")["P_RAIN_1_1_1"].reindex(f.index)
    night_obs = f[M.NEE].where((f[M.NEE_QC] == M.MEASURED_QC) & (f[M.NIGHT] == 1)).astype(float)
    base = pd.read_csv(PATHS["baseline_csv"], parse_dates=["TIMESTAMP_START"])
    spec = pd.read_csv(PATHS["inpulse_spec_csv"]).iloc[0]
    curves = pd.read_csv(PATHS["curves_csv"]) if PATHS["curves_csv"].exists() else None
    return pul, reco, f, night_obs, base, spec, curves


def nightly(series: pd.Series, min_n=M.NIGHT_MIN_OBS) -> pd.Series:
    key = (series.index - pd.Timedelta(hours=12)).normalize()
    g = series.groupby(key)
    return g.mean().where(g.count() >= min_n)


def pick_fig1_pulse(pul, night_obs):
    if PULSE_FOR_FIG1 is not None:
        return PULSE_FOR_FIG1
    n = {r.pulse_id: window(night_obs, r.onset, 0, 72).notna().sum() for r in pul.itertuples()}
    return max(n, key=lambda k: (n[k], -k))


# ============================================================================ Fig. 1
def fig1(pul, reco, night_obs, caps):
    m01 = load_step("step01_fig", "01_detect_pulses.py")
    df = m01.load_and_resolve_columns(m01.INPUT_FILE)
    tsm = m01.infer_timestep_minutes(df)
    df = m01.derive_et_and_mask(df, tsm)
    cfg = m01.make_config(tsm)
    ts = pd.DatetimeIndex(df[m01.TIMESTAMP])
    rain = pd.Series(df[m01.PRECIP].to_numpy(float), index=ts)
    deficit = pd.Series(m01.build_deficit_clock(df), index=ts)
    daily = m01.compute_daily_et(df, cfg)
    z_thr = json.loads((PATHS["pulse_dir"] / "run_metadata.json").read_text(encoding="utf-8"))["null_distribution_summary"]["null_threshold_zscore"]
    pid = pick_fig1_pulse(pul, night_obs)
    r = pul[pul.pulse_id == pid].iloc[0]
    t0 = r.onset
    fig = plt.figure(figsize=(17 * CM, 10.5 * CM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    w = window(rain.fillna(0).rolling(f"{cfg.precip_agg_window_hours:g}h").sum(), t0, -72, 72)
    hrs = (w.index - t0) / pd.Timedelta(hours=1)
    ax.fill_between(hrs, 0, w.values, color=C_FP, alpha=0.35, lw=0)
    ax.plot(hrs, w.values, color=C_FP, lw=1)
    ax.axhline(cfg.precip_threshold_mm, color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.text(70, cfg.precip_threshold_mm, f"trigger {cfg.precip_threshold_mm:g} mm", ha="right", va="bottom",
            fontsize=6.5, color=INK2)
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlim=(-72, 72), xlabel="Hours since rain onset", ylabel="Rain in previous 6 h (mm)")
    ax.set_title(f"Rain trigger (pulse {pid}, {t0:%d %b %Y})", loc="left")
    letter(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    pct50 = float(np.percentile(deficit.loc[:t0].values, 50))
    w = deficit.loc[t0 - pd.Timedelta(days=150):t0 + pd.Timedelta(days=10)]
    ax.plot((w.index - t0) / pd.Timedelta(days=1), w.values, color=C_BASE, lw=1)
    ax.axhline(pct50, color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.text(-148, pct50, "50th percentile of the record so far", va="bottom", fontsize=6.5, color=INK2)
    d0 = deficit.loc[:t0].iloc[-1]
    ax.plot(0, d0, "o", ms=5, color=C_STUDY, mec="white", mew=0.7)
    ax.annotate(f"{r.antecedent_deficit_percentile:.0f}th percentile", (0, d0), xytext=(-6, 4),
                textcoords="offset points", ha="right", fontsize=6.5, color=C_STUDY)
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlim=(-150, 10), xlabel="Days since rain onset", ylabel="Deficit clock D (mm)")
    ax.set_title("Antecedent dryness", loc="left")
    letter(ax, "b")

    ax = fig.add_subplot(gs[1, 0])
    ev = m01.et_evidence(daily, t0.normalize(), r.offset.normalize(), cfg)
    dd0 = t0.normalize()
    dw = daily.loc[dd0 - pd.Timedelta(days=cfg.baseline_days + 2):dd0 + pd.Timedelta(days=10)]
    dd = (dw.index - dd0) / pd.Timedelta(days=1)
    ok = dw.trustworthy.to_numpy(bool)
    m, s = ev["baseline_mean_mm"], ev["baseline_std_mm"]
    ax.axvspan(-cfg.baseline_days, -1, color=GRID, lw=0, zorder=0)
    ax.text(-cfg.baseline_days + 0.3, 0.98, f"{cfg.baseline_days:g}-day baseline", transform=ax.get_xaxis_transform(),
            va="top", fontsize=6.5, color=INK2)
    e0 = (r.offset.normalize() - dd0).days + cfg.evidence_lag_days
    ax.axvspan(e0 - 0.5, e0 + cfg.evidence_days - 0.5, color=C_STUDY, alpha=0.12, lw=0, zorder=0)
    ax.text(e0, 0.98, "evidence window", transform=ax.get_xaxis_transform(), va="top", fontsize=6.5, color=C_STUDY)
    if np.isfinite(m):
        ax.axhline(m, color=INK2, lw=0.8)
        ax.axhspan(m - s, m + s, color=MUTED, alpha=0.15, lw=0)
    ax.bar(dd[ok], dw.daily_et_mm[ok], width=0.75, color=C_BASE, lw=0)
    ax.bar(dd[~ok], dw.daily_et_mm[~ok], width=0.75, color="white", edgecolor=MUTED, lw=0.5)
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlabel="Days since rain onset", ylabel="Daily ET (mm d⁻¹)")
    ax.set_title(f"ET response: z = {r.et_evidence_zscore:.1f} (confirmed if ≥ {z_thr:.1f})", loc="left")
    letter(ax, "c")

    ax = fig.add_subplot(gs[1, 1])
    a, b = t0 - pd.Timedelta(days=3), t0 + pd.Timedelta(days=9)
    rr = reco.loc[a:b]
    x = (rr.index - t0) / pd.Timedelta(days=1)
    ax.axvspan(0, (r.pulse_active_end - t0) / pd.Timedelta(days=1), color=C_STUDY, alpha=0.08, lw=0, zorder=0)
    if "RECO_P_P2_5" in rr:
        ax.fill_between(x, rr.RECO_P_P2_5, rr.RECO_P_P97_5, color=C_STUDY, alpha=0.2, lw=0, label="95% band")
    ax.plot(x, rr.RECO_BASE.where(rr.pulse_id.isna()), color=C_BASE, lw=0.9, label="baseline")
    ax.plot(x, rr.RECO_MC, color=C_BASE, lw=0.9, ls=(0, (3, 2)), label="moisture corrected B$_{mc}$ (no rain)")
    ax.plot(x, rr.RECO_P, color=C_STUDY, lw=1.1, label="R$_{eco}$(p)")
    no = night_obs.loc[a:b]
    ax.plot((no.index - t0) / pd.Timedelta(days=1), no.values, ".", ms=2.2, color=INK, label="night NEE (measured)")
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlim=(-3, 9), xlabel="Days since rain onset", ylabel=f"CO₂ flux ({UNIT})")
    ax.set_title("R$_{eco}$(p) = B$_{mc}$ + g(R) · f(t)", loc="left")
    ax.legend(loc="upper right", fontsize=6, handlelength=1.4)
    letter(ax, "d")
    caps["Fig1_method"] = (
        f"Pulse detection and partitioning on pulse {pid} (rain onset {t0:%d %B %Y %H:%M}). (a) Rolling 6-h gauge rain "
        f"against the {cfg.precip_threshold_mm:g} mm trigger. (b) Deficit clock D at the "
        f"{r.antecedent_deficit_percentile:.0f}th percentile of the record (needs ≥ 50th). (c) Daily ET against the "
        f"{cfg.baseline_days}-day pre-event baseline (mean ± SD); evidence z = {r.et_evidence_zscore:.2f}, threshold "
        f"{z_thr:.2f} (95th percentile of background days); open bars = days with too little ET data. (d) Reco: "
        "baseline outside the window, the moisture-corrected baseline B_mc (soil water held at its pre-rain value) inside "
        "it, and R_eco(p) = B_mc + g(R)·f(t) with its 95% band; points = measured night-time NEE. Shading = pulse window.")
    return save(fig, MAIN, "Fig1_method")


# ============================================================================ Fig. 2
def fig2(pul, reco, f, night_obs, caps):
    day_rain = f["precip_mm"].resample("D").sum(min_count=1)
    m01 = sys.modules.get("step01_fig")
    fig, axs = plt.subplots(3, 1, figsize=(17 * CM, 12 * CM), sharex=True, gridspec_kw={"hspace": 0.18})
    ax = axs[0]
    ax.bar(day_rain.index, day_rain.values, width=1, color=C_FP, lw=0)
    ax.set_ylabel("Rain (mm d⁻¹)")
    if m01 is not None:
        df = m01.load_and_resolve_columns(m01.INPUT_FILE)
        df = m01.derive_et_and_mask(df, m01.infer_timestep_minutes(df))
        dfc = pd.Series(m01.build_deficit_clock(df), index=pd.DatetimeIndex(df[m01.TIMESTAMP])).resample("D").last()
        a2 = ax.twinx()
        a2.plot(dfc.index, dfc.values, color=C_BASE, lw=0.8)
        a2.set_ylabel("Deficit D (mm)", color=C_BASE)
        a2.spines["top"].set_visible(False)
    letter(ax, "a")
    ax = axs[1]
    swc = f[M.SWC3].where(f[M.SWC3 + "_QC"].isin([0, 1])).resample("D").mean()
    ts = f[M.TS3].where(f[M.TS3 + "_QC"].isin([0, 1])).resample("D").mean()
    ax.plot(swc.index, swc.values, color=C_FP, lw=0.8)
    ax.set_ylabel("Soil water (shallow)", color=C_FP)
    a2 = ax.twinx()
    a2.plot(ts.index, ts.values, color=C_STUDY, lw=0.6, alpha=0.8)
    a2.set_ylabel("Soil temp. (°C)", color=C_STUDY)
    a2.spines["top"].set_visible(False)
    letter(ax, "b")
    ax = axs[2]
    nm, nr = nightly(night_obs), nightly(reco.RECO_P.where(reco[M.NIGHT] == 1))
    ax.plot(nm.index, nm.values, ".", ms=1.8, color=INK, label="measured night NEE (nightly mean)")
    ax.plot(nr.index, nr.values, color=C_STUDY, lw=0.6, label="R$_{eco}$(p) (nightly mean)")
    ax.set_ylabel(f"Night CO₂ ({UNIT})")
    ax.legend(loc="upper left", fontsize=6.3, markerscale=3)
    letter(ax, "c")
    for a in axs:
        for r in pul.itertuples():
            a.axvspan(r.pulse_active_start, r.pulse_active_end, color=C_STUDY, alpha=0.18, lw=0)
    caps["Fig2_timeseries"] = (
        f"Whole record, {f.index.min():%Y}–{f.index.max():%Y}. (a) Daily gauge rain and the antecedent deficit clock D. "
        "(b) Daily mean shallow soil water and soil temperature. (c) Nightly mean measured night-time NEE (QC 0, nights "
        f"with ≥ {M.NIGHT_MIN_OBS} measured half-hours) and nightly mean modelled Reco. Shading: the {len(pul)} pulse windows.")
    return save(fig, MAIN, "Fig2_timeseries")


# ============================================================================ Fig. 3
def fig3(reco, base, spec, curves, caps):
    import pickle
    with open(PATHS["baseline_model_pkl"], "rb") as fh:
        bm = pickle.load(fh)
    g, lo, hi = bm["gam"], bm["lo"], bm["hi"]
    tr = base[base.in_baseline_training.astype(bool)]
    med = tr[M.BASE_COLS].median()
    rng = np.random.default_rng(M.SEED)
    try:
        draws = list(M.draw_baselines(g, 100, rng))
    except (KeyError, AttributeError, np.linalg.LinAlgError):
        draws = []

    def pdp(X):
        y = M.predict_clamped(g, X, lo, hi)
        if not draws:
            return y, None, None
        D = np.array([M.predict_clamped(gk, X, lo, hi) for gk in draws])
        return y, np.percentile(D, 2.5, axis=0), np.percentile(D, 97.5, axis=0)

    fig = plt.figure(figsize=(17 * CM, 10.5 * CM))
    gs = GridSpec(2, 3, figure=fig, hspace=0.6, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    sw = np.linspace(*np.nanpercentile(tr[M.SWC3], [1, 99]), 80)
    for q, col in zip((10, 50, 90), ("#2a78d6", INK2, C_STUDY)):
        t = np.nanpercentile(tr[M.TS3], q)
        X = np.column_stack([np.full_like(sw, t), sw, np.full_like(sw, med["SWC_ANTECEDENT"]), np.full_like(sw, med["t_days"])])
        y, l_, h_ = pdp(X)
        if l_ is not None:
            ax.fill_between(sw, l_, h_, color=col, alpha=0.15, lw=0)
        ax.plot(sw, y, color=col, lw=1.1, label=f"soil T {t:.0f} °C ({q}th pct)")
    ax.set(xlabel="Shallow soil water", ylabel=f"Baseline Reco ({UNIT})")
    ax.set_title("Soil temperature × water", loc="left")
    ax.legend(fontsize=5.8)
    letter(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    sa = np.linspace(*np.nanpercentile(tr["SWC_ANTECEDENT"], [1, 99]), 80)
    X = np.column_stack([np.full_like(sa, med[M.TS3]), np.full_like(sa, med[M.SWC3]), sa, np.full_like(sa, med["t_days"])])
    y, l_, h_ = pdp(X)
    if l_ is not None:
        ax.fill_between(sa, l_, h_, color=INK2, alpha=0.15, lw=0)
    ax.plot(sa, y, color=INK2, lw=1.1)
    ax.set(xlabel="Antecedent soil water (3-day mean)", ylabel=f"Baseline Reco ({UNIT})")
    ax.set_title("Antecedent soil water", loc="left")
    letter(ax, "b")
    ax = fig.add_subplot(gs[0, 2])
    tt = np.linspace(tr["t_days"].min(), tr["t_days"].max(), 300)
    X = np.column_stack([np.full_like(tt, med[M.TS3]), np.full_like(tt, med[M.SWC3]), np.full_like(tt, med["SWC_ANTECEDENT"]), tt])
    y, l_, h_ = pdp(X)
    dates = pd.Timestamp(bm["t0"]) + pd.to_timedelta(tt, unit="D")
    if l_ is not None:
        ax.fill_between(dates, l_, h_, color=INK2, alpha=0.15, lw=0)
    ax.plot(dates, y, color=INK2, lw=1.0)
    ax.set(ylabel=f"Baseline Reco ({UNIT})")
    ax.set_title("Slow reference level, s(time)", loc="left")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(max(1, round((dates[-1].year - dates[0].year) / 4))))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    letter(ax, "c")
    ax = fig.add_subplot(gs[1, 0])
    inwin = reco.loc[reco.pulse_id.notna() & (reco[M.NIGHT] == 1)].index
    swc_all = base.set_index("TIMESTAMP_START")[M.SWC3]
    bins = np.linspace(*np.nanpercentile(swc_all, [0.5, 99.9]), 40)
    ax.hist(tr[M.SWC3].dropna(), bins=bins, density=True, color=MUTED, alpha=0.7, lw=0, label="baseline training nights")
    ax.hist(swc_all.reindex(inwin).dropna(), bins=bins, density=True, histtype="step", color=C_STUDY, lw=1.1,
            label="night, inside pulse windows")
    ax.axvline(tr[M.SWC3].max(), color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set(xlabel="Shallow soil water", ylabel="Density")
    ax.set_title("Soil water: windows vs training", loc="left")
    ax.legend(fontsize=5.8)
    letter(ax, "d")
    for k, (x, y, xl, yl, title) in enumerate((
            ("rain_mm", "size_factor", "Gauge rain since onset, R (mm)", "g(R), 1 = average pulse", "Pulse size g(R)"),
            ("hours_since_onset", "added_co2_umol", "Hours since rain onset, t", f"g·f, average pulse ({UNIT})",
             "Time course f(t)"))):
        ax = fig.add_subplot(gs[1, 1 + k])
        if curves is not None:
            if f"{y}_ci_2.5" in curves:
                ax.fill_between(curves[x], curves[f"{y}_ci_2.5"], curves[f"{y}_ci_97.5"], color=C_STUDY, alpha=0.2,
                                lw=0, label="95% interval (pulses resampled)")
            ax.plot(curves[x], curves[y], color=C_STUDY, lw=1.4, label="fit on all pulses")
        if k == 0:
            ax.axhline(1, color=MUTED, lw=0.6, ls=":")
            ax.legend(fontsize=5.8)
        ax.set(xlabel=xl, ylabel=yl)
        ax.set_title(title, loc="left")
        letter(ax, "ef"[k])
    caps["Fig3_model"] = (
        "The Reco model. (a–c) Baseline Gamma GAM fitted to measured night-time NEE outside pulse windows, each effect "
        "with the other predictors at their training medians; bands = 95% intervals from the GAM posterior. (a) Soil "
        "water response at the 10th, 50th and 90th percentile of soil temperature; (b) 3-day antecedent soil water; "
        "(c) slow reference level s(time). (d) Night-time shallow soil water inside pulse windows vs the baseline "
        "training nights (dashed: training maximum). (e–f) The pulse term of R_eco(p) = B_mc + g(R)·f(t), fitted to "
        f"{int(spec['n'])} measured night half-hours in {int(spec['n_pulses'])} pulses: (e) pulse size g against gauge "
        "rain since onset (monotone increasing; 1 = the average pulse), (f) the added CO₂ of an average pulse against "
        "hours since rain onset (unconstrained); 95% intervals from resampling pulses.")
    return save(fig, MAIN, "Fig3_model")


# ============================================================================ Fig. 4
def aligned(series: pd.Series, onsets, h0, h1) -> pd.DataFrame:
    rows = []
    for i, t0 in enumerate(onsets):
        w = window(series, t0, h0, h1)
        rows.append(pd.DataFrame({"pulse": i, "h": (w.index - t0) / pd.Timedelta(hours=1), "v": w.values}))
    return pd.concat(rows, ignore_index=True)


def fig4(pul, reco, night_obs, caps):
    h0, h1 = COMPOSITE_HOURS
    starts = list(pul.pulse_active_start)
    mod = aligned(reco.RECO_P, starts, h0, h1)
    dry = aligned(reco.RECO_NO_PULSE, starts, h0, h1)
    obs = aligned(night_obs, starts, h0, h1)
    obs["bin"] = np.floor(obs.h / COMPOSITE_BIN_H) * COMPOSITE_BIN_H + COMPOSITE_BIN_H / 2

    def mean_sem(d, key="h"):
        g = d.dropna().groupby(key).v
        return g.mean(), g.sem(), g.count()

    mm, ms, _ = mean_sem(mod)
    bm, _, _ = mean_sem(dry)
    pm = obs.dropna().groupby(["bin", "pulse"]).v.mean().reset_index()
    om, osem, on = mean_sem(pm, "bin")
    keep = on >= 3
    fig = plt.figure(figsize=(17 * CM, 9.5 * CM))
    gs = GridSpec(3, 3, figure=fig, width_ratios=[1, 1, 0.95], hspace=0.65, wspace=0.42)
    ax = fig.add_subplot(gs[:, :2])
    ax.fill_between(mm.index, mm - ms, mm + ms, color=C_STUDY, alpha=0.25, lw=0)
    ax.plot(mm.index, mm.values, color=C_STUDY, lw=1.3, label=f"R$_{{eco}}$(p), mean ± SEM (n = {len(pul)})")
    ax.plot(bm.index, bm.values, color=C_BASE, lw=1.0, ls=(0, (3, 2)), label="no-pulse counterfactual (B$_{mc}$)")
    ax.errorbar(om.index[keep], om[keep], yerr=osem[keep], fmt="o", ms=2.8, color=INK, lw=0.6, capsize=0,
                label=f"measured night NEE, {COMPOSITE_BIN_H}-h bins")
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlim=(h0, h1), xlabel="Hours since rain onset (SOP)", ylabel=f"CO₂ flux ({UNIT})")
    ax.set_xticks(np.arange(0, h1 + 1, 24))
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.legend(loc="upper right", fontsize=6.3)
    letter(ax, "a")
    peak = {r.pulse_id: window(night_obs, r.onset, 0, 48).max() for r in pul.itertuples()}
    order = pul.assign(pk=pul.pulse_id.map(peak)).dropna(subset=["pk"]).sort_values("pk")
    picks = [order.iloc[-1], order.iloc[len(order) // 2], order.iloc[0]] if len(order) >= 3 else list(order.itertuples())
    for k, (r, tag) in enumerate(zip(picks, ["largest peak", "median peak", "smallest peak"])):
        a2 = fig.add_subplot(gs[k, 2])
        t0 = r.pulse_active_start
        rr = reco.loc[t0 - pd.Timedelta(days=2):t0 + pd.Timedelta(days=7)]
        dd = (rr.index - t0) / pd.Timedelta(days=1)
        a2.axvspan(0, (r.pulse_active_end - t0) / pd.Timedelta(days=1), color=C_STUDY, alpha=0.1, lw=0)
        a2.plot(dd, rr.RECO_NO_PULSE, color=C_BASE, lw=0.7, ls=(0, (3, 2)))
        a2.plot(dd, rr.RECO_P, color=C_STUDY, lw=0.9)
        no = night_obs.loc[t0 - pd.Timedelta(days=2):t0 + pd.Timedelta(days=7)]
        a2.plot((no.index - t0) / pd.Timedelta(days=1), no.values, ".", ms=1.6, color=INK)
        a2.set_xlim(-2, 7)
        a2.set_title(f"Pulse {int(r.pulse_id)}, {r.onset:%b %Y} ({tag})", loc="left", fontsize=7)
        a2.tick_params(labelsize=6.5)
        if k == 2:
            a2.set_xlabel("Days since rain onset", fontsize=7)
        letter(a2, "bcd"[k], x=-0.08)
    fig.text(0.665, 0.5, f"CO₂ flux ({UNIT})", rotation=90, va="center", ha="center", fontsize=7)
    caps["Fig4_composite"] = (
        f"(a) All {len(pul)} pulses aligned on rain onset: R_eco(p) (mean ± SEM across pulses), the no-pulse "
        f"counterfactual (moisture-corrected baseline B_mc) and measured night-time NEE (QC 0, mean ± SEM of per-pulse {COMPOSITE_BIN_H}-h "
        f"means, bins with ≥ 3 pulses). Mean R_eco(p) peaks at {mm.loc[0:24].max():.2f} {UNIT} "
        f"(+{float(mm.loc[0:24].idxmax()):.1f} h) vs {bm.loc[0:24].mean():.2f} for the counterfactual. (b–d) Pulses "
        + ", ".join(str(int(r.pulse_id)) for r in picks) + " (largest, median and smallest first-48-h night NEE peak).")
    return save(fig, MAIN, "Fig4_composite")


# ============================================================================ Fig. 6
def rect_hyp(ppfd, alpha, gmax):
    return alpha * ppfd * gmax / (alpha * ppfd + gmax)


def fig6(reco, f, caps):
    if not {"PPFD_IN", "GPP_DT_VUT_REF"} <= set(f.columns):
        caps["Fig6_light_response"] = "SKIPPED: PPFD_IN or GPP_DT_VUT_REF not in the flux file"
        return None
    d = pd.DataFrame({"ppfd": f.PPFD_IN, "gpp_dt": f.GPP_DT_VUT_REF})
    d["gpp_study"] = reco.RECO_P.reindex(d.index) - reco[M.NEE].reindex(d.index)
    d = d[d.ppfd >= PPFD_MIN].dropna()
    fits = {}
    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 7 * CM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, col, lab, c, let in ((axes[0], "gpp_study", "This study (Reco − NEE, no light used)", C_STUDY, "a"),
                                 (axes[1], "gpp_dt", "FLUXNET GPP_DT (Lasslop et al., 2010)", C_FP, "b")):
        x, y = d.ppfd.to_numpy(), d[col].to_numpy()
        (al, gm), _ = curve_fit(rect_hyp, x, y, p0=(0.02, 20), bounds=([1e-5, 0.1], [1, 200]), maxfev=20000)
        pred = rect_hyp(x, al, gm)
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rmse = float(np.sqrt(((y - pred) ** 2).mean()))
        fits[col] = {"alpha": al, "GPPmax": gm, "R2": r2, "RMSE": rmse, "n": len(y)}
        sub = np.random.default_rng(0).choice(len(x), size=min(6000, len(x)), replace=False)
        ax.plot(x[sub], y[sub], ".", ms=1.2, color=MUTED, alpha=0.35, rasterized=True)
        bins = np.arange(PPFD_MIN, np.nanpercentile(x, 99.5) + 100, 100)
        idx = np.digitize(x, bins)
        bx = [x[idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 30]
        by = [np.median(y[idx == i]) for i in range(1, len(bins)) if (idx == i).sum() > 30]
        ax.plot(bx, by, "o", ms=3, color=c, mec="white", mew=0.5, label="median per 100 µmol bin")
        xx = np.linspace(0, x.max(), 200)
        ax.plot(xx, rect_hyp(xx, al, gm), color=INK, lw=1.0, label="rectangular hyperbola")
        ax.text(0.98, 0.04, f"α = {al:.4f}\nGPPmax = {gm:.1f}\nR² = {r2:.3f}, RMSE = {rmse:.2f}\nn = {len(y):,}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
        ax.set_title(lab, loc="left", fontsize=7.5)
        ax.set_xlabel("PPFD (µmol m⁻² s⁻¹)")
        ax.grid(color=GRID, lw=0.4)
        letter(ax, let)
    axes[0].set_ylabel(f"GPP ({UNIT})")
    axes[0].legend(loc="upper left", fontsize=6.3)
    axes[0].set_ylim(*np.nanpercentile(np.r_[d.gpp_study, d.gpp_dt], [0.5, 99.5]))
    pd.DataFrame(fits).T.to_csv(P.OUT_DIR / "tables" / "Table_light_response_fits.csv")
    s, g = fits["gpp_study"], fits["gpp_dt"]
    caps["Fig6_light_response"] = (
        f"Light response of GPP for PPFD ≥ {PPFD_MIN:g} {UNIT} (n = {s['n']:,} half-hours each). (a) This study: GPP = "
        f"Reco − NEE, built without light data: α = {s['alpha']:.4f}, GPPmax = {s['GPPmax']:.2f}, R² = {s['R2']:.3f}. "
        f"(b) FLUXNET GPP_DT: α = {g['alpha']:.4f}, GPPmax = {g['GPPmax']:.2f}, R² = {g['R2']:.3f}. Grey = half-hours "
        "(random 6000), points = bin medians, line = rectangular-hyperbola fit.")
    return save(fig, MAIN, "Fig6_light_response")


# ============================================================================ appendix
def pulse_pages(pul, reco, f, night_obs, caps):
    pdir = APP / "pulses"
    pdir.mkdir(parents=True, exist_ok=True)
    with PdfPages(APP / "FigA2_pulse_pages.pdf") as pdf:
        for r in pul.itertuples():
            a, b = r.onset - pd.Timedelta(days=2), r.pulse_active_end + pd.Timedelta(days=2)
            rr, ff = reco.loc[a:b], f.loc[a:b]
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(17 * CM, 11 * CM), sharex=True,
                                           gridspec_kw={"height_ratios": [1, 2.2], "hspace": 0.08})
            ax1.bar(ff.index, ff.precip_mm, width=1 / 48, color=C_FP, lw=0)
            ax1.set_ylabel("Rain (mm / 30 min)", color=C_FP)
            s2 = ax1.twinx()
            s2.plot(ff.index, ff[M.SWC3].where(ff[M.SWC3 + "_QC"].isin([0, 1])), color=INK2, lw=0.9)
            s2.set_ylabel("Soil water (shallow)", color=INK2)
            s2.spines["top"].set_visible(False)
            for ax in (ax1, ax2):
                ax.axvspan(r.pulse_active_start, r.pulse_active_end, color=C_STUDY, alpha=0.07, lw=0)
                nights = rr.index[rr[M.NIGHT] == 1]
                for k in np.split(nights, np.flatnonzero(np.diff(nights) > pd.Timedelta(minutes=30)) + 1):
                    if len(k):
                        ax.axvspan(k[0], k[-1], color=GRID, alpha=0.6, lw=0, zorder=0)
            if "RECO_P_P2_5" in rr:
                ax2.fill_between(rr.index, rr.RECO_P_P2_5, rr.RECO_P_P97_5, color=C_STUDY, alpha=0.2, lw=0,
                                 label="95% band")
            ax2.plot(rr.index, rr.RECO_BASE.where(rr.pulse_id.isna()), color=C_BASE, lw=0.8, label="baseline")
            ax2.plot(rr.index, rr.RECO_MC, color=C_BASE, lw=0.8, ls=(0, (3, 2)), label="moisture corrected B$_{mc}$")
            if "RECO_NT_VUT_REF" in ff:
                ax2.plot(rr.index, ff.RECO_NT_VUT_REF.reindex(rr.index), color=C_NT, lw=0.8, label="Reichstein 2005")
            ax2.plot(rr.index, rr.RECO_P, color=C_STUDY, lw=1.1, label="R$_{eco}$(p)")
            no = night_obs.loc[a:b]
            wet = ff.precip_mm.reindex(no.index).fillna(0) > 0
            ax2.plot(no.index[~wet], no[~wet], ".", ms=2.6, color=INK, label="measured night NEE")
            if wet.any():
                ax2.plot(no.index[wet], no[wet], "o", ms=2.6, mfc="none", mec=MUTED, mew=0.6,
                         label="measured, rain half-hour")
            ax2.axvline(r.onset, color=INK, lw=0.6, ls=(0, (2, 2)))
            ax2.set_ylabel(f"CO₂ flux ({UNIT})")
            ax2.legend(loc="upper right", fontsize=6, ncol=2)
            ax1.set_title(f"Pulse {int(r.pulse_id)}: rain onset {r.onset:%d %b %Y %H:%M}; window "
                          f"{r.pulse_active_duration_days:.0f} d; deficit {r.antecedent_deficit_percentile:.0f}th pct; "
                          f"ET z = {r.et_evidence_zscore:.1f}", loc="left", fontsize=7.5)
            fig.autofmt_xdate()
            pdf.savefig(fig, bbox_inches="tight")
            fig.savefig(pdir / f"pulse_{int(r.pulse_id):02d}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
    print(f"Saved appendix/FigA2_pulse_pages.pdf ({len(pul)} pages) + appendix/pulses/*.png")
    caps["FigA2_pulse_pages"] = (
        "One page per pulse. Top: half-hourly gauge rain and shallow soil water. Bottom: R_eco(p) (fitted on all pulses) "
        "with its 95% band (baseline-coefficient posterior × pulse resampling), the baseline outside and the "
        "moisture-corrected baseline B_mc inside the window, Reichstein 2005 (RECO_NT_VUT_REF), and measured night-time "
        "NEE (QC 0; open circles = rain half-hours). Grey "
        "bands = night; shading = pulse window; dashed line = rain onset.")


def timeseries_by_year(pul, reco, night_obs, f, caps):
    years = sorted(set(reco.index.year))
    fig, axs = plt.subplots(len(years), 1, figsize=(17 * CM, 3.6 * CM * len(years)), squeeze=False)
    nm = nightly(night_obs)
    nr = nightly(reco.RECO_P.where(reco[M.NIGHT] == 1), 1)
    lo = nightly(reco.RECO_P_P2_5.where(reco[M.NIGHT] == 1), 1) if "RECO_P_P2_5" in reco else None
    hi = nightly(reco.RECO_P_P97_5.where(reco[M.NIGHT] == 1), 1) if lo is not None else None
    rain = f.precip_mm.resample("D").sum(min_count=1)
    for ax, y in zip(axs[:, 0], years):
        sl = slice(f"{y}-01-01", f"{y}-12-31")
        r2 = ax.twinx()
        r2.bar(rain.loc[sl].index, rain.loc[sl].values, width=1, color=C_FP, alpha=0.35, lw=0)
        r2.set_ylabel("Rain (mm d⁻¹)", color=C_FP, fontsize=6.5)
        r2.spines["top"].set_visible(False)
        if lo is not None:
            ax.fill_between(lo.loc[sl].index, lo.loc[sl], hi.loc[sl], color=C_STUDY, alpha=0.2, lw=0)
        ax.plot(nr.loc[sl].index, nr.loc[sl].values, color=C_STUDY, lw=0.8)
        ax.plot(nm.loc[sl].index, nm.loc[sl].values, ".", ms=2, color=INK)
        for r in pul.itertuples():
            if r.onset.year == y:
                ax.axvspan(r.pulse_active_start, r.pulse_active_end, color=C_STUDY, alpha=0.15, lw=0)
        ax.set_xlim(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"))
        ax.set_title(str(y), loc="left", fontsize=7.5)
        ax.set_ylabel(f"Night CO₂ ({UNIT})", fontsize=6.5)
        ax.set_zorder(r2.get_zorder() + 1)
        ax.patch.set_visible(False)
    caps["FigA3_timeseries_by_year"] = (
        "Nightly means per year: measured night-time NEE (points, nights with ≥ "
        f"{M.NIGHT_MIN_OBS} measured half-hours), R_eco(p) (line) with its 95% band, daily gauge rain (bars) and "
        "pulse windows (shading).")
    return save(fig, APP, "FigA3_timeseries_by_year")


def nightly_skill(reco, f, caps):
    d = reco.copy()
    if "RECO_NT_VUT_REF" in f:
        d["RECO_NT_VUT_REF"] = f["RECO_NT_VUT_REF"].reindex(d.index)
    series = {"R_eco(p), pulse unseen": "RECO_P_UNSEEN", "R_eco(p), fully out-of-sample": "RECO_P_CV",
              "Reichstein 2005": "RECO_NT_VUT_REF"}
    if P.HAS_FLUXPULSE and P.FLUXPULSE_RECO_CSV.exists():
        fp = pd.read_csv(P.FLUXPULSE_RECO_CSV, usecols=["TIMESTAMP_START", "RECO_pulse"], na_values=-9999)
        fp.index = pd.to_datetime(fp.TIMESTAMP_START.astype("int64").astype(str), format="%Y%m%d%H%M")
        d["RECO_pulse"] = fp[~fp.index.duplicated()].RECO_pulse.reindex(d.index)
        series["FluxPulse"] = "RECO_pulse"
    series = {k: v for k, v in series.items() if v in d}
    rows = (d[M.NIGHT] == 1) & (d[M.NEE_QC] == M.MEASURED_QC) & d[M.NEE].notna() & d[list(series.values())].notna().all(axis=1)
    sub = d.loc[rows]
    key = (sub.index - pd.Timedelta(hours=12)).normalize()
    g = sub.groupby(key)
    nm = g[[M.NEE] + list(series.values())].mean()[g.size() >= M.NIGHT_MIN_OBS]
    fig, axs = plt.subplots(2, 2, figsize=(12 * CM, 12.5 * CM), gridspec_kw={"hspace": 0.45, "wspace": 0.3})
    lim = np.nanpercentile(nm.to_numpy(), [0.5, 99.5])
    for ax in axs.ravel()[len(series):]:
        ax.axis("off")
    for ax, (lab, c) in zip(axs.ravel(), series.items()):
        m = M.metrics(nm[M.NEE], nm[c])
        ax.plot(nm[c], nm[M.NEE], ".", ms=2, color=INK, alpha=0.5)
        ax.plot(lim, lim, color=C_STUDY, lw=0.8)
        ax.set(xlim=lim, ylim=lim, xlabel="Modelled (nightly mean)")
        ax.set_title(f"{lab}\nR² = {m['R2']:.2f}, RMSE = {m['RMSE']:.2f}", loc="left", fontsize=6.5)
        ax.set_aspect("equal")
        ax.set_ylabel("Measured (nightly mean)")
    caps["FigA4_nightly_skill"] = (
        f"Measured vs modelled nightly means on the same {len(nm):,} nights (≥ {M.NIGHT_MIN_OBS} measured half-hours, "
        "every series present). Pulse unseen = each pulse predicted by a fit without it; fully out-of-sample = in "
        "addition, the baseline with 10-day blocks left out. Line = 1:1.")
    return save(fig, APP, "FigA4_nightly_skill")


def copy_fig(src_stem: Path, folder: Path, dst_stem: str, caps: dict, caption: Path | None = None) -> None:
    found = False
    for ext in ("png", "pdf"):
        src = src_stem.with_suffix(f".{ext}")
        if src.exists():
            shutil.copy2(src, folder / f"{dst_stem}.{ext}")
            found = True
    if found:
        caps[dst_stem] = (caption.read_text(encoding="utf-8").strip() if caption is not None and caption.exists()
                          else "")
        print(f"Copied {folder.name}/{dst_stem}")
    else:
        caps[dst_stem] = "NOT MADE (the step that draws it was skipped)"


def main() -> None:
    for d in (MAIN, APP, P.OUT_DIR / "tables"):
        d.mkdir(parents=True, exist_ok=True)
    pul, reco, f, night_obs, base, spec, curves = load_all()
    caps: dict[str, str] = {}
    fig1(pul, reco, night_obs, caps)
    fig2(pul, reco, f, night_obs, caps)
    fig3(reco, base, spec, curves, caps)
    fig4(pul, reco, night_obs, caps)
    copy_fig(P.OUT_DIR / "method_comparison" / "Figure_3_detection_comparison", MAIN, "Fig5_detection_comparison", caps,
             P.OUT_DIR / "method_comparison" / "Figure_3_caption_draft.txt")
    fig6(reco, f, caps)
    copy_fig(PATHS["reco_pulses_png"].with_suffix(""), APP, "FigA1_all_pulses", caps)
    caps["FigA1_all_pulses"] = (
        "Every pulse (step 08): R_eco(p) with that pulse left out of the fit (blue), Reichstein 2005 (grey), measured "
        "night-time NEE (QC 0, points); shaded = CO₂ missed by Reichstein 2005; grey bands = night; pink = pulse window.")
    pulse_pages(pul, reco, f, night_obs, caps)
    timeseries_by_year(pul, reco, night_obs, f, caps)
    nightly_skill(reco, f, caps)
    copy_fig(P.OUT_DIR / "threshold_sensitivity" / "Figure_B1", APP, "FigB1_threshold_sensitivity", caps,
             P.OUT_DIR / "threshold_sensitivity" / "Figure_B1_caption.txt")
    copy_fig(P.OUT_DIR / "decay_tweaks" / "Figure_S_decay_comparison", APP, "FigS1_decay_comparison", caps,
             P.OUT_DIR / "decay_tweaks" / "Figure_S_decay_comparison_caption.txt")
    text = [f"# Figure captions - {P.SITE_ID}, numbers from this run", ""]
    for k, v in caps.items():
        text += [f"## {k}", v, ""]
    (FIG_DIR / "captions.md").write_text("\n".join(text), encoding="utf-8")
    (FIG_DIR / "captions.json").write_text(json.dumps(caps, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved figures/captions.md")


if __name__ == "__main__":
    main()
