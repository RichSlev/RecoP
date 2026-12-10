"""
14_figures.py - every figure of the paper, its appendix and supplement, from this run. Read-only on the data.

Writes PNG (600 dpi) + PDF, 17 cm wide, to <outputs>/<site>/figures/:
  main/
    Fig1_wet_dry_concept     rain classified into wet and dry periods (schematic)
    Fig2_detection_concept   detection (rain trigger, antecedent dryness, ET confirmation) and partitioning (schematic)
    Fig3_composite           all pulses aligned on rain onset + three single pulses (site_config.FIGURE_PULSES)
    Fig4_light_response      GPP (R_eco(p) - NEE, no light used) vs FLUXNET GPP_DT
  appendix/
    FigA1_method_example     detection and partitioning on one real pulse
    FigA2_timeseries         whole record: rain + deficit, soil water + temperature, nightly NEE vs R_eco(p) by year
    FigA3_model              baseline responses, soil water in windows vs training, g(R) and f(t)
    FigA4_all_pulses         every pulse on one page (from step 08)
    FigA5_nightly_skill      measured vs modelled nightly means, every series on the same nights
    FigB1_threshold_sensitivity   rain trigger 2-10 mm: pulse-model skill, detection, pulse CO2, whole record (step 13)
  supplement/
    FigS1_decay_comparison   (from step 12, FluxPulse only)
    FigS2_pulse_pages.pdf    one page per pulse, day and night, with rain, soil water and the 95% band
  captions.md                every caption with the numbers of this run
  manuscript/                the main-text and appendix figures in manuscript order (01_Fig1 ... 10_FigB1),
                             PNG + PDF, with captions.md (tools/collect_manuscript_figures.py, run at the end)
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
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recop import paths as P  # noqa: E402
from recop import fluxpulse as FP  # noqa: E402
from recop import baseline as M  # noqa: E402
from recop.config import PATHS  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

PULSE_FOR_FIG1 = None        # pulse id for Fig. 1; None = the pulse with most measured night NEE in its first 72 h
COMPOSITE_HOURS = (-24, 168)
COMPOSITE_BIN_H = 3
PPFD_MIN = 10.0
FIG_DIR = P.OUT_DIR / "figures"
MAIN, APP, SUPP = FIG_DIR / "main", FIG_DIR / "appendix", FIG_DIR / "supplement"
FIGURE_PULSES = getattr(P.C, "FIGURE_PULSES", None)   # pulse ids beside the composite; None = automatic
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


def legend_room(ax, room=0.55, **kw):
    """Legend in empty space added above the data, so it never covers it; no ticks inside that space."""
    lo, hi = ax.get_ylim()
    ax.set_yticks([v for v in ax.get_yticks() if lo <= v <= hi])
    ax.set_ylim(lo, hi + room * (hi - lo))
    kw.setdefault("loc", "upper left")
    return ax.legend(**kw)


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
    caps["FigA1_method_example"] = (
        f"Pulse detection and partitioning on pulse {pid} (rain onset {t0:%d %B %Y %H:%M}). (a) Rolling 6-h gauge rain "
        f"against the {cfg.precip_threshold_mm:g} mm trigger. (b) Deficit clock D at the "
        f"{r.antecedent_deficit_percentile:.0f}th percentile of the record (needs ≥ 50th). (c) Daily ET against the "
        f"{cfg.baseline_days:g}-day pre-event baseline (mean ± SD); evidence z = {r.et_evidence_zscore:.2f}, threshold "
        f"{z_thr:.2f} (95th percentile of background days); open bars = days with too little ET data. (d) Reco: "
        "baseline outside the window, the moisture-corrected baseline B_mc (soil water held at its pre-rain value) inside "
        "it, and R_eco(p) = B_mc + g(R)·f(t) with its 95% band; points = measured night-time NEE. Shading = pulse window.")
    return save(fig, APP, "FigA1_method_example")


# ============================================================================ Fig. A2
def fig_timeseries(pul, reco, f, night_obs, caps, folder=None, stem="FigA2_timeseries"):
    folder = folder or APP
    """Step 14's whole-record figure with panel (c) split into one small panel per year."""
    nm = nightly(night_obs)
    nr = nightly(reco.RECO_P.where(reco[M.NIGHT] == 1))
    years = [y for y in range(f.index.min().year, f.index.max().year + 1) if nm.loc[str(y)].notna().any()]
    ncol = 3
    nrow = int(np.ceil(len(years) / ncol))
    fig = plt.figure(figsize=(17 * CM, (8 + 4.2 * nrow) * CM))
    gs = GridSpec(2 + nrow, ncol, figure=fig, height_ratios=[1, 1] + [1.15] * nrow, hspace=0.55, wspace=0.08,
                  bottom=0.06)
    day_rain = f["precip_mm"].resample("D").sum(min_count=1)
    m01 = sys.modules.get("step01_fig") or load_step("step01_fig", "01_detect_pulses.py")
    # (a) rain + deficit clock
    ax = fig.add_subplot(gs[0, :])
    ax.bar(day_rain.index, day_rain.values, width=1, color=C_FP, lw=0)
    ax.set_ylabel("Rain (mm d⁻¹)", color=C_FP)
    df = m01.load_and_resolve_columns(m01.INPUT_FILE)
    df = m01.derive_et_and_mask(df, m01.infer_timestep_minutes(df))
    dfc = pd.Series(m01.build_deficit_clock(df), index=pd.DatetimeIndex(df[m01.TIMESTAMP])).resample("D").last()
    a2 = ax.twinx()
    a2.plot(dfc.index, dfc.values, color=C_BASE, lw=0.8)
    a2.set_ylabel("Deficit D (mm)", color=C_BASE)
    a2.spines["right"].set_visible(True)
    a2.spines["top"].set_visible(False)
    letter(ax, "a")
    top = [ax]
    # (b) soil water + temperature
    ax = fig.add_subplot(gs[1, :], sharex=top[0])
    swc = f[M.SWC3].where(f[M.SWC3 + "_QC"].isin([0, 1])).resample("D").mean()
    ts = f[M.TS3].where(f[M.TS3 + "_QC"].isin([0, 1])).resample("D").mean()
    ax.plot(swc.index, swc.values, color=C_FP, lw=0.8)
    ax.set_ylabel("Soil water (shallow)", color=C_FP)
    a2 = ax.twinx()
    a2.plot(ts.index, ts.values, color=C_STUDY, lw=0.6, alpha=0.8)
    a2.set_ylabel("Soil temp. (°C)", color=C_STUDY)
    a2.spines["right"].set_visible(True)
    a2.spines["top"].set_visible(False)
    letter(ax, "b")
    top.append(ax)
    for a in top:
        for r in pul.itertuples():
            a.axvspan(r.pulse_active_start, r.pulse_active_end, color=C_STUDY, alpha=0.18, lw=0)
    # (c) nightly means, one panel per year
    both = pd.concat([nm, nr]).dropna()
    lo, hi = (np.nanpercentile(both, 0.5), np.nanpercentile(both, 99.8)) if len(both) else (0, 1)
    pad = 0.08 * (hi - lo)
    first = None
    for k, y in enumerate(years):
        ax = fig.add_subplot(gs[2 + k // ncol, k % ncol], sharey=first)
        first = first or ax
        sl = slice(f"{y}-01-01", f"{y}-12-31")
        for r in pul.itertuples():
            if r.pulse_active_start.year == y or r.pulse_active_end.year == y:
                ax.axvspan(r.pulse_active_start, r.pulse_active_end, color=C_STUDY, alpha=0.18, lw=0)
        ax.plot(nm.loc[sl].index, nm.loc[sl].values, ".", ms=1.6, color=INK, label="measured night NEE")
        ax.plot(nr.loc[sl].index, nr.loc[sl].values, color=C_STUDY, lw=0.7, label="R$_{eco}$(p)")
        ax.set_xlim(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"))
        ax.set_ylim(lo - pad, hi + pad)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(labelsize=6.3)
        ax.set_title(str(y), loc="left", fontsize=7)
        if k % ncol:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel(f"Night CO₂\n({UNIT})", fontsize=6.5)
        ax.grid(axis="y", color=GRID, lw=0.4)
        if k == 0:
            letter(ax, "c", x=-0.12, y=1.12)
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=6.5, markerscale=3, bbox_to_anchor=(0.5, 0.025))
    for a in top:
        a.xaxis.set_major_locator(mdates.YearLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, folder, stem)
    caps[stem] = (
        f"Whole record, {f.index.min():%Y}–{f.index.max():%Y}. (a) Daily gauge rain and the antecedent deficit clock D. "
        "(b) Daily mean shallow soil water and soil temperature. (c) Nightly mean measured night-time NEE (QC 0, nights "
        f"with ≥ {M.NIGHT_MIN_OBS} measured half-hours) and nightly mean R_eco(p), one panel per year with measured "
        "nights. Shading: the "
        f"{len(pul)} pulse windows.")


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
    legend_room(ax, fontsize=5.8)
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
    legend_room(ax, fontsize=5.8)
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
            legend_room(ax, fontsize=5.8)
        ax.set(xlabel=xl, ylabel=yl)
        ax.set_title(title, loc="left")
        letter(ax, "ef"[k])
    caps["FigA3_model"] = (
        "The Reco model. (a–c) Baseline Gamma GAM fitted to measured night-time NEE outside pulse windows, each effect "
        "with the other predictors at their training medians; bands = 95% intervals from the GAM posterior. (a) Soil "
        "water response at the 10th, 50th and 90th percentile of soil temperature; (b) 3-day antecedent soil water; "
        "(c) slow reference level s(time). (d) Night-time shallow soil water inside pulse windows vs the baseline "
        "training nights (dashed: training maximum). (e–f) The pulse term of R_eco(p) = B_mc + g(R)·f(t), fitted to "
        f"{int(spec['n'])} measured night half-hours in {int(spec['n_pulses'])} pulses: (e) pulse size g against gauge "
        "rain since onset (monotone increasing; 1 = the average pulse), (f) the added CO₂ of an average pulse against "
        "hours since rain onset (unconstrained); 95% intervals from resampling pulses.")
    return save(fig, APP, "FigA3_model")


# ============================================================================ Fig. 4
def aligned(series: pd.Series, onsets, h0, h1) -> pd.DataFrame:
    rows = []
    for i, t0 in enumerate(onsets):
        w = window(series, t0, h0, h1)
        rows.append(pd.DataFrame({"pulse": i, "h": (w.index - t0) / pd.Timedelta(hours=1), "v": w.values}))
    return pd.concat(rows, ignore_index=True)


def fig_composite(pul, reco, night_obs, caps, picks_wanted=None, folder=None, stem="Fig3_composite"):
    folder = folder or MAIN
    """Step 14's Fig. 4 with the three side pulses chosen by id (falls back to the automatic pick if missing)."""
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
    ax.plot(bm.index, bm.values, color=C_BASE, lw=1.0, ls=(0, (3, 2)), label="moisture corrected B$_{mc}$")
    ax.errorbar(om.index[keep], om[keep], yerr=osem[keep], fmt="o", ms=2.8, color=INK, lw=0.6, capsize=0,
                label=f"measured night NEE, {COMPOSITE_BIN_H}-h bins")
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlim=(h0, h1), xlabel="Hours since rain onset (SOP)", ylabel=f"CO₂ flux ({UNIT})")
    ax.set_xticks(np.arange(0, h1 + 1, 24))
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.legend(loc="upper right", fontsize=6.3)
    letter(ax, "a")

    ids = set(pul.pulse_id.astype(int))
    if picks_wanted and all(p in ids for p in picks_wanted):
        picks = [pul[pul.pulse_id == p].iloc[0] for p in picks_wanted]
        how = "chosen"
    else:
        if picks_wanted:
            missing = [p for p in picks_wanted if p not in ids]
            print(f"  ! FIGURE_PULSES {missing} not in this run ({len(ids)} pulses): automatic pick used")
        peak = {r.pulse_id: window(night_obs, r.onset, 0, 48).max() for r in pul.itertuples()}
        order = pul.assign(pk=pul.pulse_id.map(peak)).dropna(subset=["pk"]).sort_values("pk")
        picks = [order.iloc[-1], order.iloc[len(order) // 2], order.iloc[0]]
        how = "automatic"
    for k, r in enumerate(picks):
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
        a2.set_xticks(np.arange(-2, 8, 2))
        a2.set_title(f"Pulse {int(r.pulse_id)}, {r.onset:%d %b %Y}", loc="left", fontsize=7)
        a2.tick_params(labelsize=6.5)
        if k == 2:
            a2.set_xlabel("Days since rain onset", fontsize=7)
        letter(a2, "bcd"[k], x=-0.08)
    fig.text(0.665, 0.5, f"CO₂ flux ({UNIT})", rotation=90, va="center", ha="center", fontsize=7)
    ids_txt = ", ".join(str(int(r.pulse_id)) for r in picks)
    caps[stem] = (
        f"(a) All {len(pul)} pulses aligned on rain onset: R_eco(p) (mean ± SEM across pulses), the "
        f"moisture-corrected baseline B_mc and measured night-time NEE (QC 0, mean ± SEM of per-pulse "
        f"{COMPOSITE_BIN_H}-h means, bins with ≥ 3 pulses). Mean R_eco(p) peaks at {mm.loc[0:24].max():.2f} {UNIT} "
        f"(+{float(mm.loc[0:24].idxmax()):.1f} h) vs {bm.loc[0:24].mean():.2f} for the counterfactual. (b–d) Pulses "
        f"{ids_txt}: R_eco(p) (solid), B_mc (dashed) and measured night-time NEE (points); shading = pulse window.")
    save(fig, folder, stem)
    return how, ids_txt


# ============================================================================ Fig. 6
def rect_hyp(ppfd, alpha, gmax):
    return alpha * ppfd * gmax / (alpha * ppfd + gmax)


def fig_light_response(reco, f, caps, folder=None, stem="Fig4_light_response"):
    folder = folder or MAIN
    """Step 14's light-response figure: legend below the panels, black bin marker in the legend, short titles."""
    from matplotlib.lines import Line2D
    if not {"PPFD_IN", "GPP_DT_VUT_REF"} <= set(f.columns):
        caps[stem] = "SKIPPED: PPFD_IN or GPP_DT_VUT_REF not in the flux file"
        return None
    d = pd.DataFrame({"ppfd": f.PPFD_IN, "gpp_dt": f.GPP_DT_VUT_REF})
    d["gpp_study"] = reco.RECO_P.reindex(d.index) - reco[M.NEE].reindex(d.index)
    d = d[d.ppfd >= PPFD_MIN].dropna()
    fits = {}
    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 7 * CM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, col, lab, c, let in ((axes[0], "gpp_study", "This study (R$_{eco}$ − NEE)", C_STUDY, "a"),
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
        ax.plot(bx, by, "o", ms=3, color=c, mec="white", mew=0.5)
        xx = np.linspace(0, x.max(), 200)
        ax.plot(xx, rect_hyp(xx, al, gm), color=INK, lw=1.0)
        ax.text(0.02, 0.97, f"α = {al:.4f}\nGPPmax = {gm:.1f}\nR² = {r2:.3f}, RMSE = {rmse:.2f}\nn = {len(y):,}",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
        ax.set_title(lab, loc="left", fontsize=7.5)
        ax.set_xlabel("PPFD (µmol m⁻² s⁻¹)")
        ax.grid(color=GRID, lw=0.4)
        letter(ax, let)
    axes[0].set_ylabel(f"GPP ({UNIT})")
    axes[0].set_ylim(*np.nanpercentile(np.r_[d.gpp_study, d.gpp_dt], [0.5, 99.5]))
    handles = [Line2D([], [], ls="none", marker="o", ms=4, color=INK, mec="white", mew=0.5),
               Line2D([], [], color=INK, lw=1.0),
               Line2D([], [], ls="none", marker=".", ms=5, color=MUTED)]
    fig.legend(handles, ["median per 100 µmol bin", "rectangular-hyperbola fit", "half-hours (random 6000)"],
               loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=6.5)
    pd.DataFrame(fits).T.to_csv(P.OUT_DIR / "tables" / "Table_light_response_fits.csv")
    save(fig, folder, stem)
    s_, g_ = fits["gpp_study"], fits["gpp_dt"]
    caps[stem] = (
        f"Light response of GPP for PPFD ≥ {PPFD_MIN:g} {UNIT} (n = {s_['n']:,} half-hours each). (a) This study: GPP = "
        f"R_eco(p) − NEE, built without light data: α = {s_['alpha']:.4f}, GPPmax = {s_['GPPmax']:.2f}, R² = {s_['R2']:.3f}. "
        f"(b) FLUXNET GPP_DT: α = {g_['alpha']:.4f}, GPPmax = {g_['GPPmax']:.2f}, R² = {g_['R2']:.3f}. Grey = half-hours "
        "(random 6000), points = bin medians, line = rectangular-hyperbola fit.")
    return folder / f"{stem}.png"


# ============================================================================ appendix
def pulse_pages(pul, reco, f, night_obs, caps):
    pdir = SUPP / "pulses"
    pdir.mkdir(parents=True, exist_ok=True)
    with PdfPages(SUPP / "FigS2_pulse_pages.pdf") as pdf:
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
    print(f"Saved supplement/FigS2_pulse_pages.pdf ({len(pul)} pages) + supplement/pulses/*.png")
    caps["FigS2_pulse_pages"] = (
        "One page per pulse. Top: half-hourly gauge rain and shallow soil water. Bottom: R_eco(p) (fitted on all pulses) "
        "with its 95% band (baseline-coefficient posterior × pulse resampling), the baseline outside and the "
        "moisture-corrected baseline B_mc inside the window, Reichstein 2005 (RECO_NT_VUT_REF), and measured night-time "
        "NEE (QC 0; open circles = rain half-hours). Grey "
        "bands = night; shading = pulse window; dashed line = rain onset.")


def nightly_skill(reco, f, caps):
    d = reco.copy()
    if "RECO_NT_VUT_REF" in f:
        d["RECO_NT_VUT_REF"] = f["RECO_NT_VUT_REF"].reindex(d.index)
    series = {"R_eco(p), pulse unseen": "RECO_P_UNSEEN", "R_eco(p), fully out-of-sample": "RECO_P_CV",
              "Reichstein 2005": "RECO_NT_VUT_REF"}
    if P.HAS_FLUXPULSE and P.FLUXPULSE_RECO_CSV.exists():
        d["RECO_pulse"] = FP.read_reco(pd.DatetimeIndex(d.index))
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
    caps["FigA5_nightly_skill"] = (
        f"Measured vs modelled nightly means on the same {len(nm):,} nights (≥ {M.NIGHT_MIN_OBS} measured half-hours, "
        "every series present). Pulse unseen = each pulse predicted by a fit without it; fully out-of-sample = in "
        "addition, the baseline with 10-day blocks left out. Line = 1:1.")
    return save(fig, APP, "FigA5_nightly_skill")


# ============================================================================ Fig. 1 (conceptual)
THRESHOLD = 5.0          # trigger (mm)
MERGE_GAP = 6.0          # dips below the trigger shorter than this stay in one wet period


def storm(t, t0, peak, rise=1.0, decay=3.0):
    """One rain burst: fast rise, slower tail."""
    x = t - t0
    return np.where(x < 0, peak * np.exp(-(x / rise) ** 2), peak * np.exp(-x / decay))


def rain_series():
    t = np.arange(0, 120) + 0.5                     # one bar per time step
    p = (storm(t, 6, 2.7, 0.8, 3) + storm(t, 25, 6.3, 0.4, 4.5) + storm(t, 29, 1.2, 1, 3)
         + storm(t, 35, 7.0, 0.5, 1.6) + storm(t, 38.5, 4.6, 0.5, 1.5)
         + storm(t, 55, 4.6, 0.4, 2.2) + storm(t, 71, 2.2, 0.6, 2) + storm(t, 74, 2.0, 0.5, 2)
         + storm(t, 86, 3.1, 0.4, 3.5)
         + storm(t, 98, 7.4, 0.4, 2.0) + storm(t, 101, 5.0, 0.8, 2.5) + storm(t, 106, 7.2, 0.6, 1.8)
         + storm(t, 109.5, 6.4, 0.6, 1.8) + storm(t, 112.5, 4.0, 0.5, 1.2))
    return t, np.where(p < 0.05, 0.0, p)


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def merge(rr, t, gap):
    out = []
    for a, b in rr:
        if out and t[a] - t[out[-1][1]] < gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def fig_c1(out: Path, stem="Fig1_wet_dry_concept"):
    t, p = rain_series()
    wet = merge(runs(p >= THRESHOLD), t, MERGE_GAP)
    half = 0.5
    x_lo, x_hi = t[0] - half, t[-1] + half

    fig, ax = plt.subplots(figsize=(17 * CM, 7 * CM))
    for a, b in wet:
        ax.fill_between([t[a] - half, t[b] + half], 0, 9.5, color=C_FP, alpha=0.12, lw=0, zorder=0)
        ax.text((t[a] + t[b]) / 2, 9.4, "wet", ha="center", va="top", fontsize=6.5, color=C_FP)
    ax.bar(t, p, width=0.8, color=C_FP, lw=0)
    ax.axhline(THRESHOLD, color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.text(62, THRESHOLD, f"trigger {THRESHOLD:g} mm", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set(xlim=(x_lo, x_hi), ylim=(-2.4, 9.5), ylabel="Rain (mm per time step)")
    ax.spines["bottom"].set_visible(False)
    ax.text(0.5, -0.02, "Time →", transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    ax.set_yticks(np.arange(0, 9, 2))
    ax.spines["left"].set_bounds(0, 9.5)
    ax.set_xticks([])
    ax.axhline(0, color=MUTED, lw=0.5)

    edges = [x_lo] + [x for a, b in wet for x in (t[a] - half, t[b] + half)] + [x_hi]
    for k in range(len(edges) - 1):
        x0, x1 = edges[k], edges[k + 1]
        is_wet = k % 2 == 1
        col = C_FP if is_wet else C_BASE
        ax.annotate("", (x0, -0.8), (x1, -0.8), arrowprops=dict(arrowstyle="<->", color=col, lw=0.8, shrinkA=0, shrinkB=0))
        if not is_wet and x1 - x0 > 4:
            ax.text((x0 + x1) / 2, -1.05, "dry period", ha="center", va="top", fontsize=6.5, color=col)

    save(fig, out, stem)
    cap = ("Conceptual classification of rainfall into wet and dry periods. Periods in which rain reaches the "
           f"trigger ({THRESHOLD:g} mm) are wet periods (blue shading), including the smaller bars between them; the "
           "intervals between wet periods are dry periods, over which antecedent dryness accumulates. This "
           "segmentation gives the event structure used to quantify antecedent conditions and the ecosystem flux "
           "response that follows.")
    return out / f"{stem}.png", cap


# ============================================================================ Fig. 2 (conceptual)
def fig_c2(out: Path, stem="Fig2_detection_concept"):
    fig = plt.figure(figsize=(17 * CM, 17 * CM))
    gs = GridSpec(3, 1, figure=fig, hspace=0.55, height_ratios=[1, 1, 1.15])

    # ---- (a) rain trigger and deficit clock
    ax = fig.add_subplot(gs[0])
    d = np.arange(-60, 40.01, 0.05)                     # days since rain onset
    deficit = np.where(d < 0, 40 + 1.6 * (d + 60), 0.0)
    after = d >= 0
    deficit[after] = 12 + 0.45 * d[after] * (1 - 0.2 * np.exp(-d[after] / 3))
    deficit[after] = np.maximum(deficit[after], 0) + 25 * np.exp(-d[after] / 0.25)   # rapid draw-down by the rain
    thr = 95.0
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax2.axhspan(thr, 170, color=C_STUDY, alpha=0.07, lw=0)
    ax2.axhline(thr, color=C_STUDY, lw=0.7, ls=(0, (4, 3)))
    ax2.text(-59, thr + 3, "dryness threshold: 50th percentile of earlier D", fontsize=6.5, color=C_STUDY, va="bottom")
    ax2.plot(d, deficit, color=C_BASE, lw=1.2)
    ax2.set_ylim(0, 170)
    ax2.set_ylabel("Deficit clock D (mm)", color=C_BASE)
    ax2.tick_params(axis="y", colors=C_BASE)
    ax2.set_yticks([])
    # rain bars on the left axis
    ax.bar([0.5, 1.5], [8.5, 1.8], width=0.9, color=C_FP, lw=0)
    ax.set_ylim(0, 14)
    ax.set_yticks([])
    ax.set_ylabel("Rain", color=C_FP)
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlim=(-60, 40), xlabel="Days since rain onset")
    ax.set_xticks(np.arange(-60, 41, 10))
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.annotate("(1) candidate: rain in 6 h\nreaches the trigger", (0.0, 3.0), xytext=(-30, 3.0), fontsize=6.5,
                color=INK, va="center", ha="left", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6))
    d0 = deficit[np.searchsorted(d, -0.05)]
    ax2.plot(0, d0, "o", ms=4.5, color=C_STUDY, mec="white", mew=0.7, zorder=5)
    ax2.annotate("(2) D at onset is above the threshold\n→ antecedent dryness passes", (0.6, d0), xytext=(6, 152),
                 fontsize=6.5, color=INK, va="center", ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6))
    ax.set_title("Rain trigger and antecedent dryness", loc="left")
    letter(ax, "a")

    # ---- (b) ET confirmation
    ax = fig.add_subplot(gs[1])
    days = np.arange(-14, 15)
    rng = np.random.default_rng(3)
    base_m, base_s = 1.2, 0.15
    et = base_m + rng.normal(0, 0.08, days.size)
    add = {1: 2.3, 2: 1.2, 3: 0.05}
    et = et + np.array([add.get(int(k), 0.0) for k in days])
    ax.axvspan(-14.5, -0.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.text(-14.2, 0.97, "14-day pre-rain baseline", transform=ax.get_xaxis_transform(), va="top", fontsize=6.5,
            color=INK2)
    ax.axvspan(0, 5.5, color=C_STUDY, alpha=0.12, lw=0, zorder=0)
    ax.text(0.2, 0.97, "ET evidence: days 1–5", transform=ax.get_xaxis_transform(), va="top", fontsize=6.5,
            color=C_STUDY)
    ax.axhline(base_m, color=INK2, lw=0.8)
    ax.axhspan(base_m - base_s, base_m + base_s, color=MUTED, alpha=0.15, lw=0)
    ax.text(14.4, base_m + base_s + 0.05, "baseline mean ± SD", ha="right", va="bottom", fontsize=6.5, color=INK2)
    ax.bar(days, et, width=0.75, color=C_BASE, lw=0)
    pk = int(np.argmax(et))
    ax.bar(days[pk], et[pk], width=0.75, color=C_STUDY, lw=0)
    ax.annotate("(3) peak ET z above the 95th percentile\nof the null → pulse confirmed",
                (days[pk], et[pk] * 1.02), xytext=(0.3, et[pk] * 1.38), fontsize=6.5, color=INK, va="center",
                ha="left", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6))
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.axvline(3.5, ymax=0.6, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.text(3.7, 0.42, "EOP: end of first day\nafter the peak with z < 1", transform=ax.get_xaxis_transform(),
            fontsize=6.5, va="center")
    ax.set(xlim=(-14.5, 14.5), ylim=(0, et.max() * 1.75), xlabel="Days since rain onset", ylabel="Daily ET")
    ax.set_yticks([])
    ax.set_title("ET confirmation", loc="left")
    letter(ax, "b")
    # inset: background null
    ins = ax.inset_axes([0.05, 0.42, 0.22, 0.3])
    z = np.linspace(-3, 9, 300)
    dens = np.exp(-0.5 * (z / 1.2) ** 2)
    q95 = 1.645 * 1.2
    ins.fill_between(z, 0, dens, color=MUTED, alpha=0.35, lw=0)
    ins.plot(z, dens, color=INK2, lw=0.8)
    ins.axvline(q95, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ins.axvline(7.0, color=C_STUDY, lw=1.1)
    ins.text(q95 - 0.2, 1.08, "95th pct", ha="right", fontsize=5.5, color=INK2)
    ins.text(7.2, 1.08, "event z", ha="left", fontsize=5.5, color=C_STUDY)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_ylim(0, 1.3)
    ins.spines["left"].set_visible(False)
    ins.patch.set_alpha(0)
    ins.set_title("background null (random dates)", fontsize=5.8, color=INK2, pad=7)

    # ---- (c) R_eco(p) in the pulse window (days; smooth, no diel cycle: a schematic)
    ax = fig.add_subplot(gs[2])
    t = np.linspace(-1, 4.5, 1101)                    # days since rain onset (SOP)
    eop = 3.5                                         # matches the EOP line in (b)
    b_mc = np.full_like(t, 1.0)                       # baseline with soil water held at its pre-rain level
    b_after = 1.3                                    # baseline B after the window (soil still moist)
    pulse = np.where(t >= 0, (b_after - 1.0) + 4.0 * np.exp(-t / 0.45), 0.0)   # flush decays to B's level, above B_mc
    w = np.clip(eop - t, 0, 1)                        # 1 until 24 h before EOP, then hands over to B
    reco_in = w * (b_mc + pulse) + (1 - w) * b_after
    inwin = (t >= 0) & (t <= eop)
    ax.axvspan(0, eop, color=C_STUDY, alpha=0.08, lw=0, zorder=0)
    ax.fill_between(t[inwin], b_mc[inwin], reco_in[inwin], color=C_STUDY, alpha=0.25, lw=0,
                    label="pulse CO$_2$")
    ax.plot([t[0], 0], [1.0, 1.0], color=C_BASE, lw=0.9, label="baseline B")
    ax.plot([eop, t[-1]], [b_after, b_after], color=C_BASE, lw=0.9)
    ax.plot(t[inwin], b_mc[inwin], color=C_BASE, lw=0.9, ls=(0, (3, 2)),
            label="moisture corrected B$_{mc}$")
    ax.plot(np.r_[0, t[inwin]], np.r_[1.0, reco_in[inwin]], color=C_STUDY, lw=1.4,
            label="R$_{eco}$(p) = B$_{mc}$ + g(R) · f(t)")
    for x, lab, ha in ((0, " SOP (rain onset)", "left"), (eop, "EOP ", "right")):
        ax.axvline(x, color=INK, lw=0.6, ls=(0, (2, 2)))
        ax.text(x, 0.97, lab, transform=ax.get_xaxis_transform(), ha=ha, va="top", fontsize=6.5)
    ax.text(eop / 2 + 0.25, 0.80, "pulse window: pulse term", transform=ax.get_xaxis_transform(), ha="center",
            fontsize=6.5, color=C_STUDY, fontstyle="italic")
    for x in (-0.5, 4.0):
        ax.text(x, 0.80, "baseline B", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5,
                color=INK2, fontstyle="italic")
    ax.set(xlim=(t[0], t[-1]), ylim=(0, 6.6), xlabel="Days since rain onset",
           ylabel="R$_{eco}$ (µmol m$^{-2}$ s$^{-1}$)")
    ax.set_xticks(np.arange(-1, 5, 1))
    ax.set_yticks([])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5)
    ax.set_title("Partitioning inside the pulse window", loc="left")
    letter(ax, "c")
    cap = ("Pulse detection and partitioning (schematic). (a) A candidate event starts when gauge rain in 6 h reaches "
           "the 5 mm trigger (1); it passes the antecedent-dryness test when the deficit clock D (Eq. 1) at rain onset "
           "is at or above the 50th percentile of its earlier values (2). (b) Daily ET on days 1–5 after rain is "
           "standardised against the 14 days before; the event is confirmed when the largest z-score exceeds the 95th "
           "percentile of an empirical null built from random background dates (3). Detection uses rain and ET only. "
           "(c) Outside pulse windows respiration is the baseline model B (soil temperature × soil water, antecedent soil "
           "water and a slow time term). From rain onset (SOP) to EOP it is the moisture-corrected baseline B_mc (B with "
           "soil water held at its pre-rain level) plus the pulse term g(R)·f(t); shading is the pulse CO₂ added by "
           "rewetting. Over the last 24 h before EOP the model hands over to B, which then uses the measured soil water.")
    return save(fig, out, stem), cap


def fig_threshold_sensitivity(caps, folder=None, stem="FigB1_threshold_sensitivity", used=5.0):
    folder = folder or APP
    run_dir = P.OUT_DIR
    """Appendix: how the rain trigger changes detection and the pulse model (from step 13's outputs)."""
    f = run_dir / "threshold_sensitivity" / "sensitivity_summary.csv"
    if not f.exists():
        print(f"  ! {f} not found: threshold sensitivity figure skipped (run step 13 first)")
        return None
    s = pd.read_csv(f).sort_values("threshold_mm")
    x = s.threshold_mm.to_numpy(float)
    best = float(s.loc[s.pulse_lopo_R2.idxmax(), "threshold_mm"])
    fig, axs = plt.subplots(2, 2, figsize=(17 * CM, 11 * CM), gridspec_kw={"hspace": 0.55, "wspace": 0.3})
    (a, b), (c, d) = axs

    def mark(ax):
        ax.axvspan(used - 0.35, used + 0.35, color=C_STUDY, alpha=0.10, lw=0, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x])
        ax.set_xlim(x.min() - 0.8, x.max() + 0.8)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)

    # (a) the pulse model: skill on pulses it was fitted to and on pulses left out
    a.plot(x, s.pulse_R2, "o-", color=C_STUDY, lw=1.2, ms=4, label="fitted pulses (in-sample)")
    a.plot(x, s.pulse_lopo_R2, "o--", color=C_STUDY, lw=1.2, ms=4, mfc="white", label="pulse left out of the fit")
    bi = s.pulse_lopo_R2.idxmax()
    a.plot(best, s.loc[bi, "pulse_lopo_R2"], "o", ms=9, mfc="none", mec=INK, mew=0.8, ls="none",
           label="best on left-out pulses")
    a.set(ylabel="Pulse model R² (half-hourly)")
    a.set_title("Pulse model skill", loc="left")
    lo_, hi_ = a.get_ylim()
    a.set_yticks([v for v in a.get_yticks() if lo_ <= v <= hi_])     # no ticks in the legend headroom
    a.set_ylim(lo_, hi_ + 0.65 * (hi_ - lo_))
    a.legend(loc="upper left", fontsize=6.3)
    letter(a, "a")
    # (b) detection
    b.plot(x, s.candidates, "o-", color=MUTED, lw=1.0, ms=3.5, label="rain events")
    b.plot(x, s.pass_dryness, "s-", color=C_BASE, lw=1.0, ms=3.5, label="pass dryness test")
    b.plot(x, s.pulses, "^-", color=C_STUDY, lw=1.2, ms=4.5, label="confirmed pulses")
    for xi, n in zip(x, s.pulses):
        b.annotate(f"{int(n)}", (xi, n), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.3,
                   color=C_STUDY)
    b.set(ylabel="Number")
    b.set_title("Detection", loc="left")
    lo_, hi_ = b.get_ylim()
    b.set_yticks([v for v in b.get_yticks() if lo_ <= v <= hi_])     # no ticks in the legend headroom
    b.set_ylim(lo_, hi_ + 0.45 * (hi_ - lo_))
    b.legend(loc="upper right", fontsize=6.3)
    letter(b, "b")
    # (c) pulse CO2
    c.plot(x, s.pulse_CO2_gC_m2, "o-", color=C_STUDY, lw=1.2, ms=4)
    c.set(ylabel="Pulse CO$_2$ above B$_{mc}$ (g C m$^{-2}$)", xlabel="Rain trigger (mm in 6 h)")
    c.set_title("Pulse CO$_2$, all pulses", loc="left")
    letter(c, "c")
    # (d) whole record
    d.plot(x, s.wr_nightly_R2_unseen, "o-", color=C_STUDY, lw=1.2, ms=4, label="R$_{eco}$(p), pulse left out")
    if "wr_nightly_R2_reco_nt" in s:
        d.plot(x, s.wr_nightly_R2_reco_nt, "o-", color=C_BASE, lw=1.0, ms=3.5, label="Reichstein 2005")
    d.set(ylabel="Whole record R² (nightly means)", xlabel="Rain trigger (mm in 6 h)", ylim=(0, 1))
    d.set_title("Whole record", loc="left")
    d.legend(loc="best", fontsize=6.3)
    letter(d, "d")
    for ax in (a, b, c, d):
        mark(ax)
    d.text(used, 0.97, f"{used:g} mm\n(used)", transform=d.get_xaxis_transform(), ha="center", va="top",
           fontsize=6.3, color=C_STUDY)
    save(fig, folder, stem)
    r = s.set_index("threshold_mm")
    others = ", ".join(f"{v:g} mm {r.loc[v, 'pulse_lopo_R2']:.2f}" for v in x if v != used)
    caps[stem] = (
        f"Sensitivity to the rain trigger (pipeline rerun at {', '.join(f'{v:g}' for v in x)} mm in 6 h; shading = "
        f"{used:g} mm, used in the paper). (a) Half-hourly R² of the pulse model inside pulse windows, on the pulses "
        f"it was fitted to and with each pulse left out; on left-out pulses it is highest at {best:g} mm "
        f"({r.loc[best, 'pulse_lopo_R2']:.2f}; {others}). (b) Rain events, events passing the dryness test and "
        f"confirmed pulses. (c) Pulse CO₂ above the moisture-corrected baseline B_mc, summed over all pulses. "
        f"(d) Whole-record R² of nightly means for R_eco(p) (pulse left out) and Reichstein 2005.")
    return folder / f"{stem}.png"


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
    for d in (MAIN, APP, SUPP, P.OUT_DIR / "tables"):
        d.mkdir(parents=True, exist_ok=True)
    pul, reco, f, night_obs, base, spec, curves = load_all()
    caps: dict[str, str] = {}
    # main text
    _, caps["Fig1_wet_dry_concept"] = fig_c1(MAIN)
    _, caps["Fig2_detection_concept"] = fig_c2(MAIN)
    fig_composite(pul, reco, night_obs, caps, FIGURE_PULSES)
    fig_light_response(reco, f, caps)
    # appendix
    fig1(pul, reco, night_obs, caps)
    fig_timeseries(pul, reco, f, night_obs, caps)
    fig3(reco, base, spec, curves, caps)
    copy_fig(PATHS["reco_pulses_png"].with_suffix(""), APP, "FigA4_all_pulses", caps)
    caps["FigA4_all_pulses"] = (
        "Every pulse (step 08): R_eco(p) with that pulse left out of the fit, Reichstein 2005 and measured night-time "
        "NEE (QC 0, points); shading between R_eco(p) and Reichstein 2005 = respiration missed by Reichstein 2005; grey "
        "bands = night; pink = pulse window (dashed lines: SOP and EOP); title = pulse, rain onset and missed CO2.")
    nightly_skill(reco, f, caps)
    if fig_threshold_sensitivity(caps) is None:
        caps["FigB1_threshold_sensitivity"] = "NOT MADE (step 13 was skipped)"
    # supplement
    copy_fig(P.OUT_DIR / "decay_tweaks" / "Figure_S_decay_comparison", SUPP, "FigS1_decay_comparison", caps,
             P.OUT_DIR / "decay_tweaks" / "Figure_S_decay_comparison_caption.txt")
    pulse_pages(pul, reco, f, night_obs, caps)
    order = ["Fig1_wet_dry_concept", "Fig2_detection_concept", "Fig3_composite", "Fig4_light_response",
             "FigA1_method_example", "FigA2_timeseries", "FigA3_model", "FigA4_all_pulses", "FigA5_nightly_skill",
             "FigB1_threshold_sensitivity", "FigS1_decay_comparison", "FigS2_pulse_pages"]
    caps = {k: caps[k] for k in order if k in caps} | {k: v for k, v in caps.items() if k not in order}
    text = [f"# Figure captions - {P.SITE_ID}, numbers from this run", ""]
    for k, v in caps.items():
        text += [f"## {k}", v, ""]
    (FIG_DIR / "captions.md").write_text("\n".join(text), encoding="utf-8")
    (FIG_DIR / "captions.json").write_text(json.dumps(caps, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Saved figures/captions.md")
    collect_manuscript_figures()


def collect_manuscript_figures() -> None:
    """Copy the main-text and appendix figures, in manuscript order, with their captions, to
    figures/manuscript/ (tools/collect_manuscript_figures.py). A missing figure is reported, not fatal."""
    tool = HERE.parent / "tools" / "collect_manuscript_figures.py"
    spec = importlib.util.spec_from_file_location("collect_manuscript_figures", tool)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print()
    mod.main(run_arg=str(P.OUT_DIR))


if __name__ == "__main__":
    main()
