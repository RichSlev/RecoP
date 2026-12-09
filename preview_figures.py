r"""
preview_figures.py - preview the proposed figure layout from your last RecoP run, without changing the repo.

Put this file in the RecoP folder (next to run_all.py) and run it with the same environment as the run you want:

    python preview_figures.py
    RECOP_OUT=~/ILRI/Partitioning/Kapiti-Reco/outputs_recop_v1 python preview_figures.py      (Mac/Linux)
    $env:RECOP_OUT = "$HOME\ILRI\Partitioning\Kapiti-Reco\outputs_recop_v1"; python preview_figures.py   (Windows PowerShell)

Writes to <run outputs>/<site>/figures_preview/ only (or --out <folder>):
  main/      Fig1_wet_dry_concept      rain bars split into wet and dry periods (schematic)
             Fig2_detection_concept    detection (rain, dryness, ET) and partitioning (schematic)
             Fig3_composite            all pulses aligned on rain onset + pulses 1, 5, 13 (--pulses to change)
             Fig4_light_response       = current Fig. 6, unchanged
  appendix/  FigA1_method_example      = current Fig. 1 (detection on one real pulse)
             FigA2_timeseries          = current Fig. 2, panel (c) split by year
             FigA3_model               = current Fig. 3
             FigA4_threshold_sensitivity   rain trigger 2-10 mm: pulse-model skill, detection, pulse CO2, whole record
             FigA5_all_pulses          every pulse on one page (step 08's drawing, without FluxPulse)
  captions_preview.md
  index.html                every figure with its caption on one page (opened automatically on Windows)
The current Fig. 5 (detection comparison with FluxPulse) is left out. Nothing is re-fitted: every figure is drawn
from the run's existing outputs. Ends with PASS/FAIL lines.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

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


def letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=8.5, ha="right", va="bottom")


def save(fig, folder: Path, stem: str):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {stem}")
    return folder / f"{stem}.png"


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


# ============================================================================ Fig. C2
def fig_c2(out: Path, stem="FigC2_detection_concept"):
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



# ============================================================================ preview of the new figure set
# Reads the outputs of your last RecoP run and writes the proposed figures to a separate folder. The repo and the
# existing outputs are not changed: step 14 is imported read-only, and anything it would write goes to the preview
# folder instead.

FIG3_PULSES = (1, 5, 13)          # pulses shown beside the composite (Fig. 3, b-d)


def find_repo(arg: str | None) -> Path:
    for c in ([Path(arg)] if arg else []) + [Path(__file__).resolve().parent, Path.cwd()]:
        if (c / "recop" / "__init__.py").exists() and (c / "steps" / "14_figures.py").exists():
            return c.resolve()
    raise SystemExit("Cannot find the RecoP repo. Put this file in the RecoP folder (next to run_all.py) or pass "
                     "--repo <path to RecoP>.")


def load_step14(repo: Path):
    import importlib.util
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location("step14_preview", repo / "steps" / "14_figures.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["step14_preview"] = mod
    spec.loader.exec_module(mod)          # defines functions only; main() is not run
    return mod


def composite_fixed(S, pul, reco, night_obs, caps, picks_wanted, folder):
    """Step 14's Fig. 4 with the three side pulses chosen by id (falls back to the automatic pick if missing)."""
    import pandas as pd
    h0, h1 = S.COMPOSITE_HOURS
    starts = list(pul.pulse_active_start)
    mod = S.aligned(reco.RECO_P, starts, h0, h1)
    dry = S.aligned(reco.RECO_NO_PULSE, starts, h0, h1)
    obs = S.aligned(night_obs, starts, h0, h1)
    obs["bin"] = np.floor(obs.h / S.COMPOSITE_BIN_H) * S.COMPOSITE_BIN_H + S.COMPOSITE_BIN_H / 2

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
                label=f"measured night NEE, {S.COMPOSITE_BIN_H}-h bins")
    ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set(xlim=(h0, h1), xlabel="Hours since rain onset (SOP)", ylabel=f"CO₂ flux ({UNIT})")
    ax.set_xticks(np.arange(0, h1 + 1, 24))
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.legend(loc="upper right", fontsize=6.3)
    letter(ax, "a")

    ids = set(pul.pulse_id.astype(int))
    if all(p in ids for p in picks_wanted):
        picks = [pul[pul.pulse_id == p].iloc[0] for p in picks_wanted]
        how = "chosen"
    else:
        missing = [p for p in picks_wanted if p not in ids]
        print(f"  ! pulses {missing} not in this run ({len(ids)} pulses): using the automatic pick instead")
        peak = {r.pulse_id: S.window(night_obs, r.onset, 0, 48).max() for r in pul.itertuples()}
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
    caps["Fig3_composite"] = (
        f"(a) All {len(pul)} pulses aligned on rain onset: R_eco(p) (mean ± SEM across pulses), the "
        f"moisture-corrected baseline B_mc and measured night-time NEE (QC 0, mean ± SEM of per-pulse "
        f"{S.COMPOSITE_BIN_H}-h means, bins with ≥ 3 pulses). Mean R_eco(p) peaks at {mm.loc[0:24].max():.2f} {UNIT} "
        f"(+{float(mm.loc[0:24].idxmax()):.1f} h) vs {bm.loc[0:24].mean():.2f} for the counterfactual. (b–d) Pulses "
        f"{ids_txt}: R_eco(p) (solid), B_mc (dashed) and measured night-time NEE (points); shading = pulse window.")
    save(fig, folder, "Fig3_composite")
    return how, ids_txt


def threshold_sensitivity(run_dir: Path, folder: Path, caps: dict, stem="FigA4_threshold_sensitivity", used=5.0):
    """Appendix: how the rain trigger changes detection and the pulse model (from step 13's outputs)."""
    import pandas as pd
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


def timeseries_yearly(S, pul, reco, f, night_obs, caps, folder, stem="FigA2_timeseries"):
    """Step 14's whole-record figure with panel (c) split into one small panel per year."""
    import pandas as pd
    M = S.M
    nm = S.nightly(night_obs)
    nr = S.nightly(reco.RECO_P.where(reco[M.NIGHT] == 1))
    years = [y for y in range(f.index.min().year, f.index.max().year + 1) if nm.loc[str(y)].notna().any()]
    ncol = 3
    nrow = int(np.ceil(len(years) / ncol))
    fig = plt.figure(figsize=(17 * CM, (8 + 4.2 * nrow) * CM))
    gs = GridSpec(2 + nrow, ncol, figure=fig, height_ratios=[1, 1] + [1.15] * nrow, hspace=0.55, wspace=0.08,
                  bottom=0.06)
    day_rain = f["precip_mm"].resample("D").sum(min_count=1)
    m01 = sys.modules.get("step01_fig") or S.load_step("step01_fig", "01_detect_pulses.py")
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
    import matplotlib.dates as mdates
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


def model_with_clear_legends(S, reco, base, spec, curves, caps):
    """Step 14's model figure, with headroom at the top of each legend panel so legends never cover data."""
    import matplotlib.axes
    orig = matplotlib.axes.Axes.legend

    def legend_with_room(ax, *args, **kw):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.55 * (hi - lo))
        kw["loc"] = "upper left"
        return orig(ax, *args, **kw)

    matplotlib.axes.Axes.legend = legend_with_room
    try:
        S.fig3(reco, base, spec, curves, caps)
    finally:
        matplotlib.axes.Axes.legend = orig


def all_pulses(S14, folder: Path, caps: dict, stem="FigA5_all_pulses"):
    """Every pulse on one page, drawn with step 08's own plotting code but without FluxPulse."""
    m08 = S14.load_step("step08_preview", "08_pulse_figures.py")
    m08.SHOW_FLUXPULSE = False
    with matplotlib.rc_context():
        r, pul = m08.load()
        n = len(pul)
        if n == 0:
            print("  ! no pulses: all-pulses figure skipped")
            return None
        ncol = min(m08.GRID_COLS, n)
        nrow = int(np.ceil(n / ncol))
        m08.S.apply_style(0.8)
        fig, axs = plt.subplots(nrow, ncol, figsize=(17 * CM, 4.0 * nrow * CM + 1.0), squeeze=False)
        for ax, p in zip(axs.ravel(), pul.itertuples()):
            m08.draw(None, ax, r, p, compact=True)
            lo, hi = ax.get_xlim()
            days = np.arange(np.ceil(lo / 24), np.floor(hi / 24) + 1)
            days = days[days % 2 == 0]
            ax.set_xticks(days * 24)
            ax.set_xticklabels([f"{int(k)}".replace("-", "−") for k in days])
        for ax in axs.ravel()[n:]:
            ax.axis("off")
        fig.supylabel("CO$_2$ flux (µmol m$^{-2}$ s$^{-1}$)", fontsize=7)
        fig.supxlabel("Days since rain onset (0 = SOP)", fontsize=7, y=0.045)
        hs, ls = m08.legend_items(r, band=False)
        fig.legend(hs, ls, loc="lower center", ncol=len(ls), fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save(fig, folder, stem)
    caps[stem] = ("Every pulse: R_eco(p) with that pulse left out of the fit, Reichstein 2005 and measured night-time "
                  "NEE (QC 0, points); shading between R_eco(p) and Reichstein 2005 = respiration missed by Reichstein "
                  "2005; grey bands = night; pink = pulse window (dashed lines: SOP and EOP); title = pulse, rain onset "
                  "and missed CO2 (g C m-2).")
    return folder / f"{stem}.png"

def light_response(S, reco, f, caps, folder, stem="Fig4_light_response"):
    """Step 14's light-response figure: legend below the panels, black bin marker in the legend, short titles."""
    from scipy.optimize import curve_fit
    from matplotlib.lines import Line2D
    M = S.M
    if not {"PPFD_IN", "GPP_DT_VUT_REF"} <= set(f.columns):
        print("  ! PPFD_IN or GPP_DT_VUT_REF not in the flux file: light-response figure skipped")
        return None
    import pandas as pd
    d = pd.DataFrame({"ppfd": f.PPFD_IN, "gpp_dt": f.GPP_DT_VUT_REF})
    d["gpp_study"] = reco.RECO_P.reindex(d.index) - reco[M.NEE].reindex(d.index)
    d = d[d.ppfd >= S.PPFD_MIN].dropna()
    fits = {}
    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 7 * CM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, col, lab, c, let in ((axes[0], "gpp_study", "This study (R$_{eco}$ − NEE)", C_STUDY, "a"),
                                 (axes[1], "gpp_dt", "FLUXNET GPP_DT (Lasslop et al., 2010)", C_FP, "b")):
        x, y = d.ppfd.to_numpy(), d[col].to_numpy()
        (al, gm), _ = curve_fit(S.rect_hyp, x, y, p0=(0.02, 20), bounds=([1e-5, 0.1], [1, 200]), maxfev=20000)
        pred = S.rect_hyp(x, al, gm)
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rmse = float(np.sqrt(((y - pred) ** 2).mean()))
        fits[col] = {"alpha": al, "GPPmax": gm, "R2": r2, "RMSE": rmse, "n": len(y)}
        sub = np.random.default_rng(0).choice(len(x), size=min(6000, len(x)), replace=False)
        ax.plot(x[sub], y[sub], ".", ms=1.2, color=MUTED, alpha=0.35, rasterized=True)
        bins = np.arange(S.PPFD_MIN, np.nanpercentile(x, 99.5) + 100, 100)
        idx = np.digitize(x, bins)
        bx = [x[idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 30]
        by = [np.median(y[idx == i]) for i in range(1, len(bins)) if (idx == i).sum() > 30]
        ax.plot(bx, by, "o", ms=3, color=c, mec="white", mew=0.5)
        xx = np.linspace(0, x.max(), 200)
        ax.plot(xx, S.rect_hyp(xx, al, gm), color=INK, lw=1.0)
        ax.text(0.98, 0.04, f"α = {al:.4f}\nGPPmax = {gm:.1f}\nR² = {r2:.3f}, RMSE = {rmse:.2f}\nn = {len(y):,}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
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
    save(fig, folder, stem)
    s_, g_ = fits["gpp_study"], fits["gpp_dt"]
    caps[stem] = (
        f"Light response of GPP for PPFD ≥ {S.PPFD_MIN:g} {UNIT} (n = {s_['n']:,} half-hours each). (a) This study: GPP = "
        f"R_eco(p) − NEE, built without light data: α = {s_['alpha']:.4f}, GPPmax = {s_['GPPmax']:.2f}, R² = {s_['R2']:.3f}. "
        f"(b) FLUXNET GPP_DT: α = {g_['alpha']:.4f}, GPPmax = {g_['GPPmax']:.2f}, R² = {g_['R2']:.3f}. Grey = half-hours "
        "(random 6000), points = bin medians, line = rectangular-hyperbola fit.")
    return folder / f"{stem}.png"


def run_preview(repo_arg=None, out_arg=None, pulses=FIG3_PULSES):
    import shutil
    repo = find_repo(repo_arg)
    S = load_step14(repo)
    P = S.P
    run_dir = P.OUT_DIR
    if not (run_dir / "reco_p.csv").exists():
        raise SystemExit(f"No RecoP outputs in {run_dir}. Set RECOP_OUT (and RECOP_SITE_CONFIG / RECOP_DATA_ROOT if "
                         "you use them) as for the run you want to preview, e.g. RECOP_OUT=.../outputs_recop_v1")
    out = Path(out_arg) if out_arg else run_dir / "figures_preview"
    main_dir, app_dir, scratch = out / "main", out / "appendix", out / "_scratch"
    for d in (main_dir, app_dir, scratch / "tables"):
        d.mkdir(parents=True, exist_ok=True)
    print(f"repo     {repo}\nrun      {run_dir}\npreview  {out}\n")

    # anything step 14 would write goes to the scratch folder, never the run's figures/ or tables/
    S.MAIN = S.APP = S.FIG_DIR = scratch
    real_out = P.OUT_DIR

    pul, reco, f, night_obs, base, spec, curves = S.load_all()
    caps: dict[str, str] = {}
    # main text
    _, caps["Fig1_wet_dry_concept"] = fig_c1(main_dir, stem="Fig1_wet_dry_concept")
    _, caps["Fig2_detection_concept"] = fig_c2(main_dir, stem="Fig2_detection_concept")
    how, ids_txt = composite_fixed(S, pul, reco, night_obs, caps, pulses, main_dir)
    light_response(S, reco, f, caps, main_dir)
    # appendix: the current Fig. 1-3, unchanged except for their names
    S.fig1(pul, reco, night_obs, caps)
    timeseries_yearly(S, pul, reco, f, night_obs, caps, app_dir)
    model_with_clear_legends(S, reco, base, spec, curves, caps)
    has_sens = threshold_sensitivity(run_dir, app_dir, caps) is not None
    has_all = all_pulses(S, app_dir, caps) is not None

    renames = {"Fig1_method": (app_dir, "FigA1_method_example"),
               "Fig3_model": (app_dir, "FigA3_model")}
    for old, (folder, new) in renames.items():
        for ext in ("png", "pdf"):
            src = scratch / f"{old}.{ext}"
            if src.exists():
                shutil.move(str(src), str(folder / f"{new}.{ext}"))
        if old in caps:
            caps[new] = caps.pop(old)
    shutil.rmtree(scratch, ignore_errors=True)
    for k in ("Fig1_wet_dry_concept", "Fig2_detection_concept"):
        caps[k] = caps.pop(k)

    order = ["Fig1_wet_dry_concept", "Fig2_detection_concept", "Fig3_composite", "Fig4_light_response",
             "FigA1_method_example", "FigA2_timeseries", "FigA3_model", "FigA4_threshold_sensitivity",
             "FigA5_all_pulses"]
    text = [f"# Figure preview - {P.SITE_ID}", "",
            "Proposed layout. Main: Fig. 1-4. Appendix: the current Fig. 1-3 as A1-A3 (the other appendix figures "
            "would be renumbered after these). The current Fig. 5 (detection comparison) is dropped.",
            f"Fig. 3 side pulses: {ids_txt} ({how}).", ""]
    for k in order:
        if k in caps:
            text += [f"## {k}", caps[k], ""]
    (out / "captions_preview.md").write_text("\n".join(text), encoding="utf-8")

    made = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.png"))
    print("\nWritten:")
    for m in made:
        print(f"  {m}")
    expected = {"main/Fig1_wet_dry_concept.png", "main/Fig2_detection_concept.png", "main/Fig3_composite.png",
                "main/Fig4_light_response.png", "appendix/FigA1_method_example.png", "appendix/FigA2_timeseries.png",
                "appendix/FigA3_model.png"} | ({"appendix/FigA4_threshold_sensitivity.png"} if has_sens else set()) \
        | ({"appendix/FigA5_all_pulses.png"} if has_all else set())
    missing = expected - set(made)
    untouched = not (run_dir / "figures" / "main" / "Fig1_wet_dry_concept.png").exists()
    print(f"\n{'PASS' if not missing else 'FAIL'}  all {len(expected)} figures written" + (f" (missing: {sorted(missing)})" if missing else ""))
    print(f"{'PASS' if untouched else 'FAIL'}  run's own figures/ folder not written to")
    import html
    rows = [f"<h1>Figure preview - {html.escape(P.SITE_ID)}</h1>", "<h2>Main text</h2>"]
    for k in order:
        if k.startswith("FigA") and "<h2>Appendix</h2>" not in rows:
            rows.append("<h2>Appendix</h2>")
        sub = "appendix" if k.startswith("FigA") else "main"
        if (out / sub / f"{k}.png").exists():
            rows += [f"<h3>{html.escape(k)}</h3>", f'<img src="{sub}/{k}.png">',
                     f"<p>{html.escape(caps.get(k, ''))}</p>"]
    page = ("<!DOCTYPE html><meta charset='utf-8'><title>Figure preview</title><style>body{font-family:Arial,"
            "sans-serif;max-width:1100px;margin:24px auto;color:#1f1f1f}img{width:100%;border:1px solid #e3e3e3}"
            "p{font-size:14px;color:#5f6368}</style>" + "\n".join(rows))
    index = out / "index.html"
    index.write_text(page, encoding="utf-8")
    print(f"\nAll figures on one page: {index}")
    if sys.platform.startswith("win"):
        import os
        os.startfile(index)
    return 0 if not missing and untouched else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Preview the proposed figure layout from your last RecoP run.")
    ap.add_argument("--repo", help="path to the RecoP folder (default: this file's folder, then the current folder)")
    ap.add_argument("--out", help="preview folder (default: <run outputs>/figures_preview)")
    ap.add_argument("--pulses", type=int, nargs=3, default=FIG3_PULSES, help="pulse ids beside the composite")
    a = ap.parse_args()
    sys.exit(run_preview(a.repo, a.out, tuple(a.pulses)))
