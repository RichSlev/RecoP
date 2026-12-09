"""
08_pulse_figures.py - pipeline step 8: one figure for EVERY pulse, R_eco(p) against Reichstein 2005.

Each figure covers SOP - PRE_H to EOP + POST_H:
  top          gauge rain per half-hour (mm)
  main         R_eco, Reichstein 2005 (RECO_NT_VUT_REF), the whole span
               R_eco pulse (RECO_P_UNSEEN: this pulse predicted by a fit WITHOUT it), SOP -> EOP, day and night
               measured night-time NEE (QC 0) as dots
               shaded: R_eco(p) above Reichstein 2005 = "missed by Reichstein 2005" (its total in the title)
               grey bands: night; pink: the pulse window
               optional: moisture corrected B_mc (SHOW_BASELINE), FluxPulse (SHOW_FLUXPULSE), 95% band
Daytime R_eco(p) is the night-trained pulse term carried through the day (step 05); the dots are night only.

Writes <outputs>/<site>/pulse_figures/:
  pulse_XX.png        one per pulse (300 dpi)
  all_pulses.png/.pdf every pulse on one page (small multiples)  -> appendix Fig. A1 (step 14)
  pulse_pages.pdf     one page per pulse
  pulse_figures.csv   per pulse: SOP, EOP, rain, missed CO2 (g C m-2)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import baseline as M  # noqa: E402
from recop import paths as P  # noqa: E402
from recop import style as S  # noqa: E402
from recop.config import GAUGE_SOURCE_CSV, PATHS, banner  # noqa: E402
from recop.skill import fluxpulse_series  # noqa: E402

PRE_H, POST_H = 24, 12          # hours shown before SOP and after EOP
SHOW_BASELINE = False           # dashed moisture corrected B_mc
SHOW_BAND = True                # 95% band of R_eco(p) (if step 05 made it)
SHOW_FLUXPULSE = False          # True = also draw FluxPulse (needs site_config.COMPARE_NGUYEN = True)
GRID_COLS = 4


def load():
    r = pd.read_csv(PATHS["reco_p_csv"], parse_dates=["TIMESTAMP_START"]).set_index("TIMESTAMP_START")
    flux = M.load_fluxnet(P.FLUXNET_CSV).set_index("timestamp")
    r["RECO_NT_VUT_REF"] = flux["RECO_NT_VUT_REF"].reindex(r.index) if "RECO_NT_VUT_REF" in flux else np.nan
    r["rain"] = M.load_gauge_precip(GAUGE_SOURCE_CSV, r.index.to_series()).to_numpy()
    r["nee_measured"] = r[M.NEE].where((r[M.NIGHT] == 1) & (r[M.NEE_QC] == M.MEASURED_QC))
    r["fluxpulse"] = fluxpulse_series(r.index) if (P.HAS_FLUXPULSE and SHOW_FLUXPULSE) else np.nan
    return r, M.load_pulses(PATHS["pulses_csv"]).sort_values("pulse_id")


def night_spans(d):
    n = (d[M.NIGHT] == 1).to_numpy()
    spans, start = [], None
    for i, v in enumerate(n):
        if v and start is None:
            start = d.index[i]
        if (not v or i == len(n) - 1) and start is not None:
            spans.append((start, d.index[i]))
            start = None
    return spans


def hours(t, sop):
    return (t - sop) / pd.Timedelta(hours=1)


def draw(ax_rain, ax, r, p, compact=False):
    sop, eop = p.pulse_active_start, p.pulse_active_end
    d = r.loc[sop - pd.Timedelta(hours=PRE_H): eop + pd.Timedelta(hours=POST_H)]
    h = hours(d.index, sop).to_numpy(float)
    win = d["in_model_window"].astype(bool).to_numpy() & (d.index >= sop) & (d.index <= eop)
    hw = h[win]
    rp = d["RECO_P_UNSEEN"].to_numpy(float)[win]
    temp = d["RECO_NT_VUT_REF"].to_numpy(float)
    he = hours(eop, sop)
    missed = float(np.nansum(rp - temp[win]) * S.G_C_PER_HALFHOUR)
    lw = 0.6 if compact else 1.0

    if ax_rain is not None:
        ax_rain.bar(h, d["rain"].fillna(0).to_numpy(float), width=0.5, color=S.RAIN, lw=0, align="edge")
        ax_rain.set_ylabel("Rain\n(mm)")
        ax_rain.spines["bottom"].set_visible(False)
        ax_rain.tick_params(axis="x", length=0, labelbottom=False)
        ax_rain.axvspan(0, he, color=S.PULSE_RED, alpha=0.06, lw=0)
    for a, b in night_spans(d):
        ax.axvspan(hours(a, sop), hours(b, sop), color=S.GREY, alpha=0.16, lw=0, zorder=0)
    ax.axvspan(0, he, color=S.PULSE_RED, alpha=0.06, lw=0, zorder=0)
    for x in (0, he):
        ax.axvline(x, color=S.PULSE_RED, lw=0.8 * lw, ls=(0, (4, 3)), zorder=1)
    ax.fill_between(hw, temp[win], rp, where=rp > temp[win], color=S.MODEL, alpha=0.18, lw=0, zorder=2,
                    interpolate=True)
    if SHOW_BAND and "RECO_P_P2_5" in d and not compact:
        for c in ("RECO_P_P2_5", "RECO_P_P97_5"):
            ax.plot(hw, d[c].to_numpy(float)[win], color=S.MODEL, lw=0.5, ls=(0, (2, 2)), alpha=0.8, zorder=3)
    ax.plot(h, temp, color=S.STANDARD, lw=1.8 * lw, zorder=3)
    if SHOW_BASELINE:
        ax.plot(hw, d["RECO_MC"].to_numpy(float)[win], color=S.BODY, lw=1.0 * lw, ls=(0, (3, 3)), zorder=3)
    if d["fluxpulse"].notna().any():
        ax.plot(h, d["fluxpulse"].to_numpy(float), color=S.FLUXPULSE, lw=1.2 * lw, zorder=3)
    ax.plot(hw, rp, color=S.MODEL, lw=2.0 * lw, zorder=4)
    ax.scatter(h, d["nee_measured"], s=6 if compact else 14, color=S.DARK, lw=0, zorder=6)

    span_d = (h.max() - h.min()) / 24
    step = 1 if span_d <= 10 else 2 if span_d <= 20 else 5
    ticks = np.arange(np.ceil(h.min() / 24), np.floor(h.max() / 24) + 1)
    ticks = ticks[ticks % step == 0]
    ax.set_xticks(ticks * 24)
    ax.set_xticklabels(["SOP" if k == 0 else f"{int(k)} d".replace("-", "−") for k in ticks])
    ax.set_xlim(h.min(), h.max())
    top = np.nanmax([np.nanmax(d["nee_measured"]) if d["nee_measured"].notna().any() else 0,
                     np.nanmax(rp) if np.isfinite(rp).any() else 0, np.nanmax(temp) if np.isfinite(temp).any() else 0])
    ax.set_ylim(0, (top or 1) * 1.12)
    rain = float(d.loc[(d.index >= sop) & (d.index <= eop), "rain"].sum())
    title = (f"Pulse {int(p.pulse_id)} · {sop:%d %b %Y} · {rain:.0f} mm · missed {missed:.1f} g C m$^{{-2}}$"
             if not compact else f"P{int(p.pulse_id)} {sop:%d %b %Y} · {missed:.1f} g C")
    (ax_rain if ax_rain is not None else ax).set_title(title, loc="left")
    return {"pulse_id": int(p.pulse_id), "SOP": sop, "EOP": eop, "rain_mm": round(rain, 1),
            "missed_CO2_gC_m2": round(missed, 3)}


def legend_items(r, band=True):
    hs = [Line2D([], [], color=S.STANDARD, lw=1.8), Line2D([], [], color=S.MODEL, lw=2.0),
          Line2D([], [], marker="o", ls="", color=S.DARK, ms=4), Patch(color=S.MODEL, alpha=0.18, lw=0)]
    ls = [S.LABEL_REICHSTEIN, S.LABEL_RECOP + " (this pulse not used to fit)", S.LABEL_NEE, S.LABEL_MISSED]
    if r["fluxpulse"].notna().any():
        hs.append(Line2D([], [], color=S.FLUXPULSE, lw=1.2))
        ls.append(S.LABEL_FLUXPULSE)
    if SHOW_BASELINE:
        hs.append(Line2D([], [], color=S.BODY, lw=1.0, ls=(0, (3, 3))))
        ls.append(S.LABEL_MC)
    if band and SHOW_BAND and "RECO_P_P2_5" in r:
        hs.append(Line2D([], [], color=S.MODEL, lw=0.5, ls=(0, (2, 2))))
        ls.append("95% band (fit on all pulses)")
    return hs, ls


def main():
    banner("Step 8: one figure per pulse, R_eco(p) vs Reichstein 2005")
    out = PATHS["pulse_fig_dir"]
    out.mkdir(parents=True, exist_ok=True)
    r, pul = load()
    S.apply_style(1.15)
    hs, ls = legend_items(r)
    rows = []
    with PdfPages(out / "pulse_pages.pdf") as pdf:
        for p in pul.itertuples():
            fig, (ax_r, ax) = plt.subplots(2, 1, figsize=(17 / 2.54, 9 / 2.54), sharex=True,
                                           gridspec_kw={"height_ratios": [1, 4], "hspace": 0.08})
            rows.append(draw(ax_r, ax, r, p))
            ax.set_ylabel("CO$_2$ flux (µmol m$^{-2}$ s$^{-1}$)")
            ax.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=6.5)
            pdf.savefig(fig, bbox_inches="tight")
            S.save_png(fig, out / f"pulse_{int(p.pulse_id):02d}.png", 300)

    n = len(pul)
    ncol = min(GRID_COLS, max(n, 1))
    nrow = int(np.ceil(n / ncol)) if n else 1
    S.apply_style(0.8)
    fig, axs = plt.subplots(nrow, ncol, figsize=(17 / 2.54, 4.0 * nrow / 2.54 + 1.0), squeeze=False)
    for ax, p in zip(axs.ravel(), pul.itertuples()):
        draw(None, ax, r, p, compact=True)
        lo, hi = ax.get_xlim()                       # whole days, every second day, one shared label
        days = np.arange(np.ceil(lo / 24), np.floor(hi / 24) + 1)
        days = days[days % 2 == 0]
        ax.set_xticks(days * 24)
        ax.set_xticklabels([f"{int(k)}".replace("-", "−") for k in days])
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.supylabel("CO$_2$ flux (µmol m$^{-2}$ s$^{-1}$)", fontsize=7)
    fig.supxlabel("Days since rain onset (0 = SOP)", fontsize=7, y=0.045)
    hs, ls = legend_items(r, band=False)
    fig.legend(hs, ls, loc="lower center", ncol=len(ls), fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    S.save_png(fig, PATHS["reco_pulses_png"], 600, pdf=True)

    t = pd.DataFrame(rows)
    t.to_csv(out / "pulse_figures.csv", index=False)
    print(t.to_string(index=False))
    print(f"\nSaved {n} pulse figures, all_pulses.png and pulse_pages.pdf to {out}")


if __name__ == "__main__":
    main()
