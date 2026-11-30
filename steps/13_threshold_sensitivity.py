"""
13_threshold_sensitivity.py - Appendix B: sensitivity to the rain trigger (mm per 6 h).

Part 1  rain climatology (gauge only): where the 5 mm / 6 h trigger sits in the site's own rain events,
        and how often shallow soil water responds below / above each threshold.
Part 2  for each threshold in THRESHOLDS_MM the whole method is rerun with everything else fixed:
          step 01 detection (threshold swapped; the ET background null is built once at 5 mm and reused,
                  so only the trigger changes)
          step 04 baseline and step 05 R_eco(p) pulse term (unchanged)
        and scored on measured night NEE (QC 0), the same half-hours for every series:
          whole record   final Reco in-sample / out-of-sample, baseline only, RECO_NT_VUT_REF, FluxPulse
          inside windows final Reco, pulse never seen (leave-one-pulse-out), baseline only, FluxPulse
        plus the pulse-term skill (in-sample and pulse left out) and the total pulse CO2 above B_mc.
        At 5 mm the rerun must equal the main run (checked and printed).

Outputs (<outputs>/<site>/threshold_sensitivity/):
  threshold_<T>mm/        full step 01/04/05 outputs for that threshold (incl. reco_pulses.png)
  climatology_events.csv, climatology_summary.csv, sensitivity_summary.csv
  Table_B1.csv + Table_B1_caption.txt, Figure_B1.png/.pdf + Figure_B1_caption.txt, sensitivity_report.txt

Runtime: about 1-3 min per threshold (the uncertainty draws are skipped here).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recop import paths as P  # noqa: E402
from recop import config as PC  # noqa: E402
from recop import baseline as M  # noqa: E402

THRESHOLDS_MM = [3.0, 5.0, 10.0] if os.environ.get("RECOP_FAST") else [2.0, 3.0, 5.0, 7.5, 10.0]
REFERENCE_MM = 5.0
CLIM_EVENT_FLOOR_MM = 0.2      # rain events for the climatology: rolling 6-h sum above this
SWC_RESPONSE_HOURS = 12        # soil-water "response" = rise in shallow SWC within 12 h ...
SWC_RESPONSE_MIN = 0.01        # ... of at least this much (same units as the SWC column)
R2_FLOOR = -3.5                # R2 below this is drawn at the floor with its value printed
OUT = P.OUT_DIR / "threshold_sensitivity"
LOG: list[str] = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def load_step(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# PART 1 - climatology
# =============================================================================
def climatology(m01, flux):
    d01 = m01.load_and_resolve_columns(m01.INPUT_FILE)
    ts = pd.DatetimeIndex(d01[m01.TIMESTAMP])
    precip = d01[m01.PRECIP].fillna(0).to_numpy(float)
    roll6 = pd.Series(precip, index=ts).rolling("6h", min_periods=1).sum().to_numpy()
    fx = flux.set_index("timestamp")
    swc = fx[M.SWC3].where(fx[M.SWC3 + "_QC"].isin([0, 1])).reindex(ts)
    events = []
    for s, e in m01.true_runs(roll6 > CLIM_EVENT_FLOOR_MM):
        before = swc.iloc[max(s - 2, 0):s + 1].dropna()
        after = swc.iloc[s:min(e + SWC_RESPONSE_HOURS * 2, len(swc) - 1) + 1].dropna()
        events.append({"start": ts[s], "end": ts[e], "peak_6h_mm": float(roll6[s:e + 1].max()),
                       "total_mm": float(precip[s:e + 1].sum()),
                       "dSWC_sh": float(after.max() - before.iloc[-1]) if len(before) and len(after) else np.nan})
    ev = pd.DataFrame(events)
    rows = []
    for T in THRESHOLDS_MM:
        above = ev["peak_6h_mm"] >= T
        r = ev["dSWC_sh"].dropna() > SWC_RESPONSE_MIN
        pk = ev.loc[r.index, "peak_6h_mm"]
        rows.append({"threshold_mm": T, "pct_of_events_below": 100 * float((~above).mean()),
                     "n_events_at_or_above": int(above.sum()),
                     "pct_of_rainfall_in_events_at_or_above": 100 * float(ev.loc[above, "total_mm"].sum() / ev["total_mm"].sum()),
                     "pct_events_below_with_SWC_response": 100 * float(r[pk < T].mean()) if (pk < T).any() else np.nan,
                     "pct_events_above_with_SWC_response": 100 * float(r[pk >= T].mean()) if (pk >= T).any() else np.nan})
    return ev, pd.DataFrame(rows)


# =============================================================================
# PART 2 - rerun per threshold
# =============================================================================
def score_threshold(tdir: Path, flux: pd.DataFrame, fp: pd.DataFrame | None) -> dict:
    b = pd.read_csv(tdir / "reco_p.csv", parse_dates=["TIMESTAMP_START"]).rename(
        columns={"TIMESTAMP_START": "timestamp"})
    b["night_key"] = (b["timestamp"] - pd.Timedelta(hours=12)).dt.normalize()
    b = b.merge(flux[["timestamp", "RECO_NT_VUT_REF"]], on="timestamp", how="left")
    series = {"final": "RECO_P", "final_oos": "RECO_P_CV", "unseen": "RECO_P_UNSEEN", "baseline": "RECO_BASE",
              "reco_nt": "RECO_NT_VUT_REF"}
    if fp is not None:
        b = b.merge(fp, on="timestamp", how="left")
        series["fluxpulse"] = "RECO_pulse"
    base = (b[M.NIGHT] == 1) & (b[M.NEE_QC] == M.MEASURED_QC) & b[M.NEE].notna()
    allr = base & b[list(series.values())].notna().all(axis=1)
    out = {"wr_n": int(allr.sum())}
    for k, c in series.items():
        s = M.score(b, allr, c)
        out[f"wr_R2_{k}"], out[f"wr_nightly_R2_{k}"] = s["R2"], s["nightly_R2"]
    win = allr & b["pulse_id"].notna() & b["RECO_P_UNSEEN"].notna()
    out["win_n"] = int(win.sum())
    for k, c in {"final": "RECO_P", "unseen": "RECO_P_UNSEEN", "baseline": "RECO_BASE",
                 "dry_baseline": "RECO_MC", **({"fluxpulse": "RECO_pulse"} if fp is not None else {})}.items():
        out[f"win_R2_{k}"] = M.score(b, win, c)["R2"] if win.sum() >= 20 else np.nan
    return out


def run_threshold(T, m01, m04, m05, flux, fp) -> dict:
    tdir = OUT / f"threshold_{T:g}mm"
    tdir.mkdir(parents=True, exist_ok=True)
    tp = PC.paths_for(out_dir=tdir)
    log(f"\n=== THRESHOLD {T:g} mm ===")
    m01.PRECIP_THRESHOLD_MM = T
    m01.OUTPUT_DIR, m01.PET_METHOD_CSV = tp["pulse_dir"], tp["pet_method_csv"]
    m01.SAVE_OVERVIEW_PLOT = False
    m01.save_pulse_nee_plot = lambda *a, **k: None
    with contextlib.redirect_stdout(io.StringIO()):
        m01.main()
    meta = json.loads((tp["pulse_dir"] / "run_metadata.json").read_text(encoding="utf-8"))
    pulses = pd.read_csv(tp["pulses_csv"])
    res = {"threshold_mm": T, "candidates": meta["n_candidate_rain_events"], "pass_dryness": meta["n_precondition_pass"],
           "pulses": int(len(pulses)), "median_duration_d": float(pulses["pulse_active_duration_days"].median())
           if len(pulses) else np.nan}
    log(f"step 01: {res['candidates']} candidates, {res['pass_dryness']} pass dryness, {res['pulses']} pulses")
    if len(pulses) < 2:
        log("fewer than 2 pulses - model steps skipped")
        return res
    saved = dict(PC.PATHS)
    PC.PATHS.clear()
    PC.PATHS.update(tp)              # steps 04/05 read the PATHS dict -> write into the threshold folder
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m04.main()
            m05.main()
    finally:
        PC.PATHS.clear()
        PC.PATHS.update(saved)
    bj = json.loads(tp["baseline_metrics_json"].read_text(encoding="utf-8"))
    spec = pd.read_csv(tp["inpulse_spec_csv"]).iloc[0]
    co2 = pd.read_csv(tp["pulse_co2_csv"], index_col=0)
    res.update({"baseline_n": bj["in_sample"]["n"], "baseline_R2": bj["in_sample"]["R2"],
                "baseline_cv_R2": bj["block_cv"]["out_of_fold"]["R2"],
                "pulse_n": int(spec["n"]), "lam_f": spec["lam_f"], "lam_g": spec["lam_g"],
                "pulse_R2": spec["in_R2"], "pulse_lopo_R2": spec["lopo_R2"],
                "pulse_nightly_R2": spec["in_nightly_R2"], "pulse_lopo_nightly_R2": spec["lopo_nightly_R2"],
                "pulse_CO2_gC_m2": float(co2.loc["all pulses", "pulse_CO2_gC_m2"])})
    res.update(score_threshold(tdir, flux, fp))
    log(f"R_eco(p): pulse term R2 {res['pulse_R2']:.3f} (pulse left out {res['pulse_lopo_R2']:.3f}); "
        f"pulse CO2 {res['pulse_CO2_gC_m2']:.1f} g C m-2; whole record R2 {res['wr_R2_final']:.3f} "
        f"(nightly {res['wr_nightly_R2_final']:.3f}); inside windows R2 {res['win_R2_final']:.3f}, "
        f"pulse never seen {res['win_R2_unseen']:.3f}, baseline only {res['win_R2_baseline']:.3f}")
    return res


# =============================================================================
# FIGURE + TABLE
# =============================================================================
def r2_label(v):
    return (f"{v:,.0f}" if v <= -100 else f"{v:.1f}").replace("-", "−")


def plot_clipped(ax, xs, ys, **kw):
    ys, xs = pd.Series(ys, dtype=float).reset_index(drop=True), pd.Series(xs, dtype=float).reset_index(drop=True)
    off = ys < R2_FLOOR
    ax.plot(xs, ys.where(~off), **kw)
    for k, (xi, yi) in enumerate(zip(xs[off], ys[off])):
        ax.plot(xi, R2_FLOOR, "v", color=kw.get("color"), ms=4.5, ls="none", zorder=4)
        ax.annotate(r2_label(yi), (xi, R2_FLOOR), xytext=(0, 6 + 8 * (k % 2)), textcoords="offset points",
                    ha="center", fontsize=5.8, color=kw.get("color"))


def make_figure(ev, clim, summary, has_fp):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_STUDY, C_FP, C_NT, C_GREY, INK2, GRID = "#eb6834", "#2a78d6", "#1baf7a", "#80868b", "#5f6368", "#e3e3e3"
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 6.3, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.5, "legend.frameon": False, "pdf.fonttype": 42})
    x = summary["threshold_mm"]
    ref = clim.loc[clim["threshold_mm"] == REFERENCE_MM].iloc[0]
    fig, axs = plt.subplots(2, 3, figsize=(17 / 2.54, 10.5 / 2.54), gridspec_kw={"hspace": 0.62, "wspace": 0.5})
    a, b, c, d, e, f = axs.ravel()
    peaks = ev["peak_6h_mm"].clip(lower=0.1)
    a.hist(peaks, bins=np.logspace(-1, np.log10(max(peaks.max(), 20)), 36), color=C_FP, alpha=0.75, lw=0)
    a.set_xscale("log")
    a.set(xlabel="Peak 6-h rain (mm)", ylabel="Rain events")
    a.set_title(f"a  Rain events; 5 mm = {ref['pct_of_events_below']:.0f}th pct", loc="left")
    o = ev.sort_values("peak_6h_mm")
    b.step(o["peak_6h_mm"].clip(lower=0.1), 100 * (1 - o["total_mm"].cumsum().shift(fill_value=0) / ev["total_mm"].sum()),
           where="post", color="#1f1f1f", lw=1.1)
    b.plot([REFERENCE_MM], [ref["pct_of_rainfall_in_events_at_or_above"]], "o", color=C_STUDY, ms=4.5)
    b.set_xscale("log")
    b.set(xlabel="Peak 6-h rain (mm)", ylabel="Rainfall in events ≥ x (%)", ylim=(0, 105))
    b.set_title("b  Share of total rainfall", loc="left")
    c.plot(x, summary["candidates"], "o-", color=C_GREY, ms=3.5, lw=1, label="rain events")
    c.plot(x, summary["pass_dryness"], "s-", color=C_NT, ms=3.5, lw=1, label="pass dryness test")
    c.plot(x, summary["pulses"], "^-", color=C_STUDY, ms=4, lw=1.2, label="confirmed pulses")
    c.set_yscale("log")
    c.set(ylabel="Count (log)")
    c.legend(loc="lower left", fontsize=5.8)
    c.set_title("c  Detection", loc="left")
    for col, lab, colr, ls in (("wr_nightly_R2_unseen", "R_eco(p)", C_STUDY, "-"),
                               ("wr_nightly_R2_final_oos", "R_eco(p), fully out-of-sample", C_STUDY, (0, (3, 2))),
                               ("wr_nightly_R2_reco_nt", "Reichstein 2005", C_NT, "-"),
                               ("wr_nightly_R2_fluxpulse", "FluxPulse", C_FP, "-")):
        if col in summary:
            d.plot(x, summary[col], marker="o", ls=ls, color=colr, ms=3.2, lw=1.1, label=lab,
                   mfc="white" if "oos" in col else colr)
    d.set(ylabel="R², nightly means")
    d.legend(loc="lower right")
    d.set_title("d  Whole record", loc="left")
    for col, lab, colr, ls in (("win_R2_final", "R_eco(p), in-sample", C_STUDY, "-"),
                               ("win_R2_unseen", "R_eco(p), pulse never seen", C_STUDY, (0, (3, 2))),
                               ("win_R2_baseline", "baseline only", C_GREY, "-"), ("win_R2_fluxpulse", "FluxPulse", C_FP, "-")):
        if col in summary:
            plot_clipped(e, x, summary[col], marker="o", ls=ls, color=colr, ms=3.2, lw=1.1, label=lab,
                         mfc="white" if col == "win_R2_unseen" else colr)
    e.set_ylim(R2_FLOOR - 0.3, 1)
    e.axhline(0, color=INK2, lw=0.5)
    e.set(ylabel="R², inside pulse windows")
    e.legend(loc="lower right")
    e.set_title("e  Inside pulse windows", loc="left")
    f.plot(x, summary.get("pulse_CO2_gC_m2"), "o-", color=C_STUDY, ms=3.5, lw=1.2)
    f.set(ylabel="Pulse CO₂ above B_mc (g C m⁻²)")
    f.set_title("f  Pulse CO₂, all pulses", loc="left")
    for ax in (a, b):
        ax.axvline(REFERENCE_MM, color=C_STUDY, lw=0.9)
    for ax in (c, d, e, f):
        ax.axvline(REFERENCE_MM, color=C_GREY, ls=":", lw=0.8)
        ax.set_xticks(THRESHOLDS_MM)
        ax.set_xticklabels([f"{v:g}" for v in THRESHOLDS_MM])
        ax.set_xlabel("Rain trigger (mm / 6 h)")
    for ax in axs.ravel():
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        fig.savefig(OUT / f"Figure_B1.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def fmt(v, f="{:.3f}"):
    return "–" if pd.isna(v) else (r2_label(v) if v <= -10 else f.format(v))


def make_table(summary, has_fp):
    t = pd.DataFrame({
        "Trigger (mm / 6 h)": summary["threshold_mm"].map(lambda v: f"{v:g}"),
        "Rain events": summary["candidates"], "Pass dryness": summary["pass_dryness"], "Pulses": summary["pulses"],
        "Pulse term R²: in-sample / pulse left out": [
            f"{fmt(a)} / {fmt(b)}" for a, b in zip(summary.get("pulse_R2", pd.Series(np.nan, index=summary.index)),
                                                   summary.get("pulse_lopo_R2", pd.Series(np.nan, index=summary.index)))],
        "Pulse CO2 (g C m⁻²)": summary.get("pulse_CO2_gC_m2", pd.Series(np.nan, index=summary.index)).map(lambda v: fmt(v, "{:.0f}")),
        "Whole record R², half-hourly (nightly)": [f"{fmt(a)} ({fmt(b)})" for a, b in
                                                   zip(summary.get("wr_R2_unseen"), summary.get("wr_nightly_R2_unseen"))],
        "Whole record R²: RECO_NT" + (" / FluxPulse" if has_fp else ""): [
            " / ".join(fmt(r.get(k)) for k in (["wr_R2_reco_nt", "wr_R2_fluxpulse"] if has_fp else ["wr_R2_reco_nt"]))
            for _, r in summary.iterrows()],
        "In-window R²: in-sample / pulse never seen / baseline" + (" / FluxPulse" if has_fp else ""): [
            " / ".join(fmt(r.get(k)) for k in ["win_R2_final", "win_R2_unseen", "win_R2_baseline"]
                       + (["win_R2_fluxpulse"] if has_fp else [])) for _, r in summary.iterrows()],
    })
    t.to_csv(OUT / "Table_B1.csv", index=False, encoding="utf-8-sig")
    return t


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    m01 = load_step("step01_thr", "01_detect_pulses.py")
    m04 = load_step("step04_thr", "04_baseline.py")
    m05 = load_step("step05_thr", "05_pulse_model.py")
    m05.RUN_UNCERTAINTY = False
    m05.plot_html = lambda *a, **k: None
    orig_null, cache = m01.build_null_distribution, {}

    def fixed_null(daily_et, cfg, anchor_dates):      # ET null built once (at 5 mm, run first) and reused
        if "z" not in cache:
            cache["z"] = orig_null(daily_et, cfg, anchor_dates)
        return cache["z"]
    m01.build_null_distribution = fixed_null

    flux = M.load_fluxnet(P.FLUXNET_CSV)
    fp = None
    if P.HAS_FLUXPULSE and P.FLUXPULSE_RECO_CSV.exists():
        fp = pd.read_csv(P.FLUXPULSE_RECO_CSV, usecols=["TIMESTAMP_START", "RECO_pulse"], na_values=-9999)
        fp["timestamp"] = pd.to_datetime(fp["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")
        fp = fp.drop_duplicates("timestamp")[["timestamp", "RECO_pulse"]]

    log("=== PART 1: rain climatology ===")
    ev, clim = climatology(m01, flux)
    ev.to_csv(OUT / "climatology_events.csv", index=False)
    clim.to_csv(OUT / "climatology_summary.csv", index=False)
    log(f"{len(ev)} rain events (rolling 6-h sum > {CLIM_EVENT_FLOOR_MM} mm)\n" + clim.round(1).to_string(index=False))

    log("\n=== PART 2: rerun per threshold ===")
    rows = []
    for T in sorted(THRESHOLDS_MM, key=lambda v: (v != REFERENCE_MM, v)):
        tt = time.time()
        rows.append(run_threshold(T, m01, m04, m05, flux, fp))
        log(f"({(time.time() - tt) / 60:.1f} min)")
    summary = pd.DataFrame(rows).sort_values("threshold_mm").reset_index(drop=True)
    summary.to_csv(OUT / "sensitivity_summary.csv", index=False)

    log("\n=== 5 mm check: rerun vs the main run ===")
    ref = summary.loc[summary["threshold_mm"] == REFERENCE_MM].iloc[0]
    main_spec = pd.read_csv(PC.PATHS["inpulse_spec_csv"]).iloc[0]
    main_base = json.loads(PC.PATHS["baseline_metrics_json"].read_text(encoding="utf-8"))
    for lab, got, want in (("pulses", ref["pulses"], len(pd.read_csv(PC.PATHS["pulses_csv"]))),
                           ("baseline R2", ref["baseline_R2"], main_base["in_sample"]["R2"]),
                           ("pulse-term R2", ref["pulse_R2"], main_spec["in_R2"]),
                           ("pulse left out R2", ref["pulse_lopo_R2"], main_spec["lopo_R2"])):
        log(f"{lab:16s} main {want:10.4f}  rerun {got:10.4f}  {'OK' if np.isclose(got, want, rtol=1e-6) else 'DIFFERS'}")

    has_fp = fp is not None
    make_figure(ev, clim, summary, has_fp)
    t = make_table(summary, has_fp)
    r5 = clim.loc[clim["threshold_mm"] == REFERENCE_MM].iloc[0]
    (OUT / "Figure_B1_caption.txt").write_text(
        "Figure B1. Sensitivity of pulse detection and R_eco(p) to the rain trigger. (a) Peak 6-h rain of the "
        f"{len(ev)} rain events in the gauge record; the 5 mm trigger is the {r5['pct_of_events_below']:.0f}th percentile. "
        f"(b) Share of total rainfall in events at or above each size ({r5['pct_of_rainfall_in_events_at_or_above']:.0f}% "
        "at 5 mm). (c) Rain events, events passing the antecedent-dryness test, and confirmed pulses. (d) Whole-record "
        "R² of nightly means against measured night-time NEE (QC 0), the same half-hours for every series; R_eco(p) = "
        "each pulse predicted without that pulse. (e) Half-hourly R² inside each threshold's pulse windows; 'pulse "
        "never seen' = the pulse term refitted without that pulse; values below "
        f"{R2_FLOOR} are drawn on the axis floor with their value. (f) Pulse CO₂ above the moisture-corrected baseline, "
        "all pulses. "
        "Everything except the trigger is held fixed, including the ET background null (built once at 5 mm).", encoding="utf-8")
    (OUT / "Table_B1_caption.txt").write_text(
        "Table B1. Pulse detection and R_eco(p) performance for each rain trigger. R² against measured night-time "
        "NEE (QC 0); nightly = R² of nightly means (≥ 4 measured half-hours). In-window columns use the pulse windows "
        "detected at that trigger.", encoding="utf-8")
    log("\n" + t.to_string(index=False))
    (OUT / "sensitivity_report.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nSaved to {OUT}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
