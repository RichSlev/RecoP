"""
15_report.py - the tables of the paper and one HTML report of the whole run.

Writes to <outputs>/<site>/:
  tables/
    Table1_pulse_inventory.csv      every pulse: timing, rain, dryness, ET evidence, data, pulse CO2 (95% CI)
    Table2_event_funnel.csv         how many rain events survive each detection step
    Table3_model.csv                baseline and pulse-stage settings, fit, parameters with 95% intervals
    Table4_skill.csv                skill on measured night NEE (QC 0), same half-hours for every series:
                                    all nights / inside / outside pulse windows; half-hourly and nightly R2
    Table4b_skill_differences.csv   bootstrap 95% intervals of the differences (from step 09, if run)
    Table5_per_pulse.csv            per-pulse validation: first night, night / pulse left out, pulse CO2
    Table_light_response_fits.csv   (step 14), TableB1_threshold_sensitivity.csv (step 13),
    TableS1_decay_comparison.csv    (step 12)
  report.html                       every number, table and figure of the run, with captions - open this first
"""
from __future__ import annotations

import html
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recop import paths as P  # noqa: E402
from recop import fluxpulse as FP  # noqa: E402
from recop import baseline as M  # noqa: E402
from recop.config import CWD_GAP_FILL, PATHS  # noqa: E402
from recop import __version__  # noqa: E402

OUT = P.OUT_DIR
TAB = OUT / "tables"
FIG = OUT / "figures"
FIRST_NIGHT_H = 18


# ============================================================================ tables
def pulse_inventory(pul, reco, co2, per):
    meas = reco[(reco[M.NIGHT] == 1) & (reco[M.NEE_QC] == M.MEASURED_QC) & reco[M.NEE].notna()]
    rows = []
    for r in pul.itertuples():
        w = meas[meas.pulse_id == r.pulse_id]
        first = w[w.hours_since_onset <= FIRST_NIGHT_H]
        d = {"pulse": int(r.pulse_id), "rain onset (SOP)": f"{r.onset:%Y-%m-%d %H:%M}",
             "window end (EOP)": f"{r.pulse_active_end:%Y-%m-%d %H:%M}", "window (d)": r.pulse_active_duration_days,
             "rain, event (mm)": r.total_precip_mm, "rain, max 6 h (mm)": r.trigger_max_6h_mm,
             "deficit before rain (mm)": r.antecedent_deficit_mm, "deficit percentile": r.antecedent_deficit_percentile,
             "ET evidence z": r.et_evidence_zscore, "measured night half-hours": len(w),
             f"measured, first {FIRST_NIGHT_H} h": len(first),
             "peak measured night NEE, first 48 h": w.loc[w.hours_since_onset <= 48, M.NEE].max()}
        k = f"P{int(r.pulse_id)}"
        if k in co2.index:
            d["pulse CO2 (g C m-2)"] = co2.loc[k, "pulse_CO2_gC_m2"]
            if "ci_2.5" in co2:
                d["pulse CO2 95% CI"] = f"{co2.loc[k, 'ci_2.5']:.1f}–{co2.loc[k, 'ci_97.5']:.1f}"
        rows.append(d)
    t = pd.DataFrame(rows)
    for c in t.select_dtypes("float").columns:
        t[c] = t[c].round(2)
    return t


def event_funnel(pul):
    d = PATHS["pulse_dir"]
    meta = json.loads((d / "run_metadata.json").read_text(encoding="utf-8"))
    why = pd.read_csv(d / "unconfirmed_rain_events.csv")["reason_unconfirmed"].value_counts() \
        if (d / "unconfirmed_rain_events.csv").exists() else pd.Series(dtype=int)
    z = meta["null_distribution_summary"]["null_threshold_zscore"]
    thr = meta["config"].get("precip_threshold_mm", 5)
    n_conf = meta["n_confirmed_pulses"]
    return pd.DataFrame([
        (f"Rain events (≥ {thr:g} mm in 6 h, tower gauge)", meta["n_candidate_rain_events"], ""),
        ("  removed: too early in the record for a dryness history", -int(why.get("insufficient_deficit_history", 0)), ""),
        ("  removed: soil not dry enough (deficit below 50th percentile)",
         -int(why.get("antecedent_deficit_below_percentile_min", 0)), ""),
        ("Passed the dryness check", meta["n_precondition_pass"], ""),
        ("  removed: not enough measured ET around the event", -int(why.get("insufficient_et_evidence_data", 0)), ""),
        ("  removed: ET response below the background threshold", -int(why.get("et_zscore_below_null_threshold", 0)),
         f"z < {z:.2f}"),
        ("Confirmed by the ET check", n_conf, ""),
        ("  merged: overlapping pulse windows", -(n_conf - len(pul)), ""),
        ("Final pulses", len(pul), "window starts at rain onset"),
    ], columns=["step", "n", "note"])


def model_table():
    bj = json.loads(PATHS["baseline_metrics_json"].read_text(encoding="utf-8"))
    pj = json.loads(PATHS["inpulse_metrics_json"].read_text(encoding="utf-8"))
    st = pj["settings"]
    rows = [("Baseline", "model", bj["model"]), ("Baseline", "training", bj["training"]),
            ("Baseline", "training half-hours", bj["in_sample"]["n"]),
            ("Baseline", "effective degrees of freedom", round(bj["edf"]["total_edf"], 1)),
            ("Baseline", "R² in-sample", round(bj["in_sample"]["R2"], 3)),
            ("Baseline", f"R² {bj['block_cv']['block_days']}-day blocks left out", round(bj["block_cv"]["out_of_fold"]["R2"], 3)),
            ("Baseline", "gap guard (days from a training night)", bj["gap_guard_days"]),
            ("Pulse term", "model", "R_eco(p) = B_mc + g(R) × f(t); R = gauge rain since onset (mm), "
                                    "t = log(1 + hours since rain onset)"),
            ("Pulse term", "g(R)", f"monotone increasing penalised spline, {st['N_SPLINES_RAIN']} basis functions"),
            ("Pulse term", "f(t)", f"unconstrained penalised spline, {st['N_SPLINES_TIME']} basis functions"),
            ("Pulse term", "fit", f"alternating least squares ({st['ALT_ITER']} rounds); {pj['fit']}"),
            ("Pulse term", "smoothing", st["smoothing"]),
            ("Pulse term", "fitting half-hours / pulses", f"{pj['n_fit']} / {pj['n_pulses']}"),
            ("Pulse term", "hand-over to the baseline (h before window end)", pj["blend_h"]),
            ("Pulse term", "daytime", pj["daytime"])]
    for k, lab in (("in", "in-sample"), ("lopo", "pulse never seen")):
        rows.append(("Pulse term", f"R² {lab}, half-hourly (nightly)",
                     f"{pj['pulse_stage'][k]['R2']:.3f} ({pj['pulse_stage'][k]['nightly_R2']:.3f})"))
    a = pj.get("pulse_co2_all_gC_m2", {})
    if a:
        ci = f" [{a['ci_2.5']:.0f}, {a['ci_97.5']:.0f}]" if "ci_2.5" in a else ""
        rows.append(("Pulse CO2", "all pulses, above B_mc (g C m⁻²)", f"{a['pulse_CO2_gC_m2']:.0f}{ci}"))
    return pd.DataFrame(rows, columns=["part", "item", "value"])


def skill_table(reco, flux):
    d = reco.copy()
    d["RECO_NT_VUT_REF"] = flux["RECO_NT_VUT_REF"].reindex(d.index) if "RECO_NT_VUT_REF" in flux else np.nan
    series = {"R_eco(p), in-sample": "RECO_P", "R_eco(p), pulse unseen": "RECO_P_UNSEEN",
              "R_eco(p), fully out-of-sample": "RECO_P_CV",
              "Baseline only, in-sample": "RECO_BASE", "Baseline only, out-of-sample": "RECO_BASE_CV",
              "Reichstein 2005 (RECO_NT_VUT_REF)": "RECO_NT_VUT_REF"}
    if P.HAS_FLUXPULSE and P.FLUXPULSE_RECO_CSV.exists():
        d["RECO_pulse"] = FP.read_reco(pd.DatetimeIndex(d.index))
        series["FluxPulse (Nguyen et al., 2025)"] = "RECO_pulse"
    series = {k: v for k, v in series.items() if d[v].notna().any()}
    d = d.reset_index().rename(columns={"TIMESTAMP_START": "timestamp"})
    d["night_key"] = (d["timestamp"] - pd.Timedelta(hours=12)).dt.normalize()
    rows_all = ((d[M.NIGHT] == 1) & (d[M.NEE_QC] == M.MEASURED_QC) & d[M.NEE].notna()
                & d[list(series.values())].notna().all(axis=1))
    win = d["pulse_id"].notna()
    out = []
    for sub, m in (("all nights", rows_all), ("inside pulse windows", rows_all & win), ("outside pulse windows", rows_all & ~win)):
        for lab, c in series.items():
            s = M.score(d, m, c)
            out.append({"subset": sub, "series": lab, "n half-hours": s["n"], "R²": s["R2"], "RMSE": s["RMSE"],
                        "MAE": s["MAE"], "Bias": s["Bias"], "nights": s["nights"], "nightly-mean R²": s["nightly_R2"]})
    t = pd.DataFrame(out)
    for c in ("R²", "RMSE", "MAE", "Bias", "nightly-mean R²"):
        t[c] = t[c].round(3)
    return t


# ============================================================================ HTML
CSS = """
body{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:1100px;margin:0 auto;padding:16px;color:#1f1f1f;
     background:#fff;line-height:1.45}
h1{font-size:1.6em;margin-bottom:0}h2{border-bottom:2px solid #eb6834;padding-bottom:4px;margin-top:2.2em}
h3{margin-top:1.6em}.sub{color:#5f6368;margin-top:4px}
table{border-collapse:collapse;font-size:.85em;margin:8px 0 4px;display:block;overflow-x:auto}
th,td{border:1px solid #dadce0;padding:3px 7px;text-align:left;white-space:nowrap}th{background:#f1f3f4}
img{max-width:100%;border:1px solid #eee;margin:6px 0}.cap{font-size:.88em;color:#3c4043;margin:0 0 18px}
.kpi{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}.kpi div{border:1px solid #dadce0;border-radius:6px;padding:8px 12px}
.kpi b{display:block;font-size:1.35em;color:#eb6834}code{background:#f1f3f4;padding:1px 4px;border-radius:3px}
nav a{margin-right:12px}.missing{color:#a50e0e}
"""


def tbl(df: pd.DataFrame | None, note="") -> str:
    if df is None or not len(df):
        return f'<p class="missing">Not available{": " + note if note else ""}.</p>'
    return df.to_html(index=False, border=0, na_rep="–", float_format=lambda v: f"{v:.3f}", escape=True)


def fig(rel: str, caps: dict, key: str) -> str:
    p = OUT / rel
    if not p.exists():
        return f'<p class="missing">{html.escape(key)}: not made (its step was skipped).</p>'
    return (f'<figure><a href="{rel}"><img src="{rel}" alt="{html.escape(key)}" loading="lazy"></a>'
            f'<figcaption class="cap"><b>{html.escape(key)}.</b> {html.escape(caps.get(key, ""))}</figcaption></figure>')


def read_csv(p: Path, **kw):
    return pd.read_csv(p, **kw) if p.exists() else None


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(HERE.parent), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _records(df):
    if df is None:
        return None
    return json.loads(df.to_json(orient="records", date_format="iso", force_ascii=False))


def write_numbers(t1, t2, t3, t4, t4b, t5, sk, mcs, pj, bj):
    """manuscript_numbers.json: every number the paper quotes, from this run, keyed by where it is used."""
    mc = PATHS["carbon_dir"]
    mcmp = OUT / "method_comparison"
    prov = P.SITE_DATA_DIR / "input_provenance.json"
    nums = {
        "run": {"site": P.SITE_ID, "recop_version": __version__, "commit": git_commit(),
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "created": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "CWD_GAP_FILL": CWD_GAP_FILL,
                "flux_input": json.loads(prov.read_text(encoding="utf-8")) if prov.exists() else None,
                "fluxpulse_files": {k: str(v) for k, v in (("reco_csv", P.FLUXPULSE_RECO_CSV),
                                                           ("windows_csv", P.FLUXPULSE_WINDOWS_CSV))}
                if P.HAS_FLUXPULSE else None},
        "Results 3.1 detection: Table (funnel)": _records(t2),
        "Results 3.1 detection: Table 1 pulses": _records(t1),
        "Results 3.2 model fit: Table 3": _records(t3),
        "Results 3.2 model fit: baseline metrics": bj,
        "Results 3.2 model fit: pulse-term metrics": pj,
        "Results 3.2 model fit: per pulse (Table 5)": _records(t5),
        "Results 3.3 skill: nightly R2, each method on its own nights (step 06)": _records(sk),
        "Results 3.3 skill: every method on the same nights (step 06)": _records(read_csv(PATHS["skill_dir"] / "skill_same_nights.csv")),
        "Results 3.3 skill: Table 4": _records(t4),
        "Results 3.3 skill: Table 4b bootstrap differences": _records(t4b),
        "Results 3.4 missed carbon: summary": _records(mcs),
        "Results 3.4 missed carbon: by year": _records(read_csv(mc / "missed_by_year.csv")),
        "Results 3.4 missed carbon: per pulse": _records(read_csv(mc / "missed_per_pulse.csv")),
        "Results 3.5 FluxPulse: paired tests (step 11)": _records(read_csv(mcmp / "paired_tests.csv")),
        "Results 3.5 FluxPulse: unmatched windows and rain (step 11)": _records(read_csv(mcmp / "unmatched_windows_rain_support.csv")),
        "Results 3.5 FluxPulse: carbon attributed (step 11)": _records(read_csv(mcmp / "carbon_consequence.csv")),
        "Results 3.5 FluxPulse: first-24-h response (step 12)": _records(read_csv(OUT / "decay_tweaks" / "decay_onset_excess.csv")),
        "Results 3.5 FluxPulse: decay comparison (step 12)": _records(read_csv(TAB / "TableS1_decay_comparison.csv")),
        "Results 3.6 GPP light response": _records(read_csv(TAB / "Table_light_response_fits.csv")),
        "Appendix B threshold sensitivity: Table B1": _records(read_csv(TAB / "TableB1_threshold_sensitivity.csv")),
    }
    (OUT / "manuscript_numbers.json").write_text(json.dumps(nums, indent=1, default=str), encoding="utf-8")
    print(f"Saved {OUT / 'manuscript_numbers.json'}")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    pul = pd.read_csv(PATHS["pulses_csv"], parse_dates=["onset", "offset", "pulse_active_start", "pulse_active_end"])
    reco = pd.read_csv(PATHS["reco_p_csv"], parse_dates=["TIMESTAMP_START"]).set_index("TIMESTAMP_START")
    flux = M.load_fluxnet(P.FLUXNET_CSV).set_index("timestamp")
    co2 = pd.read_csv(PATHS["pulse_co2_csv"], index_col=0)
    per = read_csv(PATHS["inpulse_lopo_csv"])

    t1 = pulse_inventory(pul, reco, co2, per)
    t2 = event_funnel(pul)
    t3 = model_table()
    t4 = skill_table(reco, flux)
    t4b = read_csv(PATHS["bootstrap_csv"])
    t5 = per.round(3) if per is not None else None
    for t, name in ((t1, "Table1_pulse_inventory"), (t2, "Table2_event_funnel"), (t3, "Table3_model"),
                    (t4, "Table4_skill"), (t5, "Table5_per_pulse")):
        t.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")
    if t4b is not None:
        t4b.to_csv(TAB / "Table4b_skill_differences.csv", index=False, encoding="utf-8-sig")
    for src, dst in ((OUT / "threshold_sensitivity" / "Table_B1.csv", "TableB1_threshold_sensitivity.csv"),
                     (OUT / "decay_tweaks" / "Table_S_decay_tweaks.csv", "TableS1_decay_comparison.csv")):
        if src.exists():
            shutil.copy2(src, TAB / dst)
    print(f"Saved tables to {TAB}")

    sk = read_csv(PATHS["skill_csv"])
    if sk is None:
        sk = pd.DataFrame(columns=["method", "column", "R2 nightly whole record", "R2 nightly pulse windows"])
    mcs = read_csv(PATHS["carbon_dir"] / "missed_carbon_summary.csv")
    mc = mcs.iloc[0] if mcs is not None and len(mcs) else None
    caps = json.loads((FIG / "captions.json").read_text(encoding="utf-8")) if (FIG / "captions.json").exists() else {}
    pj = json.loads(PATHS["inpulse_metrics_json"].read_text(encoding="utf-8"))
    bj = json.loads(PATHS["baseline_metrics_json"].read_text(encoding="utf-8"))
    check = (P.SITE_DATA_DIR / "site_data_check.txt").read_text(encoding="utf-8") if (P.SITE_DATA_DIR / "site_data_check.txt").exists() else ""
    write_numbers(t1, t2, t3, t4, t4b, t5, sk, mcs, pj, bj)

    def kpi(label, value):
        return f"<div>{html.escape(label)}<b>{value}</b></div>"

    k = [kpi("Confirmed pulses", len(pul)),
         *[kpi(f"Nightly R², {r['method']}: record | pulses",
               f"{r['R2 nightly whole record']:.2f} | {r['R2 nightly pulse windows']:.2f}") for _, r in sk.iterrows()]]
    if mc is not None:
        k.append(kpi("Missed by Reichstein 2005 (g C m⁻²)", f"{mc['missed_gC_m2']:.1f} "
                     f"<small>({mc['pct_of_record']:.1f}% of record, {mc['pct_of_windows']:.0f}% in windows)</small>"))
    a = pj.get("pulse_co2_all_gC_m2", {})
    if a:
        k.append(kpi("Pulse CO₂ above B_mc, all pulses (g C m⁻²)", f"{a['pulse_CO2_gC_m2']:.0f}"
                     + (f" <small>[{a['ci_2.5']:.0f}–{a['ci_97.5']:.0f}]</small>" if "ci_2.5" in a else "")))

    pulse_links = " ".join(f'<a href="figures/supplement/pulses/pulse_{int(i):02d}.png">P{int(i)}</a>' for i in pul.pulse_id)
    fp_text = OUT / "method_comparison" / "method_comparison_report.txt"
    fp_cap = OUT / "method_comparison" / "Figure_3_caption_draft.txt"
    if fp_cap.exists() and not caps.get("Fig_detection_comparison"):
        caps["Fig_detection_comparison"] = fp_cap.read_text(encoding="utf-8").strip()
    sections = [
        ("data", "1. Site and data", f"<pre>{html.escape(check)}</pre>"),
        ("detect", "2. Pulse detection (rain and ET only; NEE never used)",
         fig("figures/main/Fig1_wet_dry_concept.png", caps, "Fig1_wet_dry_concept")
         + fig("figures/main/Fig2_detection_concept.png", caps, "Fig2_detection_concept")
         + "<h3>Event funnel</h3>" + tbl(t2) + fig("figures/appendix/FigA1_method_example.png", caps, "FigA1_method_example")
         + "<h3>Table 1. Pulse inventory</h3>" + tbl(t1) + fig("figures/appendix/FigA2_timeseries.png", caps, "FigA2_timeseries")),
        ("model", "3. The model: R_eco(p) = B_mc + g(R) · f(t)",
         "<p>Inside pulse windows <code>R_eco(p) = B_mc + g(R)·f(t)</code>; the baseline everywhere else. "
         "B_mc is the baseline with soil water held at its pre-rain level (moisture corrected), g(R) the pulse size "
         "from gauge rain since onset, f(t) the time course since rain onset. NEE is only the response.</p>"
         "<h3>Table 3. Model</h3>" + tbl(t3) + fig("figures/appendix/FigA3_model.png", caps, "FigA3_model")),
        ("skill", "4. Skill on measured night-time NEE",
         "<h3>Nightly-mean R², each method on its own nights (step 06)</h3>" + tbl(sk.drop(columns="column").round(3))
         + '<figure><img src="skill/skill_nightly.png" alt="skill"></figure>'
         + "<p>Table 4 below scores every series on the same measured half-hours (NEE QC 0; gap-filled values are "
         "never used to fit or score). Pulse unseen = each pulse predicted by a fit without it; fully out-of-sample = "
         "in addition, the baseline with 10-day blocks left out.</p>"
         "<h3>Table 4. Skill</h3>" + tbl(t4) + ("<h3>Table 4b. Bootstrap differences (step 09)</h3>" + tbl(t4b) if t4b is not None else "")
         + "<h3>Table 5. Per pulse</h3>" + tbl(t5) + fig("figures/appendix/FigA5_nightly_skill.png", caps, "FigA5_nightly_skill")),
        ("carbon", "5. Carbon missed by Reichstein 2005",
         (tbl(mcs.round(2)) + tbl(read_csv(PATHS["carbon_dir"] / "missed_by_year.csv"))
          + '<figure><img src="missed_carbon/missed_per_pulse.png" alt="missed carbon"></figure>'
          + tbl(read_csv(PATHS["carbon_dir"] / "missed_per_pulse.csv")))
         if mc is not None else "<p>Not computed (no RECO_NT_VUT_REF).</p>"),
        ("pulses", "6. The pulses",
         "<p>Every pulse, R_eco(p) (that pulse left out of the fit) against Reichstein 2005: "
         + " ".join(f'<a href="pulse_figures/pulse_{int(i):02d}.png">P{int(i)}</a>' for i in pul.pulse_id)
         + ' · <a href="pulse_figures/pulse_pages.pdf">all, one page each</a></p>'
         + fig("figures/main/Fig3_composite.png", caps, "Fig3_composite")
         + fig("figures/appendix/FigA4_all_pulses.png", caps, "FigA4_all_pulses")
         + f'<p>One page per pulse: <a href="figures/supplement/FigS2_pulse_pages.pdf">FigS2_pulse_pages.pdf</a> · {pulse_links}</p>'),
        ("gpp", "7. GPP check (light response, no light data used)",
         fig("figures/main/Fig4_light_response.png", caps, "Fig4_light_response")
         + tbl(read_csv(TAB / "Table_light_response_fits.csv"))),
        ("fluxpulse", "8. Comparison with FluxPulse (Nguyen et al., 2025)",
         (fig("method_comparison/Figure_3_detection_comparison.png", caps, "Fig_detection_comparison")
          + fig("figures/supplement/FigS1_decay_comparison.png", caps, "FigS1_decay_comparison")
          + tbl(read_csv(TAB / "TableS1_decay_comparison.csv"))
          + (f"<details><summary>Full comparison report (step 11)</summary><pre>{html.escape(fp_text.read_text(encoding='utf-8'))}</pre></details>"
             if fp_text.exists() else "")) if P.HAS_FLUXPULSE else "<p>Skipped: site_config.COMPARE_NGUYEN = False.</p>"),
        ("sens", "9. Sensitivity to the rain trigger (Appendix B)",
         fig("figures/appendix/FigB1_threshold_sensitivity.png", caps, "FigB1_threshold_sensitivity")
         + tbl(read_csv(TAB / "TableB1_threshold_sensitivity.csv"), "run step 13")),
        ("repro", "10. Reproducibility",
         f"<ul><li>Repository commit: <code>{git_commit()}</code></li><li>Site: {html.escape(P.SITE_ID)} — "
         f"{html.escape(P.SITE_NAME)}</li><li>Gauge gaps in the deficit clock: <code>{CWD_GAP_FILL}</code></li>"
         f"<li>Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}</li>"
         f"<li>Baseline: {html.escape(bj['model'])}</li><li>RecoP {__version__}</li><li>Uncertainty: {pj.get('n_draws', 0)} baseline posterior draws × pulse "
         "resamples</li></ul>"
         "<p>All CSV tables are in <code>tables/</code>; figures (PNG 600 dpi + PDF) in <code>figures/</code>; "
         "the half-hourly series is <code>reco_p.csv</code> (<code>RECO_P</code> with its 95% band "
         "<code>RECO_P_P2_5</code>/<code>RECO_P_P97_5</code>; <code>RECO_P_UNSEEN</code>, <code>RECO_P_CV</code>; "
         "<code>GPP_P</code>; daytime half-hours inside windows flagged by <code>RECO_P_DAY_EXTRAPOLATED</code>).</p>"),
    ]
    nav = " ".join(f'<a href="#{sid}">{html.escape(t.split(". ", 1)[0])}</a>' for sid, t, _ in sections)
    body = "".join(f'<h2 id="{sid}">{html.escape(t)}</h2>{content}' for sid, t, content in sections)
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>RecoP – {html.escape(P.SITE_ID)}</title>'
            f'<style>{CSS}</style></head><body><h1>RecoP: pulse-aware R<sub>eco</sub> partitioning — {html.escape(P.SITE_ID)}</h1>'
            f'<p class="sub">{html.escape(P.SITE_NAME)} · run {pd.Timestamp.now():%Y-%m-%d %H:%M}</p>'
            f'<div class="kpi">{"".join(k)}</div><nav>Sections: {nav}</nav>{body}</body></html>')
    (OUT / "report.html").write_text(page, encoding="utf-8")
    print(f"Saved {OUT / 'report.html'}  <- open this")


if __name__ == "__main__":
    main()
