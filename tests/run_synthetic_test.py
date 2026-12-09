"""
run_synthetic_test.py - check the pipeline runs end to end: make the synthetic site, run every step, check the outputs.

    python tests/run_synthetic_test.py          (about 5-15 min; needs the packages in requirements.txt)
    RECOP_FAST=1 python tests/run_synthetic_test.py   (fewer uncertainty draws and thresholds; used in CI)

Passes if every step runs and the main outputs exist and make sense. It tests the code, not the science.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path(os.environ.get("RECOP_TEST_DATA", HERE / "synthetic_site_data"))


def run():
    subprocess.run([sys.executable, str(HERE / "make_synthetic_site.py"), str(DATA)], check=True)
    env = {**os.environ, "RECOP_SITE_CONFIG": str(HERE / "synthetic_site_config.py"), "RECOP_DATA_ROOT": str(DATA),
           "MPLBACKEND": "Agg"}
    env.pop("RECOP_OUT", None)
    r = subprocess.run([sys.executable, str(REPO / "run_all.py")], env=env, capture_output=True, text=True)
    (DATA / "run_log.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit("FAIL: a pipeline step stopped (see tests/synthetic_site_data/run_log.txt)")
    return DATA / "outputs" / "SYN-Test"


def checks(out: Path) -> list:
    reco = pd.read_csv(out / "reco_p.csv")
    pul = pd.read_csv(out / "precip_et_pulse_outputs_fluxnet_gauge" / "pulse_events.csv")
    skill = pd.read_csv(out / "skill" / "skill_nightly.csv").set_index("method")
    carbon = pd.read_csv(out / "missed_carbon" / "missed_carbon_summary.csv").iloc[0]
    t4 = pd.read_csv(out / "tables" / "Table4_skill.csv")
    win = t4[t4.subset == "inside pulse windows"].set_index("series")["R²"]
    rp = skill.loc["R_eco(p)"]
    rs = skill.loc["Reichstein 2005 (RECO_NT_VUT_REF)"]
    cols = {"RECO_P", "RECO_P_UNSEEN", "RECO_P_CV", "RECO_P_P2_5", "RECO_P_P97_5", "RECO_P_DAY_EXTRAPOLATED", "GPP_P",
            "RECO_MC", "RECO_BASE"}
    return [
        ("pulses detected", len(pul) >= 3, len(pul)),
        ("reco_p.csv has every column", cols <= set(reco.columns), sorted(cols - set(reco.columns))),
        ("R_eco(p) never negative", (reco.RECO_P.dropna() >= 0).all(), reco.RECO_P.min()),
        ("95% band contains R_eco(p)", ((reco.RECO_P_P2_5 <= reco.RECO_P + 1e-9) | reco.RECO_P_P2_5.isna()).all(), ""),
        ("R_eco(p) beats the baseline inside windows", win["R_eco(p), in-sample"] > win["Baseline only, in-sample"],
         f"{win['R_eco(p), in-sample']:.3f} vs {win['Baseline only, in-sample']:.3f}"),
        ("R_eco(p) beats Reichstein 2005 in pulse windows (nightly)",
         rp["R2 nightly pulse windows"] > rs["R2 nightly pulse windows"],
         f"{rp['R2 nightly pulse windows']:.3f} vs {rs['R2 nightly pulse windows']:.3f}"),
        ("FluxPulse scored", "FluxPulse (Nguyen et al., 2025)" in skill.index, ""),
        ("missed carbon positive", carbon["missed_gC_m2"] > 0, f"{carbon['missed_gC_m2']:.1f} g C m-2"),
        ("one figure per pulse", len(list((out / "pulse_figures").glob("pulse_[0-9]*.png"))) == len(pul), ""),
        ("report written", (out / "report.html").exists(), ""),
        ("all main figures", all((out / "figures" / "main" / f"{s}.png").exists() for s in
                                 ("Fig1_wet_dry_concept", "Fig2_detection_concept", "Fig3_composite",
                                  "Fig4_light_response")), ""),
        ("all appendix figures", all((out / "figures" / "appendix" / f"{s}.png").exists() for s in
                                     ("FigA1_method_example", "FigA2_timeseries", "FigA3_model", "FigA4_all_pulses",
                                      "FigA5_nightly_skill", "FigB1_threshold_sensitivity")), ""),
        ("threshold sensitivity table", (out / "tables" / "TableB1_threshold_sensitivity.csv").exists(), ""),
    ]


def main():
    out = run()
    res = checks(out)
    for name, ok, val in res:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {val}")
    if not all(ok for _, ok, _ in res):
        raise SystemExit("FAIL")
    print(f"\nAll checks passed. Open {out / 'report.html'}")


if __name__ == "__main__":
    main()
