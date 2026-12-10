r"""
collect_manuscript_figures.py - copy the main-text and appendix figures of the last run into one folder, in
manuscript order, with their captions. Reads figures/ only; nothing is redrawn and no other output is changed.

Run from the RecoP folder, in the same environment and with the same settings as the run (RECOP_OUT etc.):

    python tools/collect_manuscript_figures.py
    python tools/collect_manuscript_figures.py --out C:\Users\rslevin\Desktop\manuscript_figures

Default destination: <outputs>/<site>/figures/manuscript/  (emptied of earlier .png/.pdf/.md first)

  01_Fig1_wet_dry_concept      main text
  02_Fig2_detection_concept
  03_Fig3_composite
  04_Fig4_light_response
  05_FigA1_method_example      Appendix A
  06_FigA2_timeseries
  07_FigA3_model
  08_FigA4_all_pulses
  09_FigA5_nightly_skill
  10_FigB1_threshold_sensitivity   Appendix B
  captions.md                  the caption of each, numbers from this run (from figures/captions.json)

Each figure is copied as PNG and PDF where both exist. Supplement figures (S1, S2) are left out.
Ends with PASS/FAIL lines.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ORDER = [
    ("Fig1_wet_dry_concept", "main", "Figure 1"),
    ("Fig2_detection_concept", "main", "Figure 2"),
    ("Fig3_composite", "main", "Figure 3"),
    ("Fig4_light_response", "main", "Figure 4"),
    ("FigA1_method_example", "appendix", "Figure A1"),
    ("FigA2_timeseries", "appendix", "Figure A2"),
    ("FigA3_model", "appendix", "Figure A3"),
    ("FigA4_all_pulses", "appendix", "Figure A4"),
    ("FigA5_nightly_skill", "appendix", "Figure A5"),
    ("FigB1_threshold_sensitivity", "appendix", "Figure B1"),
]


def run_dir_from_settings() -> Path:
    from recop import paths as P
    from recop import config  # noqa: F401  (sets P.OUT_DIR for a non-default CWD_GAP_FILL variant)
    return P.OUT_DIR


def main(out_arg: str | None = None, run_arg: str | None = None) -> int:
    run_dir = Path(run_arg) if run_arg else run_dir_from_settings()
    fig_dir = run_dir / "figures"
    if not fig_dir.exists():
        raise SystemExit(f"No figures folder at {fig_dir}. Run step 14 first, or pass --run <outputs>/<site>.")
    out = Path(out_arg) if out_arg else fig_dir / "manuscript"
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("*.png")) + list(out.glob("*.pdf")) + list(out.glob("captions.md")):
        old.unlink()

    caps_file = fig_dir / "captions.json"
    caps = json.loads(caps_file.read_text(encoding="utf-8")) if caps_file.exists() else {}

    print(f"run     {run_dir}\nfolder  {out}\n")
    missing, lines = [], ["# Main-text and appendix figures, in manuscript order", ""]
    for k, (stem, sub, label) in enumerate(ORDER, start=1):
        copied = []
        for ext in ("png", "pdf"):
            src = fig_dir / sub / f"{stem}.{ext}"
            if src.exists():
                dst = out / f"{k:02d}_{stem}.{ext}"
                shutil.copy2(src, dst)
                copied.append(ext)
        if copied:
            print(f"  {k:02d}  {label:<10} {stem}  ({', '.join(copied)})")
        else:
            missing.append(stem)
            print(f"  {k:02d}  {label:<10} {stem}  MISSING in figures/{sub}/")
        lines += [f"## {label} ({k:02d}_{stem})", caps.get(stem, "(no caption in figures/captions.json)"), ""]
    (out / "captions.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n{'PASS' if not missing else 'FAIL'}  {len(ORDER) - len(missing)} of {len(ORDER)} figures copied"
          + (f" (missing: {', '.join(missing)})" if missing else ""))
    print(f"{'PASS' if caps else 'FAIL'}  captions.md written" + ("" if caps else " (figures/captions.json not found)"))
    print(f"\nOpen {out}")
    return 0 if not missing and caps else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy the main-text and appendix figures into one folder.")
    ap.add_argument("--out", help="destination folder (default: <outputs>/<site>/figures/manuscript)")
    ap.add_argument("--run", help="run output folder <outputs>/<site> (default: from site_config / RECOP_OUT)")
    a = ap.parse_args()
    sys.exit(main(a.out, a.run))
