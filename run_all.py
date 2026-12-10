"""
run_all.py - run the whole RecoP pipeline for the site in site_config.py.

Press F5 in Spyder (or: python run_all.py). Stops at the first step that fails and says which.
Results: <OUTPUT_DIR>/<SITE_ID>/  - open report.html first.

  00 prepare site data          06 skill (nightly R², vs Reichstein 2005 and FluxPulse)
  01 detect pulses              07 carbon missed by Reichstein 2005
  02 rain-onset cross-check     08 one figure per pulse
  03 onset alignment check      09-12 FluxPulse comparisons and GPP light-response check
  04 baseline (B_mc)            13 sensitivity to the rain trigger (slowest)
  05 R_eco(p) pulse term        14 figures, 15 tables + report.html

Figures for the paper, in manuscript order with captions: <OUTPUT_DIR>/<SITE_ID>/figures/manuscript/ (written by step 14).

Restart from a later step (earlier outputs must exist): set ONLY_FROM, e.g. "05_".
Leave a step out: add its file name to SKIP. Quick test run: set the environment variable RECOP_FAST=1.
"""
import runpy
import sys
import time
from pathlib import Path

ONLY_FROM = None    # e.g. "05_"
SKIP = []           # e.g. ["13_threshold_sensitivity.py"] (the slowest step)

HERE = Path(__file__).resolve().parent
STEPS_DIR = HERE / "steps"
sys.path.insert(0, str(HERE))


def main(only_from=ONLY_FROM, skip=SKIP):
    steps = sorted(p for p in STEPS_DIR.glob("[0-9][0-9]_*.py") if p.name not in skip)
    if only_from:
        steps = [p for p in steps if p.name >= only_from]
    t_all = time.time()
    for p in steps:
        print(f"\n{'#' * 78}\n# {p.name}\n{'#' * 78}", flush=True)
        t = time.time()
        try:
            runpy.run_path(str(p), run_name="__main__")
        except SystemExit as e:
            if e.code not in (None, 0):
                print(f"\n!! {p.name} stopped: {e.code}")
                raise
        print(f"--- {p.name} done in {(time.time() - t) / 60:.1f} min", flush=True)
    print(f"\nAll {len(steps)} steps done in {(time.time() - t_all) / 60:.1f} min.")


if __name__ == "__main__":
    main()
