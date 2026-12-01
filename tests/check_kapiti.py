"""
check_kapiti.py - after a KE-Kpt run, check RecoP reproduces the published numbers (the v4 model, Nov 2026).

FluxPulse values are for the official FluxPulse rerun (tools/rerun_fluxpulse.py; FluxPulse commit 8f00ba1) scored in
FluxPulse's own windows (sunrise-to-sunrise days), as from RecoP 1.0.0.

Press F5 after run_all.py (site_config.py = KE-Kpt). Prints PASS / DIFFERS for each number.
Reference: talks/esa2026 in RichSlev/birch-pulse-partitioning (pulse_gam_v4.py, table_v4.py, missed_total.py).
Small differences in the third decimal are fine; bigger ones mean the port changed the method.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import paths as P  # noqa: E402
from recop.config import PATHS  # noqa: E402

EXPECTED = {   # label: (value, tolerance)
    "Confirmed pulses": (14, 0),
    "Nightly R², Reichstein 2005, whole record": (0.670, 0.002),
    "Nightly R², Reichstein 2005, pulse windows": (0.204, 0.002),
    "Nightly R², FluxPulse, whole record": (0.584, 0.002),
    "Nightly R², FluxPulse, pulse windows": (-2.105, 0.01),
    "Nightly R², R_eco(p), whole record": (0.764, 0.002),
    "Nightly R², R_eco(p), pulse windows": (0.616, 0.002),
    "Nightly R², R_eco(p) fully out-of-sample, whole record": (0.687, 0.002),
    "Missed by Reichstein 2005 (g C m-2)": (60.1, 0.15),
    "Missed, % of record respiration": (1.2, 0.05),
    "Missed, median per pulse (g C m-2)": (3.2, 0.1),
}
ROWS = {"Reichstein 2005": "Reichstein 2005 (RECO_NT_VUT_REF)", "FluxPulse": "FluxPulse (Nguyen et al., 2025)",
        "R_eco(p)": "R_eco(p)", "R_eco(p) fully out-of-sample": "R_eco(p), fully out-of-sample"}


def main():
    got = {"Confirmed pulses": len(pd.read_csv(PATHS["pulses_csv"]))}
    if PATHS["skill_csv"].exists():
        sk = pd.read_csv(PATHS["skill_csv"]).set_index("method")
        for short, row in ROWS.items():
            if row in sk.index:
                got[f"Nightly R², {short}, whole record"] = sk.loc[row, "R2 nightly whole record"]
                got[f"Nightly R², {short}, pulse windows"] = sk.loc[row, "R2 nightly pulse windows"]
    f = PATHS["carbon_dir"] / "missed_carbon_summary.csv"
    if f.exists():
        c = pd.read_csv(f).iloc[0]
        got["Missed by Reichstein 2005 (g C m-2)"] = c["missed_gC_m2"]
        got["Missed, % of record respiration"] = c["pct_of_record"]
        got["Missed, median per pulse (g C m-2)"] = c["median_missed_per_pulse_gC_m2"]
    n_bad = 0
    print(f"Site {P.SITE_ID}, outputs {P.OUT_DIR}\n")
    for k, (v, tol) in EXPECTED.items():
        g = got.get(k)
        ok = g is not None and pd.notna(g) and abs(g - v) <= tol
        n_bad += not ok
        print(f"{'PASS   ' if ok else 'DIFFERS'} {k:55s} expected {v:>7}  got {g if g is None else round(float(g), 3)}")
    print("\nREPRODUCED." if n_bad == 0 else f"\n{n_bad} number(s) differ - see the differences above.")


if __name__ == "__main__":
    main()
