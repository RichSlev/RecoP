"""
07_missed_carbon.py - pipeline step 7: the respiration the temperature-only partitioning (Reichstein 2005) misses
inside rain pulses.

  missed       sum over every half-hour inside the pulse windows (SOP -> EOP, day and night) of
               R_eco(p) - Reichstein 2005, in g C m-2. R_eco(p) = RECO_P_UNSEEN (each pulse predicted without it).
  total        sum of Reichstein 2005 (RECO_NT_VUT_REF) over the whole record, every half-hour.
  % missed     missed / total x 100; also per year and per pulse (% of Reichstein inside that window).
Half-hours without Reichstein or R_eco(p) count as 0 missed (reported per year and per pulse as coverage).
Daytime values inside a window are the night-trained pulse term carried through the day (see step 05).

Writes <outputs>/<site>/missed_carbon/:
  missed_carbon_summary.csv   record length, totals, % missed, median per pulse
  missed_by_year.csv          per year: Reichstein total, missed, % missed, Reichstein coverage
  missed_per_pulse.csv        per pulse: missed, Reichstein in the window, % of window, coverage
  missed_per_pulse.png        missed CO2 per pulse
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import baseline as M  # noqa: E402
from recop import paths as P  # noqa: E402
from recop.config import PATHS, banner  # noqa: E402
from recop.carbon import missed_carbon  # noqa: E402
from recop.style import MODEL, apply_style, save_png  # noqa: E402


def main():
    banner("Step 7: carbon missed by Reichstein 2005 inside rain pulses")
    out = PATHS["carbon_dir"]
    out.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(PATHS["reco_p_csv"], parse_dates=["TIMESTAMP_START"]).set_index("TIMESTAMP_START")
    flux = M.load_fluxnet(P.FLUXNET_CSV).set_index("timestamp")
    pul = M.load_pulses(PATHS["pulses_csv"])
    if "RECO_NT_VUT_REF" not in flux or flux["RECO_NT_VUT_REF"].isna().all():
        print("RECO_NT_VUT_REF not in the flux file - missed carbon not computed.")
        return
    reich = flux["RECO_NT_VUT_REF"].reindex(r.index)
    summ, yrs, per = missed_carbon(r.index, r["RECO_P_UNSEEN"], reich, pul)
    summ.to_csv(out / "missed_carbon_summary.csv", index=False)
    yrs.to_csv(out / "missed_by_year.csv")
    per.to_csv(out / "missed_per_pulse.csv", index=False)

    s = summ.iloc[0]
    print(f"Record: {s.record_start} -> {s.record_end} ({s.years:.1f} years), {int(s.n_pulses)} pulses")
    print(f"Reichstein 2005 respiration, whole record:     {s.reichstein_total_gC_m2:8.1f} g C m-2")
    print(f"Missed inside pulses (R_eco(p) - Reichstein):  {s.missed_gC_m2:8.1f} g C m-2")
    print(f"  = {s.pct_of_record:.1f} % of all respiration in the record")
    print(f"  = {s.pct_of_windows:.0f} % on top of Reichstein 2005 inside the pulse windows (pooled)")
    print(f"  = {s.mean_pct_per_pulse:.0f} % mean per pulse; median {s.median_missed_per_pulse_gC_m2:.1f} g C m-2 per pulse")
    print("\nPer year:")
    print(yrs.to_string(float_format=lambda v: f"{v:.1f}"))
    print("\nPer pulse:")
    print(per.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    apply_style(1.2)
    fig, ax = plt.subplots(figsize=(17 / 2.54, 6 / 2.54))
    ax.bar(per["pulse_id"].astype(str), per["missed_gC_m2"], color=MODEL)
    ax.axhline(0, color="#6F7C78", lw=0.6)
    ax.set(xlabel="Pulse", ylabel="Missed by Reichstein 2005 (g C m$^{-2}$)")
    ax.set_title(f"{s.missed_gC_m2:.1f} g C m$^{{-2}}$ in {int(s.n_pulses)} pulses = {s.pct_of_record:.1f}% of record "
                 "respiration", loc="left")
    png = save_png(fig, out / "missed_per_pulse.png", 300, pdf=True)
    print(f"\nSaved: {out}  ({png.name})")


if __name__ == "__main__":
    main()
