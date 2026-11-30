# ================================================================
# ONSET <-> RAIN-GAUGE ALIGNMENT CHECK
#
# Pipeline step 3. For each of the confirmed Birch pulses from step 1
# (01_detect_pulses.py), compares the precipitation-based
# `onset` used to anchor start-of-pulse (SOP) placement against the
# nearest-in-time wet-window onset from the independent, precipitation-
# only rain-gauge detector in step 2 (02_rain_onset_crosscheck.py).
#
# Why: step 1's own onset comes from a single-pass backward trace of the
# gauge precipitation record (trace_true_onset(), 6h lookback). Step 2's
# WET_ONSET comes from a separate, more elaborate multi-stage detector
# (30-min refinement, backward/forward expansion allowing one zero-gap
# step, dry-gap merging) on the same underlying gauge record. Agreement
# between the two supports using step 1's onset as a non-circular temporal
# anchor - both for the SOP search window and for the hours_since_onset
# predictor used in the in-pulse Reco model (step 5).
#
# Does not modify any pipeline output - reporting only.
# ================================================================

from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
import sys as _sys; _sys.path.insert(0, str(SCRIPT_DIR.resolve().parent))
from recop import paths as P  # all data/output paths (site_config.py)
import recop.config  # noqa: E402,F401  sets P.OUT_DIR for the active variant (CWD_GAP_FILL)

PULSES_CSV = P.OUT_DIR / "precip_et_pulse_outputs_fluxnet_gauge" / "pulse_events.csv"
RAIN_PULSES_CSV = P.OUT_DIR / "rain_pulse_outputs_fluxnet_gauge" / "pulse_summary.csv"

MATCH_TOLERANCE_DAYS = 3.0  # nearest rain-gauge event must be within this many days to count as "the same event"

OUT_CSV = P.OUT_DIR / "onset_rain_alignment_check.csv"


def main():
    pulses = pd.read_csv(PULSES_CSV, parse_dates=["onset"])
    rain = pd.read_csv(RAIN_PULSES_CSV, parse_dates=["WET_ONSET"])
    rain["WET_ONSET"] = rain["WET_ONSET"].dt.tz_localize(None)  # same local clock as pulses, just strip tz

    rows = []
    for _, row in pulses.iterrows():
        onset = row["onset"]
        gaps = (rain["WET_ONSET"] - onset).abs()
        nearest_idx = gaps.idxmin()
        rain_onset = rain.loc[nearest_idx, "WET_ONSET"]
        gap_hours = (rain_onset - onset).total_seconds() / 3600.0
        matched = abs(gap_hours) <= MATCH_TOLERANCE_DAYS * 24.0

        rows.append({
            "pulse_id": row["pulse_id"],
            "onset": onset,
            "nearest_rain_gauge_onset": rain_onset if matched else pd.NaT,
            "matched": matched,
            "gap_hours": gap_hours if matched else float("nan"),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    pd.set_option("display.width", 160)
    print()
    print(out.to_string(index=False))
    print()
    n_matched = int(out["matched"].sum())
    n_exact = int((out["gap_hours"].abs() < 1e-6).sum())
    print(f"{n_matched}/{len(out)} pulses have a rain-gauge wet-window event within "
          f"{MATCH_TOLERANCE_DAYS:.0f} days; {n_exact} of those agree to the half-hour.")
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
