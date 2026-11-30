"""
recop.config - fixed run settings and output paths shared by every step. Nothing to edit here (site settings
are in site_config.py).

SOP (start of pulse) = rain onset: no step of detection or windowing reads NEE. NEE is only the
response the Reco model is fitted to and scored against.

CWD_GAP_FILL (site_config.py) decides how rain-gauge gaps enter the antecedent water-deficit clock
(step 01):
  "NONE"        gauge gaps count as zero rain.
  "ERA5_SCALED" gauge gaps are filled with ERA5 rain (FLUXNET P_F) scaled to the gauge
                (scale = gauge total / ERA5 total where both exist). Deficit clock only; rain
                triggers stay gauge-only.
A non-default CWD_GAP_FILL writes every output to <outputs>/<site>/variants/<name>/, so the main
run is never overwritten. The environment variable RECOP_CWD_GAP_FILL overrides site_config.
"""

import json
import os
from pathlib import Path

import numpy as np

from recop import paths as P
C = P.C

DATA_DIR = P.ROOT
FLUXNET_FILE = P.FLUXNET_CSV
GAUGE_SOURCE_CSV = P.GAUGE_CSV

SOP_MODE = "RAIN_ONSET"          # fixed: windows start at rain onset
VALID_SOP_MODES = ("RAIN_ONSET",)


def run_tag_for(sop_mode: str = "RAIN_ONSET") -> str:
    return ""


RUN_TAG = ""

VALID_CWD_GAP_FILL = ("NONE", "ERA5_SCALED")
CWD_GAP_FILL = os.environ.get("RECOP_CWD_GAP_FILL", getattr(C, "CWD_GAP_FILL", "NONE")).strip().upper()
if CWD_GAP_FILL not in VALID_CWD_GAP_FILL:
    raise SystemExit(f"ERROR: CWD_GAP_FILL must be one of {VALID_CWD_GAP_FILL}, got {CWD_GAP_FILL!r}")

# Output variant: the default run writes to <outputs>/<site>/, any other setting to its own folder.
VARIANT = {"NONE": "", "ERA5_SCALED": "cwd_era5"}[CWD_GAP_FILL]
P.OUT_DIR = P.OUT_BASE / "variants" / VARIANT if VARIANT else P.OUT_BASE
P.OUT_DIR.mkdir(parents=True, exist_ok=True)


def cwd_precip(gauge_mm, era5_mm, label: str = "") -> np.ndarray:
    """Rain (mm per half-hour) for the deficit clock, per CWD_GAP_FILL.

    NONE        -> the gauge series unchanged (gaps stay NaN; the clock treats NaN as 0 mm).
    ERA5_SCALED -> gauge gaps filled with ERA5 x scale, scale = gauge / ERA5 total over
                   half-hours where both exist. Writes the scale and fill amounts to
                   <OUT_DIR>/cwd_gap_fill<label>.json for the Methods.
    """
    gauge = np.asarray(gauge_mm, dtype=float)
    if CWD_GAP_FILL == "NONE":
        return gauge
    era5 = np.asarray(era5_mm, dtype=float)
    both = np.isfinite(gauge) & np.isfinite(era5)
    scale = float(gauge[both].sum() / era5[both].sum())
    fill = ~np.isfinite(gauge) & np.isfinite(era5)
    out = gauge.copy()
    out[fill] = era5[fill] * scale
    info = {
        "CWD_GAP_FILL": CWD_GAP_FILL,
        "scale_gauge_over_era5": scale,
        "n_halfhours_overlap": int(both.sum()),
        "n_halfhours_filled": int(fill.sum()),
        "n_halfhours_still_missing": int((~np.isfinite(out)).sum()),
        "rain_mm_gauge": float(np.nansum(gauge)),
        "rain_mm_added_by_fill": float(out[fill].sum()),
    }
    (P.OUT_DIR / f"cwd_gap_fill{label}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"CWD_GAP_FILL = ERA5_SCALED: scale {scale:.3f} (from {info['n_halfhours_overlap']:,} overlapping "
          f"half-hours); {info['n_halfhours_filled']:,} gauge-gap half-hours filled, adding "
          f"{info['rain_mm_added_by_fill']:.0f} mm to the {info['rain_mm_gauge']:.0f} mm the gauge recorded.")
    return out


def paths_for(sop_mode: str = "RAIN_ONSET", precip_source: str = "gauge", out_dir=None) -> dict:
    """All output paths of one run (in out_dir, default: the active P.OUT_DIR)."""
    tag = run_tag_for(sop_mode)
    base = Path(out_dir) if out_dir is not None else P.OUT_DIR
    pulse_dir = base / f"precip_et_pulse_outputs_fluxnet_{precip_source}{tag}"
    return {
        "tag": tag,
        # step 1
        "pulse_dir": pulse_dir,
        "pulses_csv": pulse_dir / "pulse_events.csv",
        "unconfirmed_csv": pulse_dir / "unconfirmed_rain_events.csv",
        "pet_method_csv": base / f"pulse_events_PET_method_{precip_source}{tag}.csv",
        # step 4
        "baseline_csv": base / f"reco_baseline{tag}.csv",
        "baseline_metrics_json": base / f"reco_baseline_metrics{tag}.json",
        "baseline_model_pkl": base / f"reco_baseline_model{tag}.pkl",
        # step 5
        "reco_p_csv": base / f"reco_p{tag}.csv",
        "reco_p_html": base / f"reco_p{tag}.html",
        "inpulse_metrics_json": base / f"reco_p_metrics{tag}.json",
        "inpulse_spec_csv": base / f"reco_p_model_specs{tag}.csv",
        "inpulse_lopo_csv": base / f"reco_p_per_pulse{tag}.csv",
        "pulse_co2_csv": base / f"reco_pulse_co2_per_event{tag}.csv",
        "curves_csv": base / f"reco_p_curves{tag}.csv",
        "reco_scores_csv": base / f"reco_scores_measured_nights{tag}.csv",
        "reco_shape_png": base / f"reco_pulse_shape{tag}.png",
        # step 6
        "skill_dir": base / "skill",
        "skill_csv": base / "skill" / f"skill_nightly{tag}.csv",
        # step 7
        "carbon_dir": base / "missed_carbon",
        # step 8
        "pulse_fig_dir": base / "pulse_figures",
        "reco_pulses_png": base / "pulse_figures" / f"all_pulses{tag}.png",
        # step 9
        "whole_record_csv": base / f"slevin_vs_nguyen_whole_record_table{tag}.csv",
        "bootstrap_csv": base / f"slevin_vs_nguyen_bootstrap_differences{tag}.csv",
        "gap_breakdown_csv": base / f"whole_record_training_gap_breakdown{tag}.csv",
        "pulse_comparison_csv": base / f"slevin_vs_nguyen_pulse_comparison{tag}.csv",
        "residual_csv": base / f"slevin_vs_nguyen_residuals_per_pulse{tag}.csv",
        "shape_png": base / f"slevin_vs_nguyen_pulse_shapes{tag}.png",
        "nguyen_only_csv": base / f"slevin_vs_nguyen_nguyen_only_pulses{tag}.csv",
        "slevin_only_csv": base / f"slevin_vs_nguyen_slevin_only_pulses{tag}.csv",
    }


PATHS = paths_for()

# Third-party FluxPulse (Nguyen et al. 2025) outputs (None when site_config.FLUXPULSE is None)
NGUYEN_SOP_EOP_CSV = P.FLUXPULSE_WINDOWS_CSV
NGUYEN_RECO_CSV = P.FLUXPULSE_RECO_CSV
NGUYEN_DF_PULSE_CSV = P.FLUXPULSE_DF_PULSE_CSV


def banner(script_name: str) -> None:
    print("=" * 70)
    print(f"{script_name}   site {P.SITE_ID}   SOP = rain onset")
    print(f"CWD_GAP_FILL = {CWD_GAP_FILL}   (outputs in {P.OUT_DIR})")
    print("=" * 70)
