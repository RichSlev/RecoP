"""
site_config.py - THE ONLY FILE YOU EDIT TO RUN A SITE.

Set the site code and where its data are, save, then run: python run_all.py
Everything else (detection thresholds, model settings, figures) is fixed so results are comparable between
sites. Full guide: docs/ADD_A_SITE.md.

What you need
  1. The site's FLUXNET / ONEFlux FULLSET half-hourly CSV (FLX_<SITE_ID>_..._FULLSET_HH_....csv), as
     downloaded from FLUXNET. Missing values = -9999.
  2. Rain from the tower's own gauge. The FLUXNET column P is the tower gauge at most sites; a separate
     gauge file can be used instead (ERA5 rain, P_F, is too smooth to time a rain onset).
  3. Optional: FluxPulse (Nguyen et al. 2025) outputs for the site, to compare against.
"""
from pathlib import Path

# =============================================================================
# 1. SITE
# =============================================================================
SITE_ID = "KE-Kpt"                                   # FLUXNET site code
SITE_NAME = "Kapiti, Kenya (semi-arid savanna)"

# Folder that holds the site's data. RECOP_DATA_ROOT overrides it.
DATA_ROOT = Path.home() / "ILRI" / "Partitioning" / "Kapiti-Reco"
# Where results go (one sub-folder per site). RECOP_OUT overrides it.
OUTPUT_DIR = DATA_ROOT / "outputs_recop"

# =============================================================================
# 2. COMPARE WITH FLUXPULSE (Nguyen et al. 2025)?
# =============================================================================
COMPARE_NGUYEN = True        # False = skip every FluxPulse comparison (steps 06, 08, 09, 11, 12)
FIGURE_PULSES = (1, 5, 13)   # pulses shown beside the composite (Fig. 3); None = largest, median, smallest peak

# FluxPulse outputs for the site (paths under DATA_ROOT), made with the official FluxPulse notebook run unchanged by
# tools/rerun_fluxpulse.py (see docs/FLUXPULSE.md). RecoP never runs FluxPulse itself.
FLUXPULSE = {
    "reco_csv": "data/external/fluxpulse/official_rerun/official_KE-Kpt.csv",          # TIMESTAMP_START, RECO_pulse, Time
    "windows_csv": "data/external/fluxpulse/official_rerun/official_windows_KE-Kpt.csv",  # SOP, EOP
    "df_pulse_csv": "data/external/fluxpulse/official_rerun/official_df_pulse_test.csv",  # optional: feature table
    "rf_model": "data/external/fluxpulse/birch_effect_detection",                         # FluxPulse's classifier
}

# =============================================================================
# 3. DATA FILES
# =============================================================================
# None = find FLX_<SITE_ID>_*FULLSET_HH_*.csv anywhere under DATA_ROOT
# KE-Kpt: this copy has been through FluxPulse once; step 00 removes FluxPulse's columns and uses the FLUXNET columns
# unchanged (logged in site_data/input_provenance.json). Replace with the original FLUXNET file when available.
FLUX_FILE = "data/raw/KE-Kpt-bias-correction (1).csv"

# Rain gauge. None = the column P of the flux file.
RAIN = {
    "file": "data/raw/KE_kpt_postprocessed_v2.csv",   # separate gauge file (None -> use the flux file)
    "time_column": "datetime",                        # start of the half-hour, any format pandas reads
    "rain_column": "P_RAIN_1_1_1",                    # mm per half-hour
}

# =============================================================================
# 4. COLUMNS - only if yours differ from FLUXNET
# =============================================================================
# Soil sensors used by the model: the SHALLOWEST reliable probes (the pulse lives near the surface).
# None = pick automatically: the shallowest (lowest-numbered) TS_F_MDS_n / SWC_F_MDS_n, and the next ones
# as the check probes.
SOIL = {
    "soil_temperature": "TS_F_MDS_3",        # baseline GAM
    "soil_water": "SWC_F_MDS_3",             # baseline GAM + moisture corrected baseline
    "soil_water_check": "SWC_F_MDS_2",       # second probe: half-hours where it is <= 0 are dropped
    "soil_temperature_check": "TS_F_MDS_5",  # second probe: its QC flag screens bad soil data
}
# Any other FLUXNET column stored under a different name in your file: {"FLUXNET name": "your name"}
RENAME = {}

# =============================================================================
# 5. OPTIONS (leave as they are unless you know why)
# =============================================================================
# Rain-gauge gaps in the antecedent water-deficit clock: "NONE" = gaps count as no rain;
# "ERA5_SCALED" = gaps filled with FLUXNET P_F scaled to the gauge (deficit clock only, never the trigger).
CWD_GAP_FILL = "NONE"
