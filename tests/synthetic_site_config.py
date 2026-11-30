"""site_config for the synthetic test site (tests/make_synthetic_site.py). Used via RECOP_SITE_CONFIG."""
import os
from pathlib import Path

SITE_ID = "SYN-Test"
SITE_NAME = "Synthetic dryland site (code test only)"
DATA_ROOT = Path(os.environ.get("RECOP_DATA_ROOT", Path(__file__).resolve().parent / "synthetic_site_data"))
OUTPUT_DIR = Path(os.environ.get("RECOP_OUT", DATA_ROOT / "outputs"))
FLUX_FILE = "flux.csv"
RAIN = {"file": "gauge.csv", "time_column": "datetime", "rain_column": "rain_mm"}
SOIL = {"soil_temperature": "TS_F_MDS_3", "soil_water": "SWC_F_MDS_3",
        "soil_water_check": "SWC_F_MDS_2", "soil_temperature_check": "TS_F_MDS_5"}
RENAME = {}
COMPARE_NGUYEN = True
FLUXPULSE = {"reco_csv": "fluxpulse_reco.csv", "windows_csv": "fluxpulse_windows.csv",
             "df_pulse_csv": None, "rf_model": None}
CWD_GAP_FILL = "NONE"
