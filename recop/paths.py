"""
recop.paths - where the pipeline reads and writes, from site_config.py. Nothing to edit here.

Raw inputs are read once by step 00, which writes standardised copies (FLUXNET column names, one rain series)
to <OUTPUT_DIR>/<SITE_ID>/site_data/. Every later step reads those copies.

Environment variables (for other sites and tests):
  RECOP_SITE_CONFIG   path of another site_config file
  RECOP_DATA_ROOT     overrides site_config.DATA_ROOT
  RECOP_OUT           overrides site_config.OUTPUT_DIR

Run this file to check what it finds:  python -m recop.paths
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load_config():
    """site_config.py, or the file named by RECOP_SITE_CONFIG."""
    alt = os.environ.get("RECOP_SITE_CONFIG")
    if not alt:
        import site_config
        return site_config
    spec = importlib.util.spec_from_file_location("site_config", alt)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["site_config"] = mod
    return mod


C = _load_config()

SITE_ID = C.SITE_ID
SITE_NAME = getattr(C, "SITE_NAME", C.SITE_ID)
ROOT = Path(os.environ.get("RECOP_DATA_ROOT", C.DATA_ROOT))


def _p(rel):
    return None if rel is None else (Path(rel) if Path(rel).is_absolute() else ROOT / rel)


def find_flux_file() -> Path | None:
    """site_config.FLUX_FILE, or (if None) the FLUXNET FULLSET half-hourly file of SITE_ID under DATA_ROOT,
    e.g. FLX_KE-Kpt_FLUXNET2015_FULLSET_HH_2018-2024_1-4.csv."""
    if getattr(C, "FLUX_FILE", None):
        return _p(C.FLUX_FILE)
    if not ROOT.exists():
        return None
    hits = sorted(ROOT.rglob(f"FLX_{SITE_ID}_*FULLSET_H[HR]_*.csv"))
    return hits[-1] if hits else None


RAW_FLUX_CSV = find_flux_file()
RAW_RAIN_CSV = _p((getattr(C, "RAIN", None) or {}).get("file"))

OUT_BASE = OUT_DIR = Path(os.environ.get("RECOP_OUT", getattr(C, "OUTPUT_DIR", ROOT / "outputs"))) / SITE_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)
SITE_DATA_DIR = OUT_BASE / "site_data"

# standardised inputs written by step 00 (all later steps read these)
FLUXNET_CSV = SITE_DATA_DIR / "flux_half_hourly.csv"
GAUGE_CSV = SITE_DATA_DIR / "rain_half_hourly.csv"      # columns: datetime, P_RAIN_1_1_1

# FluxPulse (Nguyen et al. 2025): precomputed outputs, used only if COMPARE_NGUYEN is True
COMPARE_NGUYEN = bool(getattr(C, "COMPARE_NGUYEN", True))
_fp = getattr(C, "FLUXPULSE", None) or {}
HAS_FLUXPULSE = COMPARE_NGUYEN and bool(_fp)
FLUXPULSE_RECO_CSV = _p(_fp.get("reco_csv"))
FLUXPULSE_WINDOWS_CSV = _p(_fp.get("windows_csv"))
FLUXPULSE_DF_PULSE_CSV = _p(_fp.get("df_pulse_csv"))
FLUXPULSE_RF_MODEL = _p(_fp.get("rf_model"))

print(f"[recop] site {SITE_ID}  data {ROOT}  ->  outputs {OUT_DIR}")


def require_fluxpulse(step: str) -> None:
    """Steps that only compare with FluxPulse call this first: without FluxPulse they stop cleanly."""
    if not HAS_FLUXPULSE:
        print(f"{step}: COMPARE_NGUYEN = False (or FLUXPULSE = None) in site_config.py - FluxPulse comparison skipped.")
        raise SystemExit(0)
    missing = [p for p in (FLUXPULSE_RECO_CSV, FLUXPULSE_WINDOWS_CSV) if p is not None and not p.exists()]
    if missing:
        raise SystemExit(f"{step}: FluxPulse file(s) not found: {', '.join(map(str, missing))} "
                         f"(fix site_config.FLUXPULSE or set COMPARE_NGUYEN = False)")


def describe() -> None:
    print(f"site      {SITE_ID} - {SITE_NAME}\ndata      {ROOT}\noutputs   {OUT_DIR}")
    print(f"FluxPulse comparison: {'on' if HAS_FLUXPULSE else 'off'}")
    for name in ("RAW_FLUX_CSV", "RAW_RAIN_CSV", "FLUXPULSE_RECO_CSV", "FLUXPULSE_WINDOWS_CSV",
                 "FLUXPULSE_DF_PULSE_CSV", "FLUXPULSE_RF_MODEL"):
        p = globals()[name]
        if p is not None:
            print(f"{'OK     ' if p.exists() else 'MISSING'}  {name:24s} {p}")
        elif name == "RAW_FLUX_CSV":
            print(f"MISSING  RAW_FLUX_CSV             no FLX_{SITE_ID}_*FULLSET_HH_*.csv under {ROOT}")


if __name__ == "__main__":
    describe()
