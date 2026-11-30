# Run RecoP on a site

## 1. Get the data

Download the site's FLUXNET (ONEFlux) **FULLSET half-hourly** file, e.g. `FLX_US-SRM_FLUXNET2015_FULLSET_HH_2004-2014_1-4.csv`, from the FLUXNET data portal, and put it anywhere under one folder (your `DATA_ROOT`).

What RecoP reads from it:

| Needed | FLUXNET name | Notes |
|---|---|---|
| Time | `TIMESTAMP_START` | `YYYYMMDDHHMM` |
| NEE and its QC flag | `NEE_VUT_REF`, `NEE_VUT_REF_QC` | only QC 0 (measured) is fitted and scored |
| Night flag | `NIGHT` | 1 = night |
| Latent heat (energy-balance corrected) + QC | `LE_CORR`, `LE_F_MDS_QC` | ET for pulse confirmation |
| Shallow soil temperature and water + QC | `TS_F_MDS_n`, `SWC_F_MDS_n` | the model's drivers; picked automatically (shallowest) |
| A second soil temperature and water probe + QC | `TS_F_MDS_m`, `SWC_F_MDS_m` | only to screen bad soil data (the same probe if there is one) |
| Rain from the tower gauge | `P` | ERA5 rain (`P_F`) is too smooth to time a rain onset |
| *Comparison* | `RECO_NT_VUT_REF` | Reichstein 2005: the skill (step 06) and missed carbon (step 07) need it |
| *Optional* | `GPP_DT_VUT_REF`, `PPFD_IN`, `P_F` | GPP light-response check, gauge-gap fill |

## 2. Fill in `site_config.py`

1. **`SITE_ID`** (the FLUXNET code) and **`SITE_NAME`**.
2. **`DATA_ROOT`**: the folder that holds the file. **`OUTPUT_DIR`**: where results go.
3. **`COMPARE_NGUYEN`**: `True` and the FluxPulse file paths if you have FluxPulse outputs for the site, else `False`.
4. **`FLUX_FILE = None`**: RecoP finds `FLX_<SITE_ID>_*FULLSET_HH_*.csv` under `DATA_ROOT`. Give a path only for a non-standard file.
5. **`RAIN = None`**: rain from `P`. Give `{"file": ..., "time_column": ..., "rain_column": ...}` for a separate gauge file.
6. **`SOIL = None`**: the shallowest soil probes. Give the four columns yourself if the shallowest is unreliable.
7. **`RENAME`**: only if your columns are not named as in FLUXNET, e.g. `{"NEE_VUT_REF": "NEE"}`.

Keep several sites side by side: copy `site_config.py` to e.g. `site_configs/US-SRM.py` and set the environment variable `RECOP_SITE_CONFIG` to that file before running.

## 3. Run

Press F5 on `run_all.py` (or `python run_all.py`). Step 00 stops early with a clear message if a column is missing, and writes `site_data/site_data_check.txt` with how much of each column is missing. Check what it found: `python -m recop.paths`.

## 4. Check before you trust the numbers

1. `report.html`, section 1: is the record length right, and how many measured (QC 0) night-time NEE half-hours are there?
2. `pulse_figures/`: look at **every** pulse. Does R_eco(p) (each pulse predicted without it) follow the measured night NEE?
3. `tables/Table2_event_funnel.csv`: are the pulses plausible (rain on dry soil, a clear ET response)?
4. `skill/skill_nightly.csv`: R_eco(p) vs Reichstein 2005, whole record and pulse windows.
5. `tables/TableB1_threshold_sensitivity.csv`: are the results stable across rain triggers?

**Few pulses.** With fewer than about 5 pulses the leave-one-pulse-out fits rest on very little data; report the pulse-window scores with that caveat. **Humid sites.** If no rain falls on dry soil, step 01 finds no pulses and R_eco(p) equals the baseline.

## Settings that stay fixed

The rain trigger (5 mm / 6 h), the dryness test (≥ running median of the deficit clock), the ET test (95th percentile of a background null) and every model setting stay fixed, so results are comparable between sites. They are at the top of `steps/01_detect_pulses.py`, in `recop/baseline.py` and in `recop/pulse_model.py`. If you change one, say so when you report results (and add it to `docs/MODEL_VERSIONS.md`). Appendix B (step 13) shows how much the rain trigger matters.
