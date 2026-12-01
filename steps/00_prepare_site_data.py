"""
00_prepare_site_data.py - read the site's raw files (site_config.py) and write standardised copies.

  flux_half_hourly.csv   the FLUXNET file with the model's soil sensors under the names the pipeline
                         uses (TS_F_MDS_3, SWC_F_MDS_3, SWC_F_MDS_2, TS_F_MDS_5 + _QC) and any
                         site_config.RENAME applied. Values are copied unchanged (-9999 = missing).
  rain_half_hourly.csv   datetime + P_RAIN_1_1_1 (mm per half-hour) from the tower gauge
  site_data_check.txt    what was found: record length, missing data per column, rain total
  input_provenance.json  the flux file used: name, size, SHA-256, rows, and any columns removed (below)

Input guard: a FLUXNET file that has already been through FluxPulse carries FluxPulse's own columns (Time, Hour,
Daily_EF, pulse_cluster, RECO_pulse, ...). None of them is a FLUXNET variable and the pipeline uses none of them;
they are removed (and listed in site_data_check.txt), so only the FLUXNET columns go on. Duplicate timestamps with
different values stop the run.

Stops with a clear message if a required column is missing.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import paths as P  # noqa: E402
C = P.C

# Internal name -> role in site_config.SOIL
SOIL_TARGETS = {"soil_temperature": "TS_F_MDS_3", "soil_water": "SWC_F_MDS_3",
                "soil_water_check": "SWC_F_MDS_2", "soil_temperature_check": "TS_F_MDS_5"}
REQUIRED = ["TIMESTAMP_START", "NEE_VUT_REF", "NEE_VUT_REF_QC", "NIGHT", "LE_CORR", "LE_F_MDS_QC",
            "TS_F_MDS_3", "TS_F_MDS_3_QC", "SWC_F_MDS_3", "SWC_F_MDS_3_QC",
            "SWC_F_MDS_2", "SWC_F_MDS_2_QC", "TS_F_MDS_5", "TS_F_MDS_5_QC"]
OPTIONAL = {"RECO_NT_VUT_REF": "comparison with the standard night-time method",
            "GPP_DT_VUT_REF": "GPP light-response check (step 10)",
            "PPFD_IN": "GPP light-response check (step 10)",
            "P_F": "ERA5 rain (gauge-gap fill option)",
            "P_ERA": "ERA5 rain (rain support of FluxPulse windows)"}
GAUGE_COL = "P_RAIN_1_1_1"
MISSING = -9999
# columns FluxPulse adds to a FLUXNET file (none exists in a FLUXNET FULLSET release)
FLUXPULSE_COLUMNS = ["Time_full", "Time", "Hour", "Month", "Year", "DOY", "Time_adj", "Daily_EF", "pulse_cluster",
                     "pulse_pred", "correction_factor", "RECO_pulse", "shifted", "next_shifted", "change_start",
                     "change_end", "SOP", "EOP"]


def strip_fluxpulse_columns(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Remove FluxPulse's own columns; stop on duplicate timestamps that carry different values."""
    removed = [c for c in FLUXPULSE_COLUMNS if c in raw.columns]
    df = raw.drop(columns=removed)
    dup = df["TIMESTAMP_START"].duplicated(keep=False)
    if dup.any():
        if df[dup].drop_duplicates().duplicated("TIMESTAMP_START").any():
            raise SystemExit(f"step 00: {int(dup.sum())} rows share a TIMESTAMP_START with different values "
                             f"in {P.RAW_FLUX_CSV.name} - fix the flux file first.")
        df = df.drop_duplicates()
    return df, removed


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def auto_soil(df: pd.DataFrame) -> dict:
    """SOIL = None: the shallowest (lowest-numbered) gap-filled soil temperature and water columns, and the next
    ones as the check probes (the same probe if the file has only one)."""
    def depths(prefix):
        out = []
        for c in df.columns:
            if c.startswith(prefix) and c[len(prefix):].isdigit():
                v = df[c].replace(MISSING, np.nan)
                if v.notna().mean() > 0.5:
                    out.append(int(c[len(prefix):]))
        return sorted(out)
    ts, swc = depths("TS_F_MDS_"), depths("SWC_F_MDS_")
    if not ts or not swc:
        raise SystemExit("step 00: SOIL = None but no TS_F_MDS_n / SWC_F_MDS_n columns with data were found "
                         "(set site_config.SOIL)")
    soil = {"soil_temperature": f"TS_F_MDS_{ts[0]}", "soil_water": f"SWC_F_MDS_{swc[0]}",
            "soil_water_check": f"SWC_F_MDS_{swc[1] if len(swc) > 1 else swc[0]}",
            "soil_temperature_check": f"TS_F_MDS_{ts[1] if len(ts) > 1 else ts[0]}"}
    print(f"step 00: SOIL = None -> using {soil}")
    return soil


def standardise_flux(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns={v: k for k, v in (getattr(C, "RENAME", None) or {}).items()})
    out = df.copy()
    soil = C.SOIL if getattr(C, "SOIL", None) else auto_soil(df)
    for role, target in SOIL_TARGETS.items():
        src = soil[role]
        if src not in df.columns:
            raise SystemExit(f"step 00: site_config.SOIL['{role}'] = '{src}' is not a column of {P.RAW_FLUX_CSV.name}")
        if src != target:
            out[target] = df[src]
            out[target + "_QC"] = df[src + "_QC"] if src + "_QC" in df else 0
        elif target + "_QC" not in df:
            out[target + "_QC"] = 0
    return out


def rain_series(flux: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(flux["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")
    rain = getattr(C, "RAIN", None)
    if rain is None or rain.get("file") is None:
        col = (rain or {}).get("rain_column", "P")
        if col not in flux:
            raise SystemExit(f"step 00: rain column '{col}' not in the flux file (set site_config.RAIN)")
        r = flux[col].where(flux[col] != MISSING)
        return pd.DataFrame({"datetime": ts, GAUGE_COL: r.to_numpy(float)})
    g = pd.read_csv(P.RAW_RAIN_CSV, usecols=[C.RAIN["time_column"], C.RAIN["rain_column"]])
    g = g.rename(columns={C.RAIN["time_column"]: "datetime", C.RAIN["rain_column"]: GAUGE_COL})
    g["datetime"] = pd.to_datetime(g["datetime"])
    return g


def main():
    print(f"Step 00: preparing {P.SITE_ID} ({P.SITE_NAME})")
    if P.RAW_FLUX_CSV is None or not P.RAW_FLUX_CSV.exists():
        raise SystemExit(f"step 00: flux file not found: {P.RAW_FLUX_CSV or f'no FLX_{P.SITE_ID}_*FULLSET_HH_*.csv'}"
                         f"\n(check site_config.DATA_ROOT and FLUX_FILE)")
    raw = pd.read_csv(P.RAW_FLUX_CSV)
    n_raw, n_cols_raw = len(raw), raw.shape[1]
    raw, removed = strip_fluxpulse_columns(raw)
    flux = standardise_flux(raw)
    miss = [c for c in REQUIRED if c not in flux]
    if miss:
        raise SystemExit(f"step 00: required column(s) missing: {miss}\n"
                         "(map them with site_config.SOIL or site_config.RENAME)")
    rain = rain_series(flux)
    P.SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    flux.to_csv(P.FLUXNET_CSV, index=False)
    rain.to_csv(P.GAUGE_CSV, index=False)

    prov = {"flux_file": str(P.RAW_FLUX_CSV), "bytes": P.RAW_FLUX_CSV.stat().st_size, "sha256": sha256(P.RAW_FLUX_CSV),
            "rows_in_file": n_raw, "columns_in_file": n_cols_raw, "rows_used": len(raw),
            "fluxpulse_columns_removed": removed}
    (P.SITE_DATA_DIR / "input_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    ts = pd.to_datetime(flux["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")
    lines = [f"Site {P.SITE_ID} - {P.SITE_NAME}",
             f"Flux file: {P.RAW_FLUX_CSV}",
             f"  SHA-256 {prov['sha256']}",
             *([f"  WARNING: this file has already been through FluxPulse; its columns {removed} were removed "
                "(the FLUXNET columns are used unchanged). Use the original FLUXNET file if you have it."]
               if removed else []),
             f"Record: {ts.min():%Y-%m-%d} to {ts.max():%Y-%m-%d}, {len(flux):,} half-hours",
             f"Rain: {np.nansum(rain[GAUGE_COL]):.0f} mm in total; {rain[GAUGE_COL].isna().mean():.1%} of half-hours missing",
             "", "Missing (-9999 or empty) per column used by the model:"]
    for c in REQUIRED[1:]:
        v = flux[c].replace(MISSING, np.nan)
        lines.append(f"  {c:18s} {v.isna().mean():6.1%}")
    nee_meas = ((flux["NIGHT"] == 1) & (flux["NEE_VUT_REF_QC"] == 0) & (flux["NEE_VUT_REF"] != MISSING)).sum()
    lines.append(f"\nMeasured (QC 0) night NEE half-hours: {nee_meas:,}")
    for c, why in OPTIONAL.items():
        lines.append(f"{'found  ' if c in flux else 'MISSING'} {c:16s} ({why})")
    lines.append(f"FluxPulse comparison: {'on' if P.HAS_FLUXPULSE else 'off (site_config.COMPARE_NGUYEN / FLUXPULSE)'}")
    (P.SITE_DATA_DIR / "site_data_check.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved: {P.FLUXNET_CSV}\n       {P.GAUGE_CSV}")


if __name__ == "__main__":
    main()
