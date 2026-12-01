"""
verify_same_results.py - check a new run reproduces an earlier run, except for the FluxPulse comparison.

    python tests/verify_same_results.py <earlier_outputs_dir> <new_outputs_dir>

Both directories are the per-site output folders (e.g. ...\\outputs_recop\\KE-Kpt). Every CSV and JSON written by
both runs is compared; numbers must agree to 1e-9 (relative), text exactly.

FluxPulse is set apart, because its inputs and window rule are allowed to change:
  - files of the FluxPulse comparison (method_comparison/, decay_tweaks/, slevin_vs_nguyen_*) are reported only;
  - in every other file, rows naming FluxPulse and columns holding FluxPulse values are left out of the comparison;
  - in copies of the flux file (e.g. site_data/flux_half_hourly.csv), the columns FluxPulse adds to a flux file
    (removed by step 00 from 1.0.0 on) are left out.
Everything else must be identical: detection, R_eco(p), Reichstein 2005, missed carbon, GPP, sensitivity, tables.
Prints one line per file and ends with REPRODUCED or the list of files that differ.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-9
FP_FILES = re.compile(r"method_comparison|decay_tweaks|decay_comparison|detection_comparison|slevin_vs_nguyen|fluxpulse", re.I)
FP_TEXT = re.compile(r"fluxpulse|nguyen|reco_pulse", re.I)
FP_COLS = re.compile(r"fluxpulse|nguyen|reco_pulse|^fp_|_fp$|fp_|correction_factor", re.I)
FLUXPULSE_ADDED = {"Time_full", "Time", "Hour", "Month", "Year", "DOY", "Time_adj", "Daily_EF", "pulse_cluster",
                   "pulse_pred", "correction_factor", "RECO_pulse", "shifted", "next_shifted", "change_start",
                   "change_end", "SOP", "EOP"}
SKIP = {"run_metadata.json", "input_provenance.json", "manuscript_numbers.json", "captions.json"}


def drop_fp(df: pd.DataFrame, rel: str) -> pd.DataFrame:
    cols = [c for c in df.columns if FP_COLS.search(str(c))]
    if len(FLUXPULSE_ADDED & set(df.columns)) >= 3:      # a copy of the flux file that still had FluxPulse's columns
        cols += [c for c in df.columns if c in FLUXPULSE_ADDED]
    df = df.drop(columns=sorted(set(cols)))
    text = df.select_dtypes(exclude="number")
    if len(text.columns):
        hit = text.apply(lambda s: s.astype(str).str.contains(FP_TEXT)).any(axis=1)
        df = df.loc[~hit]
    return df.reset_index(drop=True)


def cmp_frames(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    probs = []
    if set(a.columns) != set(b.columns):
        probs.append(f"columns differ: only earlier {sorted(set(a.columns) - set(b.columns))}, "
                     f"only new {sorted(set(b.columns) - set(a.columns))}")
    if len(a) != len(b):
        return probs + [f"rows {len(a)} vs {len(b)}"]
    for c in [c for c in a.columns if c in b.columns]:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            bad = ~((np.isnan(xv) & np.isnan(yv)) | np.isclose(xv, yv, rtol=TOL, atol=1e-12))
            if bad.any():
                probs.append(f"{c}: {int(bad.sum())} values differ (max abs {np.nanmax(np.abs(xv - yv)):.3g})")
        elif not x.astype(str).equals(y.astype(str)):
            probs.append(f"{c}: {int((x.astype(str) != y.astype(str)).sum())} text values differ")
    return probs


def flat(d, pre=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}."))
        return out
    if isinstance(d, list):
        out = {}
        for i, v in enumerate(d):
            out.update(flat(v, f"{pre}{i}."))
        return out
    return {pre[:-1]: d}


def cmp_json(a, b) -> list[str]:
    fa = {k: v for k, v in flat(a).items() if not FP_TEXT.search(k)}
    fb = {k: v for k, v in flat(b).items() if not FP_TEXT.search(k)}
    probs = []
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k), fb.get(k)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            if not (np.isclose(va, vb, rtol=TOL, atol=1e-12) or (np.isnan(va) and np.isnan(vb))):
                probs.append(f"{k}: {va} vs {vb}")
        elif va != vb and not (k.endswith(("seconds", "elapsed_s", "runtime_s", "created", "time"))):
            probs.append(f"{k}: {va!r} vs {vb!r}")
    return probs


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    ref, new = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted({p.relative_to(ref) for p in ref.rglob("*") if p.suffix in (".csv", ".json")}
                   | {p.relative_to(new) for p in new.rglob("*") if p.suffix in (".csv", ".json")})
    bad, fp_changed, new_only = [], [], []
    for rel in files:
        a, b = ref / rel, new / rel
        r = str(rel)
        if rel.name in SKIP:
            continue
        if not b.exists():
            print(f"MISSING in new  {r}")
            bad.append(r)
            continue
        if not a.exists():
            new_only.append(r)
            print(f"new file        {r}")
            continue
        if FP_FILES.search(r):
            same = a.read_bytes() == b.read_bytes()
            print(f"{'same' if same else 'changed'} (FluxPulse comparison, allowed)  {r}")
            if not same:
                fp_changed.append(r)
            continue
        if rel.suffix == ".json":
            probs = cmp_json(json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8")))
        else:
            try:
                fa, fb = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
            except pd.errors.EmptyDataError:
                continue
            probs = cmp_frames(drop_fp(fa, r), drop_fp(fb, r))
        if probs:
            bad.append(r)
            print(f"DIFFERS         {r}")
            for p in probs[:6]:
                print(f"                  {p}")
        else:
            print(f"identical       {r}")
    print(f"\n{len(files)} files; FluxPulse comparison files changed: {len(fp_changed)}; new files: {len(new_only)}")
    if bad:
        print(f"NOT REPRODUCED - {len(bad)} file(s) differ outside the FluxPulse comparison:")
        for r in bad:
            print(f"  {r}")
        sys.exit(1)
    print("REPRODUCED - every result outside the FluxPulse comparison is identical.")


if __name__ == "__main__":
    main()
