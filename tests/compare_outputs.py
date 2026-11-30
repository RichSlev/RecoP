"""
compare_outputs.py - check two runs give the same results (every CSV / JSON both runs wrote).

    python tests/compare_outputs.py <reference_outputs_dir> <new_outputs_dir> [--ignore col1,col2]

Numbers must agree to 1e-9 (relative); text and dates must match exactly. Prints one line per file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-9


def cmp_frames(a: pd.DataFrame, b: pd.DataFrame, ignore) -> list[str]:
    probs = []
    a, b = a.drop(columns=[c for c in ignore if c in a]), b.drop(columns=[c for c in ignore if c in b])
    if set(a.columns) != set(b.columns):
        probs.append(f"columns differ: only ref {sorted(set(a.columns) - set(b.columns))}, "
                     f"only new {sorted(set(b.columns) - set(a.columns))}")
    if len(a) != len(b):
        return probs + [f"rows {len(a)} vs {len(b)}"]
    for c in [c for c in a.columns if c in b.columns]:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            bad = ~((np.isnan(xv) & np.isnan(yv)) | np.isclose(xv, yv, rtol=TOL, atol=1e-12))
            if bad.any():
                probs.append(f"{c}: {bad.sum()} values differ (max abs {np.nanmax(np.abs(xv - yv)):.3g})")
        elif not x.astype(str).equals(y.astype(str)):
            probs.append(f"{c}: {(x.astype(str) != y.astype(str)).sum()} text values differ")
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


def main():
    ref, new = Path(sys.argv[1]), Path(sys.argv[2])
    ignore = sys.argv[sys.argv.index("--ignore") + 1].split(",") if "--ignore" in sys.argv else []
    n_ok = n_bad = 0
    for f in sorted(ref.rglob("*")):
        if f.suffix not in (".csv", ".json"):
            continue
        g = new / f.relative_to(ref)
        if not g.exists():
            print(f"ONLY REF  {f.relative_to(ref)}")
            continue
        if f.suffix == ".csv":
            probs = cmp_frames(pd.read_csv(f), pd.read_csv(g), ignore)
        else:
            a, b = flat(json.loads(f.read_text(encoding="utf-8"))), flat(json.loads(g.read_text(encoding="utf-8")))
            probs = []
            for k in sorted(set(a) | set(b)):
                if any(i in k for i in ignore):
                    continue
                va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va is not None and vb is not None:
                    if not np.isclose(va, vb, rtol=TOL, atol=1e-12, equal_nan=True):
                        probs.append(f"{k}: {va} vs {vb}")
                elif va != vb:
                    probs.append(f"{k}: {va!r} vs {vb!r}")
        if probs:
            n_bad += 1
            print(f"DIFFERS   {f.relative_to(ref)}\n          " + "\n          ".join(probs[:8]))
        else:
            n_ok += 1
            print(f"SAME      {f.relative_to(ref)}")
    print(f"\n{n_ok} files identical, {n_bad} differ.")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
