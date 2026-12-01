"""
rerun_fluxpulse.py - run FluxPulse (Nguyen et al., 2025) on this site with the OFFICIAL notebook, unchanged.

Source: github.com/ngocnguyen99/FluxPulse, scripts/Application-new-site-RF-Aug252026.ipynb, cloned next to the
RecoP folder (..\\FluxPulse) or wherever RECOP_FLUXPULSE_REPO points. FluxPulse's code and classifier are not part of
RecoP (FluxPulse carries no licence); this tool only runs your own copy of them.

The notebook's code cells are read from the .ipynb file and executed in order, in one namespace, exactly as
Jupyter would run them top to bottom. The only changes, all printed and logged:
  1. the classifier path in load("...")            -> this site's birch_effect_detection (site_config.FLUXPULSE)
  2. file_path = '...' and site_name = ##...         -> this site's FLUXNET FULLSET file and SITE_ID
  3. Ngoc's Box folder (/Users/ngocnguyen/...Box-Box/) -> fluxpulse_rerun/box/ (same sub-folders, created first)
Plots go to the Agg backend (no windows); open figures are closed after each cell.

Two runs of the bias correction are saved:
  official : cells 0-10 top to bottom. Cell 9 (the old correction) has no imports of curve_fit / t, so in a fresh
             run it stops at its first line and prints "... bias-correction fails"; cell 10 (the corrected
             version) then does the correction. This is what the published notebook produces.
  legacy   : cell 9 run once with `from scipy.optimize import curve_fit; from scipy.stats import t` added in front,
             i.e. the old correction as it would run in a session where those were imported. Saved only to see
             whether the existing FluxPulse outputs came from it.

Outputs (<DATA_ROOT>/data/external/fluxpulse/official_rerun/, the folder site_config.FLUXPULSE points at):
  official_KE-Kpt.csv, official_windows_KE-Kpt.csv, official_df_pulse_test.csv
  legacy_cell9_KE-Kpt.csv
  rerun_log.txt   versions, notebook commit, every substitution, the notebook's own printout, and a comparison of
                  both runs with the FluxPulse files site_config.py currently points at

Environment: the classifier was saved with scikit-learn 1.2.2, and the notebook needs pandas < 2.2 (it matches
dates with isin) and < 3 (groupby.apply). Make a separate environment from tools/requirements_fluxpulse.txt:

    python -m venv <env>        then   <env>/Scripts/python -m pip install -r tools/requirements_fluxpulse.txt
    <env>/Scripts/python tools/rerun_fluxpulse.py
"""
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from recop import paths as P  # noqa: E402

# ------------------------------------------------------------------ settings
FLUXPULSE_REPO = Path(os.environ.get("RECOP_FLUXPULSE_REPO", REPO.parent / "FluxPulse"))
NOTEBOOK = FLUXPULSE_REPO / "scripts" / "Application-new-site-RF-Aug252026.ipynb"
SITE = P.SITE_ID
OUT = P.ROOT / "data" / "external" / "fluxpulse" / "official_rerun"
BOX = "/Users/ngocnguyen/Library/CloudStorage/Box-Box/"
RUN_LEGACY = True
FLUX_INPUT = None      # None = site_config's flux file; or a full path to the original FLUXNET FULLSET csv
# columns FluxPulse adds to a FLUXNET file (none of them exist in a FLUXNET FULLSET release)
FLUXPULSE_ADDED = ["Time_full", "Time", "Hour", "Month", "Year", "DOY", "Time_adj", "Daily_EF", "pulse_cluster",
                   "pulse_pred", "correction_factor", "RECO_pulse", "shifted", "next_shifted", "change_start",
                   "change_end", "SOP", "EOP"]
# ---------------------------------------------------------------------------

LOG = []


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


BUF = io.StringIO()


def say(s=""):
    print(s, flush=True)


def git_commit(repo: Path) -> str:
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(" ", 1)[1]
            f = repo / ".git" / ref
            if f.exists():
                return f.read_text().strip()
            packed = repo / ".git" / "packed-refs"
            if packed.exists():
                for line in packed.read_text().splitlines():
                    if line.endswith(ref):
                        return line.split()[0]
        return head
    except Exception as e:
        return f"unknown ({e})"


def versions() -> dict:
    v = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
         "matplotlib": matplotlib.__version__}
    for m in ("sklearn", "scipy", "joblib"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = "missing"
    return v


def load_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def find(cells, marker):
    hits = [i for i, c in enumerate(cells) if marker in c]
    if len(hits) != 1:
        raise SystemExit(f"notebook layout changed: '{marker}' found in cells {hits} (expected exactly one)")
    return hits[0]


def substitute(cells, flux_csv: Path, rf_path: Path, box_local: str):
    subs = []
    out = []
    i_rf = find(cells, "RF_classifier = load(")
    i_in = find(cells, "file_path =")
    for i, c in enumerate(cells):
        new = c
        if i == i_rf:
            new, n = re.subn(r'load\("[^"]*"\)', f'load("{rf_path.as_posix()}")', new)
            subs.append(f"cell {i}: classifier path -> {rf_path.as_posix()} ({n}x)")
        if i == i_in:
            new, n1 = re.subn(r"file_path\s*=\s*'[^']*'", f"file_path = '{flux_csv.as_posix()}'", new)
            new, n2 = re.subn(r"(?m)^site_name\s*=.*$", f'site_name = "{SITE}"', new)
            subs.append(f"cell {i}: file_path -> {flux_csv.as_posix()} ({n1}x); site_name -> {SITE} ({n2}x)")
        n3 = new.count(BOX)
        if n3:
            new = new.replace(BOX, box_local)
            subs.append(f"cell {i}: Box folder -> {box_local} ({n3}x)")
        out.append(new)
    return out, subs


def clean_input(flux: Path) -> Path:
    """If the flux file already went through FluxPulse (it carries FluxPulse's own columns), give the notebook a
    copy with those columns removed, one row per TIMESTAMP_START, sorted - i.e. the FLUXNET columns only."""
    cols = pd.read_csv(flux, nrows=0).columns
    added = [c for c in FLUXPULSE_ADDED if c in cols]
    if not added:
        say("  input has no FluxPulse columns - used as is")
        return flux
    say(f"  WARNING: this file has already been through FluxPulse (it has {added}).")
    d = pd.read_csv(flux, low_memory=False)
    n0 = len(d)
    d = d.drop(columns=added)
    d = d.drop_duplicates("TIMESTAMP_START").sort_values("TIMESTAMP_START").reset_index(drop=True)
    for c in ("TIMESTAMP_START", "TIMESTAMP_END"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce").round().astype("int64")
    num = d.select_dtypes("number").columns
    n_nan = int(d[num].isna().sum().sum())
    d[num] = d[num].fillna(-9999)          # FLUXNET files have no empty cells: missing = -9999
    out = OUT / "input_fluxnet_columns_only.csv"
    d.to_csv(out, index=False)
    say(f"  -> gave the notebook a copy without those columns: {out.name} ({n0:,} -> {len(d):,} rows, "
        f"{len(cols)} -> {d.shape[1]} columns, {d['TIMESTAMP_START'].iloc[0]} to {d['TIMESTAMP_START'].iloc[-1]})")
    say(f"  empty cells set back to -9999 (FLUXNET convention): {n_nan:,}")
    return out


def run_cell(ns, src, label):
    say(f"\n----- running {label} -----")
    try:
        exec(compile(src, f"<FluxPulse {label}>", "exec"), ns)
        ok = True
    except Exception:
        traceback.print_exc()
        ok = False
    plt.close("all")
    return ok


def compare(existing_reco: Path, existing_win: Path, new_reco: Path, new_win: Path, label: str):
    say(f"\n=== {label} vs the FluxPulse files site_config.py points at ===")
    if new_win.exists() and existing_win is not None and Path(existing_win).exists():
        a = pd.read_csv(existing_win)
        b = pd.read_csv(new_win)
        sa = set(zip(pd.to_datetime(a.SOP).dt.date, pd.to_datetime(a.EOP).dt.date))
        sb = set(zip(pd.to_datetime(b.SOP).dt.date, pd.to_datetime(b.EOP).dt.date))
        say(f"windows: existing {len(sa)}, {label} {len(sb)}, identical {len(sa & sb)}")
        if sa != sb:
            say(f"  only in existing: {sorted(sa - sb)}")
            say(f"  only in {label}: {sorted(sb - sa)}")
    if not new_reco.exists() or existing_reco is None or not Path(existing_reco).exists():
        say("  (reco file missing - skipped)")
        return
    cols = ["TIMESTAMP_START", "RECO_pulse", "correction_factor", "RECO_NT_VUT_REF", "NEE_VUT_REF_QC"]
    e = pd.read_csv(existing_reco, usecols=lambda c: c in cols).replace(-9999, np.nan)
    n = pd.read_csv(new_reco, usecols=lambda c: c in cols).replace(-9999, np.nan)
    for d in (e, n):
        d["TIMESTAMP_START"] = d["TIMESTAMP_START"].astype("int64")
    e = e.drop_duplicates("TIMESTAMP_START").set_index("TIMESTAMP_START")
    n = n.drop_duplicates("TIMESTAMP_START").set_index("TIMESTAMP_START")
    j = e.join(n, how="inner", lsuffix="_existing", rsuffix="_new")
    same = np.isclose(j["RECO_pulse_existing"], j["RECO_pulse_new"], rtol=1e-6, atol=1e-9, equal_nan=True)
    ce, cn = j["correction_factor_existing"].notna(), j["correction_factor_new"].notna()
    say(f"half-hours compared {len(j):,}: RECO_pulse identical {same.mean():.4%}; "
        f"corrected half-hours existing {int(ce.sum()):,}, {label} {int(cn.sum()):,}, both {int((ce & cn).sum()):,}")
    both = ce & cn
    if both.any():
        r = (j.loc[both, "correction_factor_new"] / j.loc[both, "correction_factor_existing"])
        say(f"correction factor {label} / existing on half-hours corrected by both: median {r.median():.3f}, "
            f"min {r.min():.3f}, max {r.max():.3f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    box_local = (OUT / "box").as_posix() + "/"
    for sub in ("Projects/Birch_effect_paper/Results/Datasets/Random_forest/non-training-sites/Manual-ML-pulse-SOP-EOP",
                "Projects/Birch_effect_paper/Results/Datasets/Random_forest/non-training-sites/site-ALL-pulse-corrected-csv",
                "Projects/Birch_effect_paper/Results/Figures/RF-all-sites/corrected_Reco",
                "Projects/Birch_effect_paper/Results/Figures/RF-all-sites/decay_curve"):
        (OUT / "box" / sub).mkdir(parents=True, exist_ok=True)

    say("rerun_fluxpulse.py")
    say(f"site {SITE}")
    if not NOTEBOOK.exists():
        raise SystemExit(f"notebook not found: {NOTEBOOK}\nClone it next to the RecoP folder: "
                         "git clone https://github.com/ngocnguyen99/FluxPulse.git")
    flux = Path(FLUX_INPUT) if FLUX_INPUT else P.RAW_FLUX_CSV
    rf = P.FLUXPULSE_RF_MODEL
    if flux is None or not Path(flux).exists():
        raise SystemExit(f"FLUXNET FULLSET file not found ({flux})")
    if rf is None or not Path(rf).exists():
        raise SystemExit(f"classifier not found ({rf}) - set site_config.FLUXPULSE['rf_model']")
    v = versions()
    say(f"versions: {v}")
    if v["sklearn"] != "1.2.2":
        say("WARNING: the classifier was saved with scikit-learn 1.2.2; other versions may not load it or may "
            "predict differently.")
    if int(v["pandas"].split(".")[0]) >= 3:
        say("WARNING: pandas >= 3 changes groupby().apply (grouping column dropped); the notebook's cell 7 needs "
            "pandas < 3.")
    say(f"notebook: {NOTEBOOK}")
    say(f"  FluxPulse commit {git_commit(FLUXPULSE_REPO)}; sha256 {hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()}")
    say(f"FLUXNET file: {flux}")
    flux = clean_input(Path(flux))
    say(f"classifier  : {rf}")

    cells = load_cells(NOTEBOOK)
    say(f"{len(cells)} code cells")
    cells, subs = substitute(cells, Path(flux), Path(rf), box_local)
    say("substitutions (nothing else in the notebook is changed):")
    for s in subs:
        say(f"  {s}")
    i_old = find(cells, "correction_factor_0 = max(df_decay.loc[0:1")
    i_new = find(cells, "No extra exp(decay_factor) term")
    say(f"old correction = cell {i_old}, corrected version = cell {i_new}")

    corrected_csv = OUT / "box" / "Projects/Birch_effect_paper/Results/Datasets/Random_forest/non-training-sites/site-ALL-pulse-corrected-csv" / f"{SITE}.csv"
    windows_csv = OUT / "box" / "Projects/Birch_effect_paper/Results/Datasets/Random_forest/non-training-sites/Manual-ML-pulse-SOP-EOP" / f"{SITE}.csv"
    dfpulse_csv = OUT / "box" / "Projects/Birch_effect_paper/Results/Datasets/df_pulse_test.csv"

    ns = {"__name__": "__fluxpulse__"}
    for i in range(i_old):
        if not run_cell(ns, cells[i], f"cell {i}"):
            raise SystemExit(f"cell {i} failed - see the traceback above")

    if RUN_LEGACY:
        ok = run_cell(ns, "from scipy.optimize import curve_fit\nfrom scipy.stats import t\n" + cells[i_old],
                      f"cell {i_old} (LEGACY run, with curve_fit / t imported)")
        if ok and corrected_csv.exists():
            shutil.copy2(corrected_csv, OUT / f"legacy_cell9_{SITE}.csv")
            corrected_csv.unlink()
            say(f"saved legacy_cell9_{SITE}.csv")
        for name in ("curve_fit", "t"):
            ns.pop(name, None)

    for i in range(i_old, len(cells)):
        run_cell(ns, cells[i], f"cell {i}" + (" (official, as published)" if i in (i_old, i_new) else ""))

    for src, dst in ((corrected_csv, f"official_{SITE}.csv"), (windows_csv, f"official_windows_{SITE}.csv"),
                     (dfpulse_csv, "official_df_pulse_test.csv")):
        if src.exists():
            shutil.copy2(src, OUT / dst)
            say(f"saved {dst}")
        else:
            say(f"MISSING: {src.name} was not written")

    compare(P.FLUXPULSE_RECO_CSV, P.FLUXPULSE_WINDOWS_CSV, OUT / f"official_{SITE}.csv",
            OUT / f"official_windows_{SITE}.csv", "official rerun")
    if RUN_LEGACY:
        compare(P.FLUXPULSE_RECO_CSV, None, OUT / f"legacy_cell9_{SITE}.csv", OUT / "none.csv", "legacy cell 9")


if __name__ == "__main__":
    log_path = OUT / "rerun_log.txt"
    OUT.mkdir(parents=True, exist_ok=True)
    tee_out, tee_err = Tee(sys.stdout, BUF), Tee(sys.stderr, BUF)
    with redirect_stdout(tee_out), redirect_stderr(tee_err):
        try:
            main()
        except SystemExit as e:
            print(f"STOPPED: {e}")
        except Exception:
            traceback.print_exc()
    log_path.write_text(BUF.getvalue(), encoding="utf-8")
    print(f"\nLog: {log_path}")
