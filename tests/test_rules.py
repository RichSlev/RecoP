"""
test_rules.py - the method's non-circularity rules, as tests.

  1. Pulse detection never reads NEE, Reco or GPP: wiping them gives the same pulses.
  2. The baseline is never trained on pulse-window half-hours.
  3. A pulse's RECO_P_UNSEEN does not depend on that pulse's own NEE (leave-one-pulse-out is real).
  4. Only measured (QC 0) night-time NEE is fitted and scored.

    pytest tests/            (rules 1, 2, 4 need no pygam; rule 3 is skipped without it)
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("RECOP_SITE_CONFIG", str(HERE / "synthetic_site_config.py"))


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    subprocess.run([sys.executable, str(HERE / "make_synthetic_site.py"), str(d)], check=True, capture_output=True)
    return d


def _run_step(step, data, out):
    env = {**os.environ, "RECOP_SITE_CONFIG": str(HERE / "synthetic_site_config.py"), "RECOP_DATA_ROOT": str(data),
           "RECOP_OUT": str(out), "MPLBACKEND": "Agg"}
    script = next((REPO / "steps").glob(f"{step}_*.py"))
    r = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_detection_never_reads_nee(site, tmp_path):
    """Rule 1: identical pulses with every NEE / Reco / GPP value set to missing."""
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    _run_step("00", site, out_a)
    _run_step("01", site, out_a)
    wiped = tmp_path / "wiped"
    shutil.copytree(site, wiped)
    f = pd.read_csv(wiped / "flux.csv")
    flux_cols = [c for c in f.columns if c.startswith(("NEE", "RECO", "GPP"))]
    assert flux_cols, "synthetic file should have NEE / RECO / GPP columns"
    for c in flux_cols:
        f[c] = -9999
    f.to_csv(wiped / "flux.csv", index=False)
    _run_step("00", wiped, out_b)
    _run_step("01", wiped, out_b)
    rel = Path("SYN-Test") / "precip_et_pulse_outputs_fluxnet_gauge" / "pulse_events.csv"
    a, b = pd.read_csv(out_a / rel), pd.read_csv(out_b / rel)
    keep = ["pulse_id", "onset", "pulse_active_start", "pulse_active_end"]
    pd.testing.assert_frame_equal(a[keep], b[keep])


def test_baseline_never_trained_in_windows():
    """Rule 2: baseline_train_mask excludes every pulse-window half-hour."""
    from recop import baseline as M
    n = 200
    df = pd.DataFrame({M.NIGHT: 1, M.NEE_QC: 0, M.NEE: 2.0, M.SWC3: 0.2, M.SWC2: 0.2, M.TS3: 20.0, M.TS5: 20.0,
                       "SWC_ANTECEDENT": 0.2, "t_days": np.arange(n) / 48.0, "in_window": np.arange(n) % 3 == 0})
    for c in M.SOIL_QC:
        df[c] = 0
    train = M.baseline_train_mask(df)
    assert not (train & df["in_window"]).any()
    assert train[~df["in_window"]].all()


def _window_frame(rng, n_pulses=5, hh=96):
    from recop import pulse_model as R
    rows, pulses = [], []
    t0 = pd.Timestamp("2020-01-01")
    for p in range(1, n_pulses + 1):
        onset = t0 + pd.Timedelta(days=10 * p)
        ts = pd.date_range(onset, periods=hh, freq="30min")
        h = np.arange(hh) / 2
        rain = np.zeros(hh)
        rain[:4] = rng.uniform(1, 4)
        night = ((ts.hour >= 19) | (ts.hour < 6)).astype(int)
        base = 1.0 + 0.1 * np.sin(np.arange(hh) / 8)
        nee = base + rain.sum() / 5 * np.exp(-h / 12) + rng.normal(0, 0.15, hh)
        rows.append(pd.DataFrame({"timestamp": ts, "NIGHT": night, "NEE_VUT_REF": nee,
                                  "NEE_VUT_REF_QC": np.where(rng.random(hh) < 0.8, 0, 1), "precip_mm": rain,
                                  "pulse_id": float(p), "hours_since_onset": h, "RECO_BASE": base, "RECO_MC": base}))
        pulses.append({"pulse_id": p, "onset": onset, "pulse_active_start": onset, "pulse_active_end": ts[-1]})
    df = pd.concat(rows, ignore_index=True)
    pul = pd.DataFrame(pulses)
    return df, pul, R.window_rows(df, pul)


def test_only_measured_night_nee_is_fitted():
    """Rule 4: the fitting rows are exactly the measured (QC 0) night half-hours."""
    rng = np.random.default_rng(0)
    df, pul, a = _window_frame(rng)
    want = (a["NIGHT"] == 1) & (a["NEE_VUT_REF_QC"] == 0) & a["NEE_VUT_REF"].notna()
    assert (a["fit"] == want).all()


def test_unseen_prediction_ignores_the_pulse_itself():
    """Rule 3: changing pulse 2's NEE changes the in-sample fit but not pulse 2's pulse-unseen prediction."""
    pytest.importorskip("pygam")
    from recop import pulse_model as R
    rng = np.random.default_rng(1)
    df, pul, a = _window_frame(rng)
    _, ins1, un1 = R.fit_all_and_unseen(a, log=lambda *x: None)
    b = a.copy()
    k = (b["pulse_id"] == 2).to_numpy()
    b.loc[k, "nee_measured"] = b.loc[k, "nee_measured"] + 3.0
    _, ins2, un2 = R.fit_all_and_unseen(b, log=lambda *x: None)
    np.testing.assert_allclose(un1[k], un2[k], rtol=1e-6, atol=1e-8)
    assert not np.allclose(ins1, ins2)
