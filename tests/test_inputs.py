"""
test_inputs.py - input guards and the FluxPulse window rule.

  1. Step 00 removes FluxPulse's own columns from a flux file and leaves every FLUXNET column unchanged.
  2. Step 00 stops on duplicate timestamps that carry different values.
  3. FluxPulse's day runs from sunrise to sunrise: night half-hours before noon belong to the previous date, so a
     window [SOP, EOP] ends at sunrise after EOP, not at midnight.

    pytest tests/test_inputs.py
"""
import json
import os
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


def _step00(data, out):
    env = {**os.environ, "RECOP_SITE_CONFIG": str(HERE / "synthetic_site_config.py"), "RECOP_DATA_ROOT": str(data),
           "RECOP_OUT": str(out), "MPLBACKEND": "Agg"}
    return subprocess.run([sys.executable, str(REPO / "steps" / "00_prepare_site_data.py")], env=env,
                          capture_output=True, text=True)


def test_step00_removes_fluxpulse_columns(site, tmp_path):
    r = _step00(site, tmp_path / "a")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    marked = tmp_path / "marked"
    marked.mkdir()
    for f in site.iterdir():
        if f.is_file():
            (marked / f.name).write_bytes(f.read_bytes())
    f = pd.read_csv(marked / "flux.csv")
    ts = pd.to_datetime(f["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M")
    f["Time_full"], f["Time"], f["Hour"] = ts, ts.dt.date, ts.dt.hour
    f["Daily_EF"], f["pulse_cluster"] = 0.5, 0
    f.to_csv(marked / "flux.csv", index=False)
    r = _step00(marked, tmp_path / "b")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    a = pd.read_csv(tmp_path / "a" / "SYN-Test" / "site_data" / "flux_half_hourly.csv")
    b = pd.read_csv(tmp_path / "b" / "SYN-Test" / "site_data" / "flux_half_hourly.csv")
    pd.testing.assert_frame_equal(a, b)
    prov = json.loads((tmp_path / "b" / "SYN-Test" / "site_data" / "input_provenance.json").read_text())
    assert set(prov["fluxpulse_columns_removed"]) == {"Time_full", "Time", "Hour", "Daily_EF", "pulse_cluster"}


def test_step00_stops_on_conflicting_duplicates(site, tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    for f in site.iterdir():
        if f.is_file():
            (bad / f.name).write_bytes(f.read_bytes())
    f = pd.read_csv(bad / "flux.csv")
    dup = f.iloc[[100]].copy()
    dup["NEE_VUT_REF"] = dup["NEE_VUT_REF"] + 1.0
    pd.concat([f, dup]).to_csv(bad / "flux.csv", index=False)
    r = _step00(bad, tmp_path / "out")
    assert r.returncode != 0 and "different values" in (r.stdout + r.stderr)


def test_fluxpulse_day_runs_sunrise_to_sunrise(monkeypatch, tmp_path):
    from recop import fluxpulse as FP
    from recop import paths as P
    idx = pd.date_range("2020-03-01 00:00", "2020-03-05 23:30", freq="30min")
    night = pd.Series(((idx.hour < 6) | (idx.hour >= 18)).astype(int), index=idx)
    monkeypatch.setattr(FP, "_read_output", lambda cols: None)      # no FluxPulse Time column -> the rule
    day = FP.fluxpulse_day(idx, night)
    assert day[pd.Timestamp("2020-03-02 03:00")] == pd.Timestamp("2020-03-01")   # night before noon -> previous day
    assert day[pd.Timestamp("2020-03-02 07:00")] == pd.Timestamp("2020-03-02")
    assert day[pd.Timestamp("2020-03-02 21:00")] == pd.Timestamp("2020-03-02")
    w = tmp_path / "windows.csv"
    pd.DataFrame({"SOP": ["2020-03-02"], "EOP": ["2020-03-03"]}).to_csv(w, index=False)
    monkeypatch.setattr(P, "FLUXPULSE_WINDOWS_CSV", w)
    m = FP.window_mask(idx, night)
    inside = idx[m.to_numpy()]
    assert inside.min() == pd.Timestamp("2020-03-02 06:00")       # starts at sunrise on SOP, not midnight
    assert inside.max() == pd.Timestamp("2020-03-04 05:30")       # ends at sunrise after EOP
    t = FP.window_table(idx, night)
    assert t.loc[0, "end"] == pd.Timestamp("2020-03-04 06:00") and np.isclose((t.loc[0, "end"] - t.loc[0, "start"]).days, 2)
