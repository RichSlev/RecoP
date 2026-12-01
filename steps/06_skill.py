"""
06_skill.py - pipeline step 6: how well each partitioning reproduces measured night-time respiration.

Score = R² of NIGHTLY MEANS: for each night, the mean of the measured night-time NEE half-hours (QC 0) against the
mean of the method's Reco at the same half-hours; a night counts if it has >= MIN_NIGHT_N measured half-hours.
Each method is scored on its own, on every night where it and the measurements exist. Half-hourly R² is kept in
the table for reference.

Methods (rows)
  Reichstein 2005                  FLUXNET RECO_NT_VUT_REF (temperature-only); pulse windows = this method's
  FluxPulse (Nguyen et al. 2025)   RECO_pulse, scored in FluxPulse's own windows (its day runs sunrise to sunrise;
                                   recop.fluxpulse), only when site_config.COMPARE_NGUYEN = True and its files are set
  R_eco(p)                         RECO_P_UNSEEN: inside the windows each pulse predicted WITHOUT that pulse; the
                                   baseline (in-sample) outside them
  R_eco(p), fully out-of-sample    RECO_P_CV: as above, but outside the windows the baseline with 10-day blocks
                                   left out
Columns: whole record and pulse windows.

Same-nights table: every method on the same half-hours (where all of them exist), in the whole record, in this
method's windows and in FluxPulse's windows, so the methods are compared on identical nights.

Writes <outputs>/<site>/skill/:
  skill_nightly.csv       every method: nightly R², RMSE, nights; half-hourly R², half-hours; whole record and windows
  skill_same_nights.csv   every method on the same half-hours: nightly R², RMSE, nights, mean measured, mean modelled
  skill_nightly.png       the two nightly R² columns as bars
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import baseline as M  # noqa: E402
from recop import paths as P  # noqa: E402
from recop.config import PATHS, banner  # noqa: E402
from recop.skill import fluxpulse_series, fluxpulse_windows, nightly_score, score  # noqa: E402
from recop.style import FLUXPULSE, MODEL, STANDARD, apply_style, save_png  # noqa: E402

MIN_NIGHT_N = M.NIGHT_MIN_OBS          # 4 measured half-hours


def load():
    r = pd.read_csv(PATHS["reco_p_csv"], parse_dates=["TIMESTAMP_START"]).set_index("TIMESTAMP_START")
    flux = M.load_fluxnet(P.FLUXNET_CSV).set_index("timestamp")
    f = r.copy()
    f["RECO_NT_VUT_REF"] = flux["RECO_NT_VUT_REF"].reindex(f.index) if "RECO_NT_VUT_REF" in flux else np.nan
    f["nee_measured"] = f[M.NEE].where((f[M.NIGHT] == 1) & (f[M.NEE_QC] == M.MEASURED_QC))
    f["night_key"] = (f.index - pd.Timedelta(hours=12)).normalize()
    f["in_win"] = f["in_model_window"].astype(bool)
    f["fluxpulse"] = fluxpulse_series(f.index) if P.HAS_FLUXPULSE else np.nan
    return f


def same_nights(f: pd.DataFrame, methods, fpw) -> pd.DataFrame:
    """Every method on the half-hours where all of them and the measurement exist."""
    cols = [c for _, c, _ in methods]
    common = f["nee_measured"].notna() & f[cols].notna().all(axis=1)
    subsets = [("whole record", common), ("this method's windows", common & f["in_win"])]
    if fpw is not None:
        subsets.append(("FluxPulse windows", common & fpw.reindex(f.index).fillna(False).astype(bool)))
    rows = []
    for sname, m in subsets:
        for lab, c, _ in methods:
            d = f.loc[m, ["nee_measured", c, "night_key"]]
            g = d.groupby("night_key").agg(o=("nee_measured", "mean"), p=(c, "mean"), n=("nee_measured", "size"))
            g = g[g["n"] >= MIN_NIGHT_N]
            r2, rmse, n = score(g["o"].to_numpy(float), g["p"].to_numpy(float))
            rows.append({"subset": sname, "method": lab, "column": c, "R2 nightly": r2, "RMSE nightly": rmse,
                         "nights": n, "mean measured": g["o"].mean(), "mean modelled": g["p"].mean()})
    return pd.DataFrame(rows)


def main():
    banner("Step 6: skill on measured night-time respiration (nightly means)")
    PATHS["skill_dir"].mkdir(parents=True, exist_ok=True)
    f = load()
    ours = f["in_win"]
    fpw = fluxpulse_windows(f.index, f[M.NIGHT]) if P.HAS_FLUXPULSE else None
    methods = [("Reichstein 2005 (RECO_NT_VUT_REF)", "RECO_NT_VUT_REF", ours),
               ("FluxPulse (Nguyen et al., 2025)", "fluxpulse", fpw if fpw is not None else ours),
               ("R_eco(p)", "RECO_P_UNSEEN", ours),
               ("R_eco(p), fully out-of-sample", "RECO_P_CV", ours)]
    methods = [m for m in methods if f[m[1]].notna().any()]
    if P.HAS_FLUXPULSE and fpw is None:
        print("note: FluxPulse windows file not found - FluxPulse is scored in this method's windows")

    obs = f["nee_measured"]
    rows = []
    for lab, c, win in methods:
        row = {"method": lab, "column": c}
        for sname, m in (("whole record", obs.notna() & f[c].notna()),
                         ("pulse windows", obs.notna() & f[c].notna() & win)):
            r2, rmse, n = nightly_score(f, m, c, MIN_NIGHT_N)
            r2h, _, nh = score(obs[m].to_numpy(float), f.loc[m, c].to_numpy(float))
            row.update({f"R2 nightly {sname}": r2, f"RMSE nightly {sname}": rmse, f"nights {sname}": n,
                        f"R2 half-hourly {sname}": r2h, f"half-hours {sname}": nh})
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(PATHS["skill_csv"], index=False)

    with pd.option_context("display.width", 240, "display.max_columns", 20):
        print("\nNightly means of measured night NEE (QC 0), each method on its own nights:")
        print(t.drop(columns="column").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nNightly-mean R²: whole record | pulse windows")
    for _, r in t.iterrows():
        print(f"  {r['method']:<36} {r['R2 nightly whole record']:7.3f} | {r['R2 nightly pulse windows']:7.3f}"
              f"   ({int(r['nights whole record'])} | {int(r['nights pulse windows'])} nights)")

    same = same_nights(f, methods, fpw)
    same.to_csv(PATHS["skill_dir"] / "skill_same_nights.csv", index=False)
    print("\nEvery method on the same half-hours (nightly means):")
    print(same.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    apply_style(1.2)
    fig, ax = plt.subplots(figsize=(17 / 2.54, 7 / 2.54))
    colours = {"RECO_NT_VUT_REF": STANDARD, "fluxpulse": FLUXPULSE, "RECO_P_UNSEEN": MODEL, "RECO_P_CV": MODEL}
    x = np.arange(2)
    wd = 0.8 / len(t)
    floor = -1.0
    for i, r in t.iterrows():
        v = np.array([r["R2 nightly whole record"], r["R2 nightly pulse windows"]], float)
        bars = ax.bar(x + (i - (len(t) - 1) / 2) * wd, np.maximum(v, floor), wd * 0.92, color=colours[r["column"]],
                      alpha=0.55 if r["column"] == "RECO_P_CV" else 1.0, label=r["method"])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, max(val, floor) + (0.02 if val >= 0 else -0.02),
                    f"{val:.2f}".replace("-", "−"), ha="center", va="bottom" if val >= 0 else "top", fontsize=7)
    ax.axhline(0, color=STANDARD, lw=0.6)
    ax.set_xticks(x, ["Whole record", "Pulse windows"])
    ax.set_ylim(floor - 0.15, 1.05)
    ax.set_ylabel("R², nightly means")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    png = save_png(fig, PATHS["skill_dir"] / "skill_nightly.png", 300, pdf=True)
    print(f"\nSaved: {PATHS['skill_csv']}\n       {png}")


if __name__ == "__main__":
    main()
