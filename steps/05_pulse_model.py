"""
05_pulse_model.py - pipeline step 5: the R_eco(p) pulse term and the final half-hourly R_eco series.

    R_eco(p) = B_mc + g(R) x f(t)     inside the confirmed pulse windows (step 01)
    R_eco    = baseline (step 04)     everywhere else

B_mc = moisture-corrected baseline (step 04), g = pulse size from gauge rain since onset, f = time course since
rain onset. Fitted to measured night-time NEE (QC 0) inside the windows. Model: recop/pulse_model.py.

Every pulse is also predicted by a fit WITHOUT it (leave-one-pulse-out, smoothing re-chosen inside each fit):
that is the honest test of predicting a pulse the model has never seen, and the series used for the skill
(step 06), the missed carbon (step 07) and the pulse figures (step 08).

Writes (<outputs>/<site>/):
  reco_p.csv
      RECO_P                   R_eco(p) fitted on all pulses; baseline outside the windows   <- use for GPP
      RECO_P_UNSEEN            inside each window: predicted without that pulse; baseline outside
      RECO_P_CV                fully out-of-sample: RECO_P_UNSEEN inside the windows, the baseline with 10-day
                               blocks left out (RECO_BASE_CV) outside them
      RECO_P_P2_5, RECO_P_P97_5   95% band (baseline posterior draws x pulse resampling)
      RECO_P_DAY_EXTRAPOLATED  True for daytime half-hours inside a window (the pulse term is night-trained)
      in_model_window          window half-hours with a baseline, where the pulse term is applied
      GPP_P                    RECO_P - NEE_VUT_REF (all half-hours with NEE)
      RECO_BASE, RECO_BASE_CV, RECO_MC, RECO_NO_PULSE (step 04), pulse_id, hours_since_onset, ...
  reco_p_model_specs.csv        one row: settings, n, smoothing, skill in-sample / pulse left out
  reco_p_per_pulse.csv          per pulse: rows fitted, skill with the pulse left out, pulse CO2 above B_mc + 95% CI
  reco_pulse_co2_per_event.csv  pulse CO2 above B_mc per event (g C m-2), 95% interval
  reco_p_curves.csv             g(R) and f(t) of the model on all pulses, with 95% intervals (pulses resampled)
  reco_p_metrics.json           everything above in one file
  reco_scores_measured_nights.csv   half-hourly and nightly skill, the same measured half-hours for every series
  reco_pulse_shape.png          g(R) and f(t)
  reco_p.html                   interactive whole-record plot (if plotly is installed)

About 5-15 min (one fit per pulse, then N_DRAWS refits for the band; RECOP_FAST=1 uses 20 draws).
"""
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recop import baseline as M  # noqa: E402
from recop import pulse_model as R  # noqa: E402
from recop.config import FLUXNET_FILE, GAUGE_SOURCE_CSV, PATHS, SOP_MODE, banner  # noqa: E402
from recop.style import MODEL, STANDARD, apply_style, save_png  # noqa: E402

RUN_UNCERTAINTY = True       # baseline posterior draws x pulse resamples for the 95% band
N_DRAWS = 20 if os.environ.get("RECOP_FAST") else M.N_DRAWS
GAP_THRESHOLD_STEPS = 144    # break the series through 3+ day runs of missing NEE (instrument outages)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def break_long_gaps(series: np.ndarray, nee: pd.Series) -> np.ndarray:
    is_na = nee.isna().to_numpy()
    edges = np.flatnonzero(np.diff(np.concatenate(([0], is_na.astype(int), [0]))))
    out = series.copy()
    for s0, e0 in zip(edges[0::2], edges[1::2]):
        if (e0 - s0) > GAP_THRESHOLD_STEPS:
            out[s0:e0] = np.nan
    return out


def load():
    flux = M.load_fluxnet(FLUXNET_FILE)
    flux["precip_mm"] = M.load_gauge_precip(GAUGE_SOURCE_CSV, flux["timestamp"])
    pulses = M.load_pulses(PATHS["pulses_csv"])
    base = pd.read_csv(PATHS["baseline_csv"], parse_dates=["TIMESTAMP_START"]).rename(
        columns={"TIMESTAMP_START": "timestamp"})
    keep = ["timestamp", "precip_mm", "RECO_NT_VUT_REF"] + [c for c in M.SOIL_QC if c in flux]
    df = base.merge(flux[[c for c in keep if c in flux]], on="timestamp", how="left")
    df["night_key"] = (df["timestamp"] - pd.Timedelta(hours=12)).dt.normalize()
    df["in_window"] = df["in_window"].astype(bool)
    df["in_baseline_training"] = df["in_baseline_training"].astype(bool)
    if "RECO_NT_VUT_REF" not in df:
        df["RECO_NT_VUT_REF"] = np.nan
    return df, pulses


def uncertainty(df, a, m, pulses, rng):
    """N_DRAWS draws: baseline coefficients from the GAM posterior -> B and B_mc; pulses resampled -> g x f refitted
    with the same smoothing on that B_mc. Returns (2.5 and 97.5 percentiles per half-hour, pulse CO2 per draw,
    curve draws)."""
    with open(PATHS["baseline_model_pkl"], "rb") as f:
        bm = pickle.load(f)
    g0, lo0, hi0 = bm["gam"], bm["lo"], bm["hi"]
    X = M.design(df)
    guard = df["baseline_gap_guard"].astype(bool).to_numpy()
    ia = a.index.to_numpy()
    draws, co2, cur = [], [], []
    t1 = time.time()
    for j, gk in enumerate(M.draw_baselines(g0, N_DRAWS, rng)):
        bi = M.predict_clamped(gk, X, lo0, hi0)
        bd = M.dry_baseline(df, pulses, gk, lo0, hi0)
        bi[guard], bd[guard] = np.nan, np.nan
        mk = R.resample_fit(a, m, rng, b_mc=bd[ia])
        x = bi.copy()
        x[ia] = R.predict(a, mk, b_mc=bd[ia], b_base=bi[ia])
        draws.append(x.astype(np.float32))
        co2.append(M.pulse_co2(df, df.index.isin(ia), x, bd))
        cur.append(R.curves(mk))
        if (j + 1) % 20 == 0:
            print(f"  draw {j + 1}/{N_DRAWS} ({time.time() - t1:.0f} s)", flush=True)
    band = np.nanpercentile(np.vstack(draws), [2.5, 97.5], axis=0)
    return band, co2, cur


def plot_shape(m, cur, a, png):
    c = R.curves(m)
    apply_style()
    fig, axs = plt.subplots(1, 2, figsize=(17 / 2.54, 6.5 / 2.54))
    for ax, x, y, xl, yl, title in (
            (axs[0], "rain_mm", "size_factor", "Gauge rain since onset, R (mm)", "Pulse size g(R)  (1 = average)",
             "g(R): more rain, larger pulse"),
            (axs[1], "hours_since_onset", "added_co2_umol", "Hours since rain onset, t",
             "Added CO$_2$, average pulse (µmol m$^{-2}$ s$^{-1}$)", "f(t): time course")):
        if cur:
            band = np.percentile(np.array([d[y].to_numpy() for d in cur]), [2.5, 97.5], axis=0)
            xs = np.array([d[x].to_numpy() for d in cur]).mean(axis=0)
            ax.fill_between(xs, band[0], band[1], color=MODEL, alpha=0.18, lw=0, label="95% interval (pulses resampled)")
        ax.plot(c[x], c[y], color=MODEL, lw=1.6, label="model, all pulses")
        rug = a.loc[a["fit"], "RAIN_SINCE" if x == "rain_mm" else "H_SINCE"].to_numpy(float)
        ax.plot(rug, np.zeros(len(rug)), "|", color=STANDARD, alpha=0.25, ms=6, clip_on=False)
        ax.set(xlabel=xl, ylabel=yl)
        ax.set_title(title, loc="left", fontsize=8)
    axs[0].axhline(1, color=STANDARD, lw=0.6, ls=":")
    axs[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    return save_png(fig, png, 600)


def plot_html(df, pulses, html):
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  (plotly not installed - interactive plot skipped)")
        return
    nee_meas = df[M.NEE].where(df[M.NEE_QC] == M.MEASURED_QC)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=df["timestamp"], y=nee_meas, name="Measured NEE (QC 0)", mode="markers",
                               marker=dict(color="black", size=2, opacity=0.5)))
    if "RECO_P_P97_5" in df:
        fig.add_trace(go.Scattergl(x=df["timestamp"], y=df["RECO_P_P97_5"], mode="lines", line=dict(width=0),
                                   showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scattergl(x=df["timestamp"], y=df["RECO_P_P2_5"], mode="lines", line=dict(width=0),
                                   fill="tonexty", fillcolor="rgba(27,79,114,0.2)", name="R_eco(p) 95% band"))
    fig.add_trace(go.Scattergl(x=df["timestamp"], y=df["RECO_NT_VUT_REF"], name="R_eco, Reichstein 2005",
                               mode="lines", line=dict(color=STANDARD, width=1)))
    fig.add_trace(go.Scattergl(x=df["timestamp"], y=df["RECO_P"], name="R_eco(p)", mode="lines",
                               line=dict(color=MODEL, width=1.2), connectgaps=False))
    fig.add_trace(go.Scattergl(x=df["timestamp"], y=df["RECO_NO_PULSE"], name="No-pulse counterfactual (B_mc)",
                               mode="lines", line=dict(color=STANDARD, width=1, dash="dot"), visible="legendonly"))
    shapes = [dict(type="rect", xref="x", yref="paper", x0=r["pulse_active_start"], x1=r["pulse_active_end"],
                   y0=0, y1=1, fillcolor="pink", opacity=0.18, line=dict(width=0), layer="below")
              for _, r in pulses.iterrows()]
    fig.update_layout(title="R_eco(p); pink = pulse windows",
                      xaxis=dict(title="Date", rangeslider=dict(visible=True), type="date"),
                      yaxis=dict(title="Reco / NEE (µmol m-2 s-1)"), shapes=shapes, hovermode="x unified",
                      legend=dict(orientation="h", x=0.02, y=1.08), height=650)
    fig.write_html(html, include_plotlyjs=True)


def nightly_r2(a, col):
    d = a.loc[a["fit"], ["night_key", "pulse_id", "nee_measured", col]].dropna()
    g = d.groupby(["pulse_id", "night_key"]).agg(o=("nee_measured", "mean"), p=(col, "mean"), n=("nee_measured", "size"))
    g = g[g["n"] >= M.NIGHT_MIN_OBS]
    return M.metrics(g["o"], g["p"])["R2"]


# =============================================================================
def main():
    banner("Step 5: R_eco(p) pulse term and the final Reco series")
    t0 = time.time()
    rng = np.random.default_rng(M.SEED)
    df, pulses = load()
    a = R.window_rows(df, pulses)
    print(f"Window half-hours: {len(a):,} in {a['pulse_id'].nunique()} windows; fitting rows: {int(a['fit'].sum()):,} "
          f"measured night half-hours (QC 0, no screening).")

    # ---- fit on all pulses and with each pulse left out -------------------------------------------------------
    m, ins, unseen = R.fit_all_and_unseen(a)
    a["RECO_P"], a["RECO_P_UNSEEN"] = ins, unseen
    print(f"Model: g(R) x f(t); smoothing lam_f {np.ravel(m['lam'][0])}, lam_g {np.ravel(m['lam'][1])}; "
          f"converged {m['converged']}; rows {m['n']:,} in {m['n_pulses']} pulses")

    ia = a.index.to_numpy()
    win = df.index.isin(ia)
    df["RECO_P"] = df["RECO_BASE"].to_numpy(float)
    df.loc[ia, "RECO_P"] = ins
    df["RECO_P_UNSEEN"] = df["RECO_BASE"].to_numpy(float)
    df.loc[ia, "RECO_P_UNSEEN"] = unseen
    df["RECO_P_CV"] = df["RECO_BASE_CV"].to_numpy(float)
    df.loc[ia, "RECO_P_CV"] = unseen
    df["in_model_window"] = win            # window half-hours with a baseline (where the pulse term is applied)
    df["RECO_P_DAY_EXTRAPOLATED"] = win & (df[M.NIGHT] != 1)
    df["in_pulse_training"] = df.index.isin(a.index[a["fit"]])

    F = a["fit"].to_numpy(bool)
    stage = {k: M.metrics(a.loc[F, "nee_measured"], a.loc[F, c]) for k, c in (("in", "RECO_P"), ("lopo", "RECO_P_UNSEEN"))}
    for k, c in (("in", "RECO_P"), ("lopo", "RECO_P_UNSEEN")):
        stage[k]["nightly_R2"] = nightly_r2(a, c)
    print("Pulse term on its fitting rows:  " + "   ".join(
        f"{k} R2 {v['R2']:.3f} (nightly {v['nightly_R2']:.3f})" for k, v in stage.items()))

    # ---- uncertainty ------------------------------------------------------------------------------------------
    co2_draws, cur = [], []
    if RUN_UNCERTAINTY:
        try:
            print(f"Uncertainty: {N_DRAWS} baseline posterior draws x pulse resamples ...")
            band, co2_draws, cur = uncertainty(df, a, m, pulses, rng)
            df["RECO_P_P2_5"], df["RECO_P_P97_5"] = band[0], band[1]
        except (FileNotFoundError, KeyError, AttributeError, np.linalg.LinAlgError) as e:
            print(f"  uncertainty skipped ({type(e).__name__}: {e}) - re-run step 04")

    # ---- pulse CO2 above B_mc, per pulse ----------------------------------------------------------------------
    co2 = M.pulse_co2(df, win, df["RECO_P"].to_numpy(), df["RECO_MC"].to_numpy())
    ev = pd.DataFrame({"pulse_CO2_gC_m2": co2})
    if co2_draws:
        cd = pd.DataFrame(co2_draws)
        ev["ci_2.5"], ev["ci_97.5"] = cd.quantile(0.025), cd.quantile(0.975)
        tot = cd.sum(axis=1)
        ev.loc["all pulses"] = [co2.sum(), tot.quantile(0.025), tot.quantile(0.975)]
    else:
        ev.loc["all pulses"] = [co2.sum()]

    per = pulses.set_index("pulse_id")[["onset", "pulse_active_end"]].copy()
    per["onset"] = per["onset"].dt.strftime("%Y-%m-%d %H:%M")
    per["window_h"] = ((pulses.set_index("pulse_id")["pulse_active_end"] - pulses.set_index("pulse_id")["onset"])
                       .dt.total_seconds() / 3600).round(1)
    per = per.drop(columns="pulse_active_end")
    per["n_fit"] = a.loc[F].groupby("pulse_id").size().reindex(per.index).fillna(0).astype(int)
    for k, c in (("in", "RECO_P"), ("unseen", "RECO_P_UNSEEN")):
        s = {p: M.metrics(a.loc[F & (a["pulse_id"] == p), "nee_measured"], a.loc[F & (a["pulse_id"] == p), c])
             for p in per.index}
        per[f"R2_{k}"] = pd.Series({p: v["R2"] for p, v in s.items()})
        per[f"RMSE_{k}"] = pd.Series({p: v["RMSE"] for p, v in s.items()})
    s = {p: M.metrics(a.loc[F & (a["pulse_id"] == p), "nee_measured"],
                      a.loc[F & (a["pulse_id"] == p), "RECO_NT_VUT_REF"]) for p in per.index}
    per["RMSE_reichstein"] = pd.Series({p: v["RMSE"] for p, v in s.items()})
    per = per.join(ev.drop(index="all pulses"))
    per.index = per.index.astype(int)
    per.index.name = "pulse_id"
    print("\nPER PULSE (unseen = predicted without that pulse; pulse CO2 = R_eco(p) minus B_mc over the window)")
    print(per.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"All pulses: {ev.loc['all pulses', 'pulse_CO2_gC_m2']:.1f} g C m-2"
          + (f" [{ev.loc['all pulses', 'ci_2.5']:.1f}, {ev.loc['all pulses', 'ci_97.5']:.1f}]" if co2_draws else ""))

    # ---- break through long NEE gaps, GPP, scores --------------------------------------------------------------
    for c in ["RECO_P", "RECO_P_UNSEEN", "RECO_P_CV", "RECO_P_P2_5", "RECO_P_P97_5"]:
        if c in df:
            df[c] = break_long_gaps(df[c].to_numpy(float).copy(), df[M.NEE])
    df["GPP_P"] = df["RECO_P"] - df[M.NEE]
    series = {"R_eco(p), in-sample": "RECO_P", "R_eco(p), pulse unseen": "RECO_P_UNSEEN",
              "R_eco(p), fully out-of-sample": "RECO_P_CV",
              "baseline only, in-sample": "RECO_BASE", "baseline only, out-of-sample": "RECO_BASE_CV",
              "Reichstein 2005 (RECO_NT_VUT_REF)": "RECO_NT_VUT_REF"}
    series = {k: v for k, v in series.items() if v in df and df[v].notna().any()}
    ev_rows = ((df[M.NIGHT] == 1) & (df[M.NEE_QC] == M.MEASURED_QC) & df[M.NEE].notna()
               & df[list(series.values())].notna().all(axis=1))
    sc = pd.DataFrame([{"subset": s, "series": k, "column": c, **M.score(df, mm, c)}
                       for s, mm in (("all nights", ev_rows), ("inside pulse windows", ev_rows & df["in_window"]),
                                     ("outside pulse windows", ev_rows & ~df["in_window"]))
                       for k, c in series.items()])
    print("\nSCORES on measured night NEE (QC 0), the same half-hours for every series:")
    with pd.option_context("display.width", 200):
        print(sc.drop(columns=["column"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- write ----------------------------------------------------------------------------------------------
    out_cols = ["timestamp", "TIMESTAMP_END", M.NIGHT, "pulse_id", "in_window", "in_model_window", "hours_since_onset",
                "RECO_BASE", "RECO_BASE_CV", "RECO_BASE_LOYO", "RECO_MC", "RECO_NO_PULSE",
                "RECO_P", "RECO_P_UNSEEN", "RECO_P_CV", "RECO_P_P2_5", "RECO_P_P97_5", "RECO_P_DAY_EXTRAPOLATED",
                "GPP_P", "in_baseline_training", "in_pulse_training", "is_pulse_PET_method", "baseline_gap_guard",
                M.NEE, M.NEE_QC]
    df[[c for c in out_cols if c in df]].rename(columns={"timestamp": "TIMESTAMP_START"}).to_csv(
        PATHS["reco_p_csv"], index=False)
    lam_f, lam_g = (float(np.ravel(x)[0]) for x in m["lam"])
    spec = {"spec": "R_eco(p) v0.1", "terms": R.SETTINGS["model"], "n": m["n"], "n_pulses": m["n_pulses"],
            "lam_f": lam_f, "lam_g": lam_g, "converged": m["converged"],
            **{f"{k}_{q}": v[q] for k, v in stage.items() for q in ("R2", "RMSE", "Bias", "nightly_R2")}}
    pd.DataFrame([spec]).to_csv(PATHS["inpulse_spec_csv"], index=False)
    per.to_csv(PATHS["inpulse_lopo_csv"])
    ev.index = [f"P{int(i)}" if not isinstance(i, str) else i for i in ev.index]
    ev.to_csv(PATHS["pulse_co2_csv"])
    c = R.curves(m)
    if cur:
        for y in ("size_factor", "added_co2_umol"):
            c[f"{y}_ci_2.5"], c[f"{y}_ci_97.5"] = np.percentile(np.array([d[y].to_numpy() for d in cur]), [2.5, 97.5],
                                                                 axis=0)
    c.to_csv(PATHS["curves_csv"], index=False)
    sc.to_csv(PATHS["reco_scores_csv"], index=False)
    PATHS["inpulse_metrics_json"].write_text(json.dumps({
        "sop_mode": SOP_MODE, "model": R.SETTINGS["model"], "settings": R.SETTINGS,
        "fit": R.SETTINGS["fit_rows"], "n_fit": m["n"], "n_pulses": m["n_pulses"], "lam_f": lam_f, "lam_g": lam_g,
        "converged": m["converged"], "blend_h": R.BLEND_H, "pulse_stage": stage,
        "n_draws": N_DRAWS if co2_draws else 0, "pulse_co2_all_gC_m2": ev.loc["all pulses"].to_dict(),
        "daytime": "inside windows, daytime half-hours are the night-trained model carried through the day "
                   "(flag RECO_P_DAY_EXTRAPOLATED), as in the standard night-time method",
        "scores": sc.to_dict("records"),
    }, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved: {PATHS['reco_p_csv'].name}, {PATHS['inpulse_metrics_json'].name}, "
          f"{PATHS['inpulse_spec_csv'].name}, {PATHS['inpulse_lopo_csv'].name}, {PATHS['pulse_co2_csv'].name}, "
          f"{PATHS['curves_csv'].name}, {PATHS['reco_scores_csv'].name}")
    shp = plot_shape(m, cur, a, PATHS["reco_shape_png"])
    plot_html(df, pulses, PATHS["reco_p_html"])
    print(f"Pulse shape: {shp}\nDone in {(time.time() - t0) / 60:.1f} min. Look at every pulse: step 08.")


if __name__ == "__main__":
    main()
