"""
recop.pulse_model - the R_eco(p) pulse term (step 05).

Inside each confirmed pulse window (SOP -> EOP, step 01):

    R_eco(p) = B_mc + g(R) x f(t)

    B_mc   moisture-corrected baseline (step 04, column RECO_MC): the baseline GAM with soil water held at
           its pre-rain level, i.e. what respiration would have been without the rain
    g(R)   pulse size: monotone-increasing penalised spline of R, gauge rain (mm) accumulated from 6 h before
           rain onset to now (N_SPLINES_RAIN basis functions)
    f(t)   time course: unconstrained penalised spline of log(1 + hours since rain onset)
           (N_SPLINES_TIME basis functions)

g and f are fitted by alternating least squares (ALT_ITER rounds) to the excess of MEASURED night-time NEE
(QC 0) over B_mc: f is fitted with g fixed, then g with f fixed. Smoothing penalties are chosen by
generalised cross-validation (pygam gridsearch) on the rows given, so in a leave-one-pulse-out fit the
left-out pulse never influences them.

Guards (unchanged from the ESA2026 v4 run):
  - the added CO2 g x f is floored at 0 (a pulse cannot remove CO2) and capped at the CAP_PCT percentile of
    the training excess;
  - R and t are clamped to their training range;
  - over the last BLEND_H hours of the window the model hands over linearly to the baseline, so the series
    has no step at the window end.

Daytime: the pulse term is fitted on night-time NEE only. Daytime values inside a window are the same model
carried through the day with the daytime B_mc (soil temperature), exactly as the standard night-time method
(Reichstein et al. 2005) carries its night-fitted temperature response into the day. Step 05 flags these
half-hours (RECO_P_DAY_EXTRAPOLATED).

Non-circularity: NEE is only ever the response. The drivers are gauge rain, time since rain onset and (through
B_mc) soil temperature and soil water. Pulse windows come from rain and ET only (step 01).

These settings are frozen for v0.1 (the ESA2026 "v4" model). Changing any of them is a new model version:
record it in docs/MODEL_VERSIONS.md.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd

from recop import baseline as M

# =============================================================================
# FROZEN SETTINGS (v0.1 = ESA2026 v4)
# =============================================================================
N_SPLINES_RAIN = 8          # g(R): monotone increasing
N_SPLINES_TIME = 6          # f(t): unconstrained, log(1 + h)
TIME_CONSTRAINT = None      # None = f may rise or fall
ALT_ITER = 8                # alternating least-squares rounds
CAP_PCT = 99                # cap of the added CO2 (percentile of the training excess)
BLEND_H = M.BLEND_H         # hand-over to the baseline over the last 24 h of the window
RAIN_LOOKBACK_H = 6         # R counts gauge rain from this many hours before rain onset
MAX_ITER = 500

SETTINGS = {"model": "R_eco(p) = B_mc + g(R) x f(t)", "N_SPLINES_RAIN": N_SPLINES_RAIN,
            "N_SPLINES_TIME": N_SPLINES_TIME, "TIME_CONSTRAINT": TIME_CONSTRAINT, "ALT_ITER": ALT_ITER,
            "CAP_PCT": CAP_PCT, "BLEND_H": BLEND_H, "RAIN_LOOKBACK_H": RAIN_LOOKBACK_H,
            "fit_rows": "measured night NEE (QC 0) inside the windows, no screening",
            "smoothing": "GCV gridsearch on the rows given (nested in leave-one-pulse-out)"}


# =============================================================================
# ROWS AND DRIVERS
# =============================================================================
def window_rows(df: pd.DataFrame, pulses: pd.DataFrame) -> pd.DataFrame:
    """The half-hours the pulse term applies to, with its drivers.

    df: one row per half-hour with timestamp, NIGHT, NEE_VUT_REF(_QC), precip_mm, pulse_id, hours_since_onset,
    RECO_BASE and RECO_MC (step 04). Returns a copy of the in-window rows (same index as df) with
    RAIN_SINCE, H_SINCE, T_LOG, w (hand-over weight) and fit (measured night NEE)."""
    inwin = df["pulse_id"].notna() & df[["RECO_BASE", "RECO_MC", "hours_since_onset"]].notna().all(axis=1)
    a = df.loc[inwin].copy()
    ts = df.set_index("timestamp")["precip_mm"].fillna(0)
    a["RAIN_SINCE"] = np.nan
    for r in pulses.itertuples():
        m = (a["pulse_id"] == r.pulse_id).to_numpy()
        if not m.any():
            continue
        cum = ts.loc[r.onset - pd.Timedelta(hours=RAIN_LOOKBACK_H): r.pulse_active_end].cumsum()
        a.loc[m, "RAIN_SINCE"] = cum.reindex(a.loc[m, "timestamp"]).ffill().fillna(0).to_numpy()
    a["H_SINCE"] = a["hours_since_onset"].clip(lower=0)
    a["T_LOG"] = np.log1p(a["H_SINCE"])
    end = a["pulse_id"].map(pulses.set_index("pulse_id")["pulse_active_end"])
    a["w"] = ((end - a["timestamp"]).dt.total_seconds() / 3600 / BLEND_H).clip(0, 1).to_numpy()
    a["nee_measured"] = a[M.NEE].where((a[M.NIGHT] == 1) & (a[M.NEE_QC] == M.MEASURED_QC))
    a["fit"] = a["nee_measured"].notna().to_numpy()
    return a


def _quiet(fn) -> bool:
    """Run a pygam fit without its console output; True if it converged."""
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        warnings.simplefilter("always")
        fn()
    return not (any("converge" in str(x.message) for x in w) or "converge" in buf.getvalue())


# =============================================================================
# FIT AND PREDICT
# =============================================================================
def fit(a: pd.DataFrame, keep, lam=None, b_mc=None) -> dict:
    """Fit g(R) x f(t) to (measured night NEE - B_mc) on the rows `keep`.

    lam = None -> smoothing chosen by gridsearch on these rows; (lam_f, lam_g) -> fixed (resampling).
    b_mc: optional B_mc array (len(a)) replacing a["RECO_MC"] (baseline posterior draws)."""
    from pygam import LinearGAM, s
    B = a["RECO_MC"].to_numpy(float) if b_mc is None else np.asarray(b_mc, float)
    W = a[["RAIN_SINCE"]].to_numpy(float)
    T = a["T_LOG"].to_numpy(float)
    y = a["nee_measured"].to_numpy(float) - B
    ok = np.asarray(keep, bool) & np.isfinite(W).all(axis=1) & np.isfinite(T) & np.isfinite(y)
    W, T, Y = W[ok], T[ok, None], y[ok]
    lam_f, lam_g = lam if lam is not None else (None, None)
    g = np.ones(len(Y))
    conv = True
    for _ in range(ALT_ITER):
        gs = np.clip(g, 0.05, None)
        F = LinearGAM(s(0, n_splines=N_SPLINES_TIME, constraints=TIME_CONSTRAINT), max_iter=MAX_ITER)
        if lam_f is None:
            conv &= _quiet(lambda: F.gridsearch(T, Y / gs, weights=gs ** 2, progress=False))
            lam_f = F.lam
        else:
            F.lam = lam_f
            conv &= _quiet(lambda: F.fit(T, Y / gs, weights=gs ** 2))
        fs = np.clip(np.clip(F.predict(T), 0, None), 0.05, None)
        G = LinearGAM(s(0, n_splines=N_SPLINES_RAIN, constraints="monotonic_inc"), max_iter=MAX_ITER)
        if lam_g is None:
            conv &= _quiet(lambda: G.gridsearch(W, Y / fs, weights=fs ** 2, progress=False))
            lam_g = G.lam
        else:
            G.lam = lam_g
            conv &= _quiet(lambda: G.fit(W, Y / fs, weights=fs ** 2))
        g = np.clip(G.predict(W), 0, None)
    return {"F": F, "G": G, "lam": (lam_f, lam_g), "converged": bool(conv), "n": int(ok.sum()),
            "n_pulses": int(pd.Series(a["pulse_id"].to_numpy()[ok]).nunique()),
            "wlo": W.min(axis=0), "whi": W.max(axis=0), "tlo": float(T.min()), "thi": float(T.max()),
            "cap": float(np.percentile(Y, CAP_PCT)), "gscale": float(np.mean(g)) or 1.0}


def excess(a: pd.DataFrame, m: dict) -> np.ndarray:
    """g(R) x f(t), floored at 0 and capped; drivers clamped to the training range."""
    W = a[["RAIN_SINCE"]].to_numpy(float)
    T = a["T_LOG"].to_numpy(float)
    ok = np.isfinite(W).all(axis=1) & np.isfinite(T)
    out = np.full(len(a), np.nan)
    if ok.any():
        f = np.clip(m["F"].predict(np.clip(T[ok], m["tlo"], m["thi"])[:, None]), 0, None)
        g = np.clip(m["G"].predict(np.clip(W[ok], m["wlo"], m["whi"])), 0, None)
        out[ok] = np.minimum(f * g, m["cap"])
    return out


def predict(a: pd.DataFrame, m: dict, b_mc=None, b_base=None) -> np.ndarray:
    """R_eco(p) on the window rows: w (B_mc + g x f) + (1 - w) B, with w the hand-over weight."""
    B_mc = a["RECO_MC"].to_numpy(float) if b_mc is None else np.asarray(b_mc, float)
    B = a["RECO_BASE"].to_numpy(float) if b_base is None else np.asarray(b_base, float)
    w = a["w"].to_numpy(float)
    return w * (B_mc + excess(a, m)) + (1 - w) * B


def fit_all_and_unseen(a: pd.DataFrame, log=print) -> tuple[dict, np.ndarray, np.ndarray]:
    """Fit on every pulse (in-sample), then once per pulse with that pulse left out (smoothing re-chosen inside each
    fit). Returns (model on all pulses, in-sample prediction, pulse-unseen prediction) on the rows of a."""
    F = a["fit"].to_numpy(bool)
    pids = np.unique(a.loc[F, "pulse_id"])
    log(f"  fit on all {len(pids)} pulses ({int(F.sum()):,} measured night half-hours) ...")
    m = fit(a, F)
    ins = predict(a, m)
    unseen = np.full(len(a), np.nan)
    for i, p in enumerate(pids, 1):
        k = (a["pulse_id"] == p).to_numpy()
        mk = fit(a, F & ~k)
        unseen[k] = predict(a[k], mk)
        log(f"  pulse {int(p)} left out ({i}/{len(pids)})")
    nofit = ~np.isin(a["pulse_id"].to_numpy(), pids)     # windows without a single measured night half-hour
    unseen[nofit] = ins[nofit]
    return m, ins, unseen


def resample_fit(a: pd.DataFrame, m: dict, rng, b_mc=None) -> dict:
    """Refit with the smoothing of m on pulses resampled with replacement (for the 95% band)."""
    F = a["fit"].to_numpy(bool)
    pids = np.unique(a.loc[F, "pulse_id"])
    draw = rng.choice(pids, len(pids), replace=True)
    idx = np.concatenate([np.flatnonzero(F & (a["pulse_id"].to_numpy() == p)) for p in draw])
    b = a.iloc[idx].copy()
    bm = None if b_mc is None else np.asarray(b_mc, float)[idx]
    return fit(b, np.ones(len(b), bool), lam=m["lam"], b_mc=bm)


def curves(m: dict, n: int = 200) -> pd.DataFrame:
    """g(R) as a size factor (1 = average pulse) and f(t) as the added CO2 of an average pulse."""
    w = np.linspace(m["wlo"][0], m["whi"][0], n)
    t = np.linspace(m["tlo"], m["thi"], n)
    return pd.DataFrame({"rain_mm": w, "size_factor": np.clip(m["G"].predict(w[:, None]), 0, None) / m["gscale"],
                         "hours_since_onset": np.expm1(t),
                         "added_co2_umol": np.clip(m["F"].predict(t[:, None]), 0, None) * m["gscale"]})
