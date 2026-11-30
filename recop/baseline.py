"""
recop.baseline - data helpers, scoring helpers and the moisture-corrected baseline B_mc (step 04).

BASELINE
  Gamma GAM (log link):  Reco ~ te(TS, SWC) + s(SWC_antecedent) + s(time)
    TS / SWC         shallow soil temperature / water (standardised by step 00 to TS_F_MDS_3, SWC_F_MDS_3)
    SWC_antecedent   3-day trailing mean of SWC
    time             days since the start of the record; a slowly varying reference level, like the
                     moving-window Rref of the standard night-time method (Reichstein et al. 2005)
  Fitted on MEASURED night NEE (NEE_VUT_REF_QC = 0, NEE > 0.01) outside the pulse windows
  (pulses excluded by timestamp). Drivers are clamped to the training range. The baseline is left
  blank more than GAP_GUARD_D days from the nearest training night (long instrument gaps).

  RECO_BASE   the baseline with the actual drivers (applied outside pulse windows)
  RECO_MC     B_mc, the moisture-corrected baseline: inside a pulse window, soil water and antecedent
              soil water are held at their median over the 6 h before rain onset (the no-rain
              counterfactual the pulse term g(R) x f(t) sits on; recop.pulse_model)

VALIDATION
  10-day blocks left out (10 folds, every 10th block per fold); leave-one-year-out as a side result.

UNCERTAINTY
  draw_baselines() samples coefficient vectors from the GAM posterior (Wood 2017); step 05 combines
  them with pulse resampling for the 95% band of R_eco(p).

Model history: docs/MODEL_VERSIONS.md.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

# =============================================================================
# SETTINGS (the final model; change only with a new entry in docs/MODEL_VERSIONS.md)
# =============================================================================
TS3, SWC3, TS5, SWC2 = "TS_F_MDS_3", "SWC_F_MDS_3", "TS_F_MDS_5", "SWC_F_MDS_2"
SOIL_QC = [c + "_QC" for c in (TS3, SWC3, TS5, SWC2)]
NEE, NEE_QC, NIGHT = "NEE_VUT_REF", "NEE_VUT_REF_QC", "NIGHT"
GOOD_SOIL_QC = [0, 1]
MEASURED_QC = 0                      # NEE_VUT_REF_QC 0 = measured; 1 = gap-filled (never used to fit or score)
MIN_RECO = 0.01                      # Gamma baseline needs NEE > 0
MISSING = -9999

BASE_COLS = [TS3, SWC3, "SWC_ANTECEDENT", "t_days"]
SWC_HELD = [SWC3, SWC2, "SWC_ANTECEDENT"]     # held at pre-rain values for the dry baseline
ANTECEDENT_HH, ANTECEDENT_MIN = 144, 48       # 3-day trailing mean, at least 1 day of data
N_SPLINES_TE, N_SPLINES_ANT, N_SPLINES_TIME = 10, 12, 60
PRE_RAIN_H = 6
GAP_GUARD_D = 10
BLOCK_DAYS, N_FOLDS = 10, 10

BLEND_H = 24
N_DRAWS, SEED = 200, 1            # posterior draws for the 95% band (RECOP_FAST=1 -> 20)
NIGHT_MIN_OBS = 4                    # nightly means need >= 4 measured half-hours
UMOL_TO_GC_HH = 1800 * 12.011e-6     # umol m-2 s-1 over one half-hour -> g C m-2


# =============================================================================
# DATA
# =============================================================================
def load_fluxnet(path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=MISSING)
    df["timestamp"] = pd.to_datetime(df["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")
    df = df.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"], keep="first").sort_values("timestamp")
    return df.reset_index(drop=True)


def load_gauge_precip(gauge_csv, timestamps: pd.Series) -> pd.Series:
    """The tower's own rain gauge (P_RAIN_1_1_1), aligned onto the FLUXNET timestamps."""
    g = pd.read_csv(gauge_csv, usecols=["datetime", "P_RAIN_1_1_1"])
    g["datetime"] = pd.to_datetime(g["datetime"])
    g = g.drop_duplicates(subset=["datetime"], keep="first").set_index("datetime")
    return pd.Series(g["P_RAIN_1_1_1"].reindex(timestamps).to_numpy(float), index=timestamps.index)


def build_deficit_clock(precip: np.ndarray, et: np.ndarray) -> np.ndarray:
    """Water-balance deficit clock D_t = max(0, D_{t-1} + ET_t - P_t) (same formula as step 01)."""
    out = np.empty(len(precip))
    run = 0.0
    for i in range(len(precip)):
        run = max(0.0, run + (et[i] if np.isfinite(et[i]) else 0.0) - (precip[i] if np.isfinite(precip[i]) else 0.0))
        out[i] = run
    return out


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["SWC_ANTECEDENT"] = df[SWC3].rolling(ANTECEDENT_HH, min_periods=ANTECEDENT_MIN).mean()
    df["t_days"] = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds() / 86400
    df["night_key"] = (df["timestamp"] - pd.Timedelta(hours=12)).dt.normalize()   # noon to noon
    return df


def load_pulses(pulses_csv) -> pd.DataFrame:
    return pd.read_csv(pulses_csv, parse_dates=["onset", "pulse_active_start", "pulse_active_end"])


def add_pulse_windows(df: pd.DataFrame, pulses: pd.DataFrame) -> pd.DataFrame:
    df["pulse_id"] = np.nan
    df["hours_since_onset"] = np.nan
    for _, r in pulses.iterrows():
        m = (df["timestamp"] >= r["pulse_active_start"]) & (df["timestamp"] <= r["pulse_active_end"])
        df.loc[m, "pulse_id"] = r["pulse_id"]
        df.loc[m, "hours_since_onset"] = (df.loc[m, "timestamp"] - r["onset"]).dt.total_seconds() / 3600
    df["in_window"] = df["pulse_id"].notna()
    return df


def metrics(obs, pred) -> dict:
    o, p = np.asarray(obs, float), np.asarray(pred, float)
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok], p[ok]
    if len(o) < 3:
        return {"n": int(len(o)), "R2": np.nan, "RMSE": np.nan, "MAE": np.nan, "Bias": np.nan}
    r = o - p
    return {"n": int(len(o)), "R2": float(1 - np.sum(r ** 2) / np.sum((o - o.mean()) ** 2)),
            "RMSE": float(np.sqrt(np.mean(r ** 2))), "MAE": float(np.mean(np.abs(r))), "Bias": float(np.mean(p - o))}


def score(df: pd.DataFrame, rows, col: str) -> dict:
    """Half-hourly and nightly-mean skill against measured night NEE."""
    o, p = df.loc[rows, NEE].to_numpy(float), df.loc[rows, col].to_numpy(float)
    m = metrics(o, p)
    g = pd.DataFrame({"k": df.loc[rows, "night_key"].to_numpy(), "o": o, "p": p}).dropna()
    agg = g.groupby("k").agg(o=("o", "mean"), p=("p", "mean"), n=("o", "size"))
    agg = agg[agg["n"] >= NIGHT_MIN_OBS]
    return {**m, "nights": int(len(agg)), "nightly_R2": metrics(agg["o"], agg["p"])["R2"]}


# =============================================================================
# BASELINE
# =============================================================================
def baseline_terms():
    from pygam import s, te
    return (te(0, 1, n_splines=[N_SPLINES_TE, N_SPLINES_TE]) + s(2, n_splines=N_SPLINES_ANT)
            + s(3, n_splines=N_SPLINES_TIME))


BASELINE_FORMULA = "Reco ~ te(TS_3, SWC_3) + s(SWC_antecedent) + s(time); Gamma, log link"


def baseline_train_mask(df: pd.DataFrame) -> pd.Series:
    soil_ok = df[SOIL_QC].isin(GOOD_SOIL_QC).all(axis=1)
    return ((df[NIGHT] == 1) & (df[NEE_QC] == MEASURED_QC) & soil_ok & (df[SWC3] > 0) & (df[SWC2] > 0)
            & (df[NEE] > MIN_RECO) & ~df["in_window"] & df[BASE_COLS].notna().all(axis=1) & df[NEE].notna())


def design(df: pd.DataFrame, cols=BASE_COLS) -> np.ndarray:
    X = df[cols].to_numpy(float, copy=True)
    X[~((df[SWC3] > 0) & (df[SWC2] > 0)).to_numpy()] = np.nan
    return X


def predict_clamped(g, X, lo, hi) -> np.ndarray:
    X = np.asarray(X, float)
    out = np.full(len(X), np.nan)
    ok = np.isfinite(X).all(axis=1)
    if ok.any():
        out[ok] = g.predict(np.clip(X[ok], lo, hi))
    return out


def fit_baseline(X, y, train):
    from pygam import GammaGAM
    g = GammaGAM(baseline_terms())
    g.gridsearch(X[train], y[train], progress=False)
    return g, X[train].min(axis=0), X[train].max(axis=0)


def refit(g, X, y, rows):
    """Same smoothing parameters, other training rows."""
    gk = copy.deepcopy(g)
    gk.fit(X[rows], y[rows])
    return gk, X[rows].min(axis=0), X[rows].max(axis=0)


def block_cv(g, X, y, train, t_days) -> np.ndarray:
    fold = ((np.asarray(t_days) // BLOCK_DAYS).astype(int)) % N_FOLDS
    out = np.full(len(X), np.nan)
    for k in range(N_FOLDS):
        gk, lo, hi = refit(g, X, y, train & (fold != k))
        out[fold == k] = predict_clamped(gk, X[fold == k], lo, hi)
    return out


def loyo(g, X, y, train, years) -> tuple[np.ndarray, list]:
    out, per_year = np.full(len(X), np.nan), []
    for yr in np.unique(years[train]):
        if (train & (years != yr)).sum() < 500:
            continue
        gk, lo, hi = refit(g, X, y, train & (years != yr))
        out[years == yr] = predict_clamped(gk, X[years == yr], lo, hi)
        m = metrics(y[train & (years == yr)], out[train & (years == yr)])
        per_year.append({"year": int(yr), **m})
    return out, per_year


def dry_baseline(df: pd.DataFrame, pulses: pd.DataFrame, g, lo, hi, cols=BASE_COLS) -> np.ndarray:
    out = np.full(len(df), np.nan)
    ok = ((df[SWC3] > 0) & (df[SWC2] > 0)).to_numpy()
    for _, r in pulses.iterrows():
        win = ((df["timestamp"] >= r["pulse_active_start"]) & (df["timestamp"] <= r["pulse_active_end"])).to_numpy()
        pre = ((df["timestamp"] < r["onset"]) & (df["timestamp"] >= r["onset"] - pd.Timedelta(hours=PRE_RAIN_H))).to_numpy()
        X = df.loc[win, cols].copy()
        for c in cols:
            if c in SWC_HELD:
                v = df.loc[pre, c].median()
                if np.isfinite(v):
                    X[c] = v
        Xa = X.to_numpy(float)
        Xa[~ok[win]] = np.nan
        out[win] = predict_clamped(g, Xa, lo, hi)
    return out


def gap_guard(t_days, train) -> np.ndarray:
    """True where the nearest training night is more than GAP_GUARD_D days away."""
    t = np.asarray(t_days, float)
    tt = np.sort(t[train])
    pos = np.searchsorted(tt, t)
    d = np.minimum(np.abs(t - tt[np.clip(pos - 1, 0, len(tt) - 1)]), np.abs(tt[np.clip(pos, 0, len(tt) - 1)] - t))
    return d > GAP_GUARD_D


def edf_report(g) -> dict:
    st = getattr(g, "statistics_", {})
    out = {"total_edf": float(st.get("edof", np.nan))}
    try:
        labels = ["te(TS_3, SWC_3)", "s(SWC_antecedent)", "s(time)"]
        per, k = {}, 0
        for i, term in enumerate(g.terms):
            if term.isintercept:
                continue
            per[labels[k]] = float(st["edof_per_coef"][g.terms.get_coef_indices(i)].sum())
            k += 1
        out["per_term_edf"] = per
    except (AttributeError, KeyError, IndexError, TypeError):
        pass
    return out


# =============================================================================
# PULSE CARBON AND UNCERTAINTY
# =============================================================================
def pulse_co2(df, rows, pred, b_dry) -> pd.Series:
    """g C m-2 per event: model minus dry baseline, summed over the window (day and night)."""
    s = pd.Series(np.asarray(pred) - np.asarray(b_dry), index=df.index)[rows]
    return s.groupby(df.loc[rows, "pulse_id"]).sum() * UMOL_TO_GC_HH


def draw_baselines(g, n, rng):
    """Coefficient vectors from the GAM posterior: N(coef_, statistics_['cov'])."""
    cov = np.asarray(g.statistics_["cov"], float)
    betas = rng.multivariate_normal(np.asarray(g.coef_, float), cov, size=n, method="eigh")
    for b in betas:
        gk = copy.deepcopy(g)
        gk.coef_ = b
        yield gk
