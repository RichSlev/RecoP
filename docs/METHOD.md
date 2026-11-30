# Method

## 1. Pulse detection (step 01): rain and ET only

NEE is never read to find, confirm or time a pulse. It is only the response the model is fitted to and scored against (tested: `tests/test_rules.py`).

1. **Rain trigger.** The rolling 6-h sum of tower-gauge rain reaches 5 mm. Rain onset (SOP) is traced back to the first wet half-hour.
2. **Antecedent dryness.** The water-deficit clock `D_t = max(0, D_{t−1} + ET_t − P_t)` must be at or above its running median at onset.
3. **ET evidence.** Daily ET after the rain is standardised against the 14 days before (a z-score: how many standard deviations above the pre-rain mean). The event is confirmed when the z-score beats the 95th percentile of the same statistic on 200 random no-rain dates.
4. **Window.** From SOP to the first day ET falls back below z = 1 (EOP). Overlapping windows are merged.

Steps 02–03 cross-check the onset with an independent multi-stage rain-event detector.

## 2. The model (steps 04–05; `recop/baseline.py`, `recop/pulse_model.py`)

```
R_eco(p) = B_mc + g(R) · f(t)      inside pulse windows
R_eco    = baseline                everywhere else
```

**Baseline (step 04).**
- Gamma GAM, log link: `te(TS, SWC) + s(SWC_3-day) + s(time)`. `s(time)` is a slowly varying reference level, like the moving-window reference respiration of the standard night-time method.
- Training: measured night-time NEE (QC 0, NEE > 0.01) with soil QC 0/1, outside pulse windows (by timestamp).
- Drivers clamped to the training range; left blank more than 10 days from the nearest training night.

**B_mc, the moisture-corrected baseline.** The baseline inside a pulse window with soil water and antecedent soil water held at their median over the 6 h before rain onset; temperature and time keep their real values. It is what respiration would have been without the rain.

**Pulse term (step 05).**
- `R` = gauge rain accumulated from 6 h before onset (mm); `t` = log(1 + hours since onset).
- `g(R)`: penalised regression spline, 8 basis functions, constrained to increase (more rain, larger pulse).
- `f(t)`: penalised regression spline, 6 basis functions, unconstrained (the pulse may rise or fall with time).
- Fit: alternating least squares (8 rounds) to the excess of measured (QC 0) night-time NEE over B_mc, inside the windows; no screening. Smoothing penalties by generalised cross-validation on the rows given.
- Guards: the added CO₂ is floored at 0 and capped at the 99th percentile of the training excess; R and t are clamped to the training range; over the last 24 h of each window the model hands over linearly to the baseline.

**Daytime.** The pulse term is fitted on night-time NEE only. Inside a window, daytime values are the same model carried through the day with the daytime B_mc, exactly as the standard night-time method carries its night-fitted temperature response into the day. These half-hours are flagged in `reco_p.csv` (`RECO_P_DAY_EXTRAPOLATED`) so they can be treated separately; daytime pulse respiration cannot be validated against NEE, because daytime NEE includes photosynthesis.

## 3. Validation and scores

- Every score uses measured NEE only (QC 0). Gap-filled NEE is the output of another model.
- **Leave-one-pulse-out:** every pulse is predicted by a fit without it, with the smoothing re-chosen inside each fit, so the left-out pulse never influences its own prediction (`RECO_P_UNSEEN`; tested).
- **Baseline:** 10-day blocks left out (10 folds). `RECO_P_CV` = `RECO_P_UNSEEN` inside windows + the block-CV baseline outside them (fully out-of-sample).
- **Headline score (step 06):** R² of nightly means (nights with ≥ 4 measured half-hours), each method on its own nights, for the whole record and inside pulse windows. Methods: Reichstein 2005, FluxPulse in its own windows (optional), R_eco(p), R_eco(p) fully out-of-sample.
- **Step 05 / Table 4:** every series on the same half-hours, half-hourly and nightly R², all nights / inside / outside windows.

## 4. Missed carbon (step 07)

Sum over every half-hour inside the pulse windows (day and night) of `RECO_P_UNSEEN − RECO_NT_VUT_REF`, × 1800 s × 12.011 × 10⁻⁶ → g C m⁻². Reported as a total, as % of the whole-record Reichstein respiration, per year and per pulse.

## 5. Uncertainty

N = 200 draws (`RECOP_FAST=1`: 20): baseline coefficients from the GAM posterior (`N(β̂, V_β)`) give B and B_mc; pulses are resampled with replacement and g·f refitted on that B_mc with the same smoothing. This gives a 95% band for every half-hour (`RECO_P_P2_5`, `_P97_5`), for pulse CO₂ per event, and for g and f.

## 6. GPP check (step 10)

`GPP_P = RECO_P − NEE` is built without light data. A rectangular hyperbola is fitted to GPP vs PPFD and compared with FLUXNET `GPP_DT_VUT_REF`.

## 7. Sensitivity (step 13)

The whole method (steps 01, 04, 05) is rerun for rain triggers of 2, 3, 5, 7.5 and 10 mm / 6 h with everything else fixed, including the ET background null (built once at 5 mm). The 5 mm rerun must equal the main run.
