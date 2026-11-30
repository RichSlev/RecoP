# Model versions

Each version is frozen: changing a setting of `recop/pulse_model.py` or `recop/baseline.py` is a new version, recorded here.
All scores are on measured night-time NEE (QC 0) only.

## RecoP v0.1.0 (30 Nov 2026): R_eco(p) = B_mc + g(R) · f(t)

- **Baseline / B_mc:** unchanged from the pipeline's final baseline (below): Gamma GAM `te(TS, SWC) + s(SWC_3-day) + s(time)`,
  soil water held at its pre-rain median inside a pulse.
- **Pulse term:** replaces the one-size multiplier `B_dry × (1 + P e^(−t/τ) + C)`. g(R): monotone-increasing spline of gauge
  rain since onset (8 basis functions); f(t): unconstrained spline of log(1 + h since onset) (6 basis functions); alternating
  least squares; all measured night NEE in the windows, no screening; smoothing chosen inside each leave-one-pulse-out fit.
- **How it was chosen** (ESA2026 talk, `talks/esa2026` in RichSlev/birch-pulse-partitioning):
  - v1 additive pulse GAM `B + s(SWC rise) + s(t)` (28 Nov 2026);
  - v2 size × decay `B + g(rain, SWC rise) × f(t)`, f forced to decrease;
  - v3 (frozen): rain only (SWC rise added nothing: 0.513 vs 0.513 across 15 configurations), window from SOP, 20 time
    splines, nested smoothing, no screening (screens lowered the fair score);
  - v4 = this version: f unconstrained (a forced-decreasing f made night-by-night staircases) and 6 time splines (20 and 12
    fitted the rain-front spike of single pulses).
- **Kapiti (KE-Kpt), 14 pulses, nightly-mean R², whole record | pulse windows:**

  | Method | whole record | pulse windows |
  |---|---|---|
  | Reichstein 2005 (RECO_NT_VUT_REF) | 0.670 | 0.204 |
  | FluxPulse (Nguyen et al. 2025), own windows | 0.333 | −6.60 |
  | R_eco(p), each pulse unseen | 0.764 | 0.616 |
  | R_eco(p), fully out-of-sample | 0.687 | – |

  Missed by Reichstein 2005: 60.1 g C m⁻² over 7 years (1.2 % of record respiration; median 3.2 g C m⁻² per pulse).
  `tests/check_kapiti.py` checks a run reproduces these numbers.
- **Port notes:** windows without a single measured night half-hour now get the in-sample prediction in `RECO_P_UNSEEN`
  (it is out-of-sample there anyway) instead of being left blank.

## Earlier history (working repository, Nov 2026)

Each version is kept as its own script so results can always be reproduced and compared.
All scores below are on measured night NEE (QC 0) only, identical half-hours for every method.

### v1 - manuscript (now legacy/04_*_published.py + legacy/05_*_published.py)
- Baseline: Gamma GAM te(Ts, SWC) + s(Ts_deep) + s(SWC_deep) + s(SWC_antecedent), NEE QC 0+1.
- Pulse stage: Gamma GAM with event terms, EDF ~114 for 14 pulses.
- Problems: trained and scored on gap-filled NEE (QC 1 = 59% of "good" night data); baseline blows up
  out of sample without clamping; pulse model fails on unseen pulses (leave-one-pulse-out R2 -0.59).

### v2 - tools/reco_v2_evaluate.py (9 Nov 2026, frozen; commit 7371dba)
- Data: measured night NEE only (QC 0) for fitting and every score.
- Baseline: Gamma GAM te(Ts, SWC) + s(SWC_antecedent) + s(time) ("reduced_time"); pulses excluded by
  timestamp; drivers clamped to the training range; blank > 10 d from a training night.
- Pulses: Reco = DRY baseline x (1 + P_i exp(-t/tau) + C); dry = soil water held at its pre-rain value;
  log P_i ~ Normal(mu, sigma) random effect, penalty by 10-fold CV over nights.
- Result (laptop, 9 Nov): lambda 1; mean peak 2.47x dry baseline, sigma 0.54 (P_i 1.20-7.31),
  plateau C 1.30, tau 21.2 h. Baseline R2 0.614 in-sample, 0.539 with 10-day blocks out (12,507 nights).
  Pulse stage R2: in-sample 0.427, night left out 0.386, pulse left out 0.288.

  | 13,601 measured night half-hours | all R2 | nightly R2 | inside pulses R2 |
  |---|---|---|---|
  | v2 in-sample | 0.472 | 0.763 | 0.316 |
  | v2 out-of-sample | 0.414 | 0.683 | 0.277 |
  | v1 current pipeline | 0.437 | 0.709 | 0.446 |
  | RECO_NT_VUT_REF | 0.415 | 0.673 | 0.163 |
  | FluxPulse | 0.258 | 0.335 | -3.276 |

- Problems seen in the pulse plots: one shared plateau C is too high for small pulses (P10, P11) and too
  low where the wet season starts (P2, P4) -> step at the window end; 4 pulses (P2, P3, P6, P14) have
  <= 2 measured first-night half-hours, so their peak is a model estimate.

### v3 - tools/reco_v3_evaluate.py (9 Nov 2026, REJECTED)
- As v2, but Reco = WET baseline x (1 + P_i exp(-t/tau)): the baseline with the actual soil water carries
  the sustained rise; the pulse is a pure transient (no plateau, no step at the window end). 3 numbers.
- Script runs v2 and v3 side by side on the same half-hours; adds the window-end step per pulse.
- Result (laptop, 9 Nov): CV chose no shrinkage (lambda 0): P_i 0.00-10.1; tau 27 h. Pulse stage R2:
  in-sample 0.368, night left out 0.225, pulse left out -0.243. Window-end step solved (median 0.01 vs
  v2 0.25), but the WET baseline spikes when later rain re-wets the soil inside a window (P3 to ~20,
  P4 ~30, P6, P11, P12): the GAM extrapolates into warm + very wet conditions rare outside pulses.
  The pulse term multiplies those spikes. Not usable.
- Same run, v2 refitted: CV chose lambda 10 (sigma 0.10 = almost one peak for all), tau 12.4 h, C 1.42;
  pulse stage R2 0.376 / 0.332 night left out / 0.302 pulse left out. The v2 lambda changed between
  runs (1 -> 10) only because start values changed: the fit needs multi-start in every fold.
- Lesson: the 878 measured half-hours (4 pulses without a measured first night) do not support
  pulse-specific peaks reliably; skill on unseen pulses ~= skill on seen pulses with one shared peak.

### v4 - tools/reco_v4_evaluate.py (9 Nov 2026, REJECTED; script kept: also runs v2 one-size)
- Reco = DRY baseline x (1 + P exp(-t/tau) + c * dSWC): one shared pulse shape (P, tau) and a plateau
  proportional to the rise in shallow soil water since just before the rain (c). 3 numbers, no NEE
  among the drivers; cannot spike (dry baseline, plateau linear in soil water).
- Run alongside: v2 one-size (constant plateau C) and the wet-baseline model (sensitivity).
- Reviewer checks built in: 95% intervals by resampling pulses; wet-baseline sensitivity; measured
  first-night half-hours per pulse ("peak estimated" if <= 2); refit without rain half-hours;
  window-end step; validation with a night left out and with the pulse never seen.
- Result (laptop, 9 Nov; 878 measured night half-hours, 95% intervals from 200 pulse resamples):
  | model | parameters | pulse R2 in / night out / pulse unseen |
  |---|---|---|
  | v4 (plateau c x dSWC) | P 2.59 [1.41, 4.36], tau 59.8 h [23, 500], c 0.104 [0, 0.175] | 0.093 / 0.054 / -0.145 |
  | v2 one-size (constant C) | P 3.31 [2.04, 7.29], tau 10.6 h [2.1, 20.0], C 1.45 [1.09, 1.80] | 0.364 / 0.330 / 0.311 |
  | wet baseline (sensitivity) | P 3.91 [2.49, 6.44], tau 17.9 h [6.1, 30.5] | -0.931 / -1.058 / -1.133 |
  v4 fails: the soil-water rise does not scale the plateau (P7: model 10-12 vs measured 4-5; tau CI
  reaches its bound). Wet baseline fails (supports the dry counterfactual). v2 one-size is stable:
  unseen-pulse skill ~= seen; without rain half-hours P 2.90, tau 11.6 h, C 1.43, R2 0.354.
  Remaining weakness of v2 one-size: constant plateau too high in P1, P5, P8, P10 (after 48 h
  1.3-2.4x); median window-end step 0.27.

### FINAL (decided by Richard, 9 Nov 2026): v2 one-size - tools/reco_final_candidate.py
- Reco = DRY baseline x (1 + P exp(-t/tau) + C); one P, tau, C for all pulses; baseline reduced_time on
  measured (QC 0) non-pulse nights; Gamma deviance, pulses weighted equally.
- Laptop result: P 3.31 [2.00, 6.84], tau 10.6 h [1.6, 20.1], C 1.45 [1.11, 1.82] (95%, pulses resampled).
  Pulse stage R2 0.364 / 0.330 night out / 0.311 pulse unseen. Whole record (13,601 measured night
  half-hours): 0.470 in-sample, 0.412 out-of-sample; nightly 0.761 / 0.682. Inside windows 0.264 / 0.236.
  Same half-hours: current pipeline 0.437, RECO_NT 0.415, FluxPulse 0.258.
- Environmental drivers of pulse size (tools/reco_env_drivers.py, 20 tests, rule: slope 95% interval
  excludes 0 AND better on unseen pulses): only "rain in previous 30 d -> plateau" passed (slope +0.28
  [0.07, 0.52], unseen R2 0.375 vs 0.311); not adopted (multiple testing; simplicity). Report all tests in
  the Supplement as "no detectable dependence of the peak on antecedent dryness; suggestive link of the
  plateau to antecedent rain". The gauge-only deficit-peak correlation (0.68) was the gauge-gap artefact.

### FINAL, in the pipeline (9 Nov 2026): steps 04 + 05, code in `reco_model.py`
The FINAL model above with the two review fixes accepted by Richard (docs/ISSUES.md V4, V5):
- Fit (V5): least squares, every half-hour weighted equally, measured night NEE (QC 0) inside the windows,
  NEE <= 0.01 KEPT, half-hours with gauge rain left out of the fit (scored on all). Review run on the laptop:
  P 1.72, tau 7.3 h, C 1.24; bias -0.16 (-5.6%); unseen-pulse R2 0.280; first night 1.00; no spikes.
- Window end (V4): linear hand-over to the baseline over the last 24 h of each window (median step 0.27 -> 0.02).
- Uncertainty (V6): 200 baseline coefficient draws from the GAM posterior x 200 pulse resamples ->
  RECO_P_P2_5 / _P97_5 and pulse CO2 per event with 95% intervals.
- Out-of-sample series RECO_P_CV = baseline with 10-day blocks left out + pulse stage with the night left out.
- Every score (steps 05, 06, 09) on measured night NEE only.
- Laptop run 9 Nov 2026 (measured night NEE only): baseline 12,507 / R2 0.614 / 10-day blocks 0.539; pulse stage
  845 half-hours, R2 0.358 in-sample / 0.324 night left out / 0.290 pulse never seen; whole record R2 0.473 vs
  RECO_NT_VUT_REF 0.415 and FluxPulse 0.258. Leave-one-year-out switched off (meaningless with s(time): R2 -3.8e22).
- The published model (v1) is kept in `legacy/` (04, 05 and the step-12 diagnostics); tools/explore_reco_models.py,
  tools/review_checks_v3_v6.py and analyses/precip_threshold_sensitivity_v2.py load it from there.
