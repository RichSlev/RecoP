# Changelog

## 1.0.0 (unreleased)

Results for R_eco(p), Reichstein 2005, detection, missed carbon, GPP and the sensitivity analysis are unchanged
(`tests/verify_same_results.py`). Only the FluxPulse comparison changes.

- FluxPulse inputs are read through one module, `recop/fluxpulse.py`, by every step.
- **Fix:** FluxPulse windows now follow FluxPulse's own day rule (sunrise to sunrise). Steps 06 and 09 dropped the
  last day and night of every window (cut at EOP 00:00); steps 11 and 12 started windows at SOP 00:00, adding the
  night before the pulse.
- FluxPulse outputs come from the official notebook run unchanged (`tools/rerun_fluxpulse.py`,
  `tools/requirements_fluxpulse.txt`, `docs/FLUXPULSE.md`); `site_config.FLUXPULSE` points at them.
- Duplicate FluxPulse timestamps with different values stop the run (previously the first was kept silently).
- Step 00: removes columns a FluxPulse run added to the flux file, stops on conflicting duplicate timestamps, and
  writes `site_data/input_provenance.json` (file, size, SHA-256).
- Step 06: `skill_same_nights.csv`, every method on the same nights.
- Step 11: ERA5 rain support from `P_ERA` (was labelled ERA5 but read `P_F`).
- Step 15: `manuscript_numbers.json`.
- Tests: `test_inputs.py` (input guard, FluxPulse day rule), `verify_same_results.py`, `check_fluxpulse.py`.
- Clean-up: legacy manuscript constants and comments, unused imports.

## 0.1.0 (30 Nov 2026)

First release, Kapiti (KE-Kpt).

- R_eco(p) = B_mc + g(R) · f(t): the ESA2026 "v4" pulse model, frozen (`recop/pulse_model.py`).
- Pipeline restructured from `birch-pulse-partitioning` into the `recop/` package and `steps/` 00–15.
- New steps: 06 skill (nightly-mean R² vs Reichstein 2005 and, optionally, FluxPulse), 07 carbon missed by
  Reichstein 2005, 08 one figure per pulse.
- Every manuscript output kept: detection cross-checks, FluxPulse comparisons, GPP light-response check, rain-trigger
  sensitivity (Appendix B), all figures and tables, `report.html`.
- Site set by its FLUXNET code: the FULLSET file, rain gauge (`P`) and shallowest soil probes are found automatically.
- `COMPARE_NGUYEN` switch for the FluxPulse comparison.
- Tests for the non-circularity rules and a synthetic end-to-end run, on GitHub Actions.
