# Changelog

## Unreleased: figure layout for the manuscript

Figures only; every number, table and CSV is unchanged.

- Main figures (step 14): Fig. 1 wet/dry periods (schematic), Fig. 2 detection and partitioning (schematic), Fig. 3
  composite with three single pulses chosen by `site_config.FIGURE_PULSES`, Fig. 4 light response (legend below the
  panels, fit statistics top left).
- Appendix: A1 method on one real pulse (was Fig. 1), A2 whole record with nightly means one panel per year (was Fig. 2),
  A3 model (was Fig. 3; legends clear of the data), A4 all pulses (was A1), A5 nightly skill (was A4), B1 rain-trigger
  sensitivity redrawn around pulse-model skill on left-out pulses.
- Supplement: S1 decay comparison (FluxPulse only), S2 pulse pages (was A2).
- Removed from the figure set: the FluxPulse detection-comparison figure (step 11 still writes it to
  `method_comparison/`) and the by-year time series (now panel A2c).
- `tools/collect_manuscript_figures.py`: copies the main-text and appendix figures (PNG + PDF) into
  `figures/manuscript/` in manuscript order (01_Fig1 ... 10_FigB1), with their captions. Step 14 runs it at the
  end of every run, for any site.
- Step 08: FluxPulse no longer drawn on the pulse figures (`SHOW_FLUXPULSE = False`); all-pulses page in whole days.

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
