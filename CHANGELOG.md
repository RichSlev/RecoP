# Changelog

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
