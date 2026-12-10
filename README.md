# RecoP

**Pulse-aware ecosystem respiration for eddy-covariance flux partitioning in drylands.**

When rain falls on dry soil, respiration jumps within hours and decays over days: the Birch effect. Standard night-time partitioning (Reichstein et al. 2005, FLUXNET `RECO_NT_VUT_REF`) models respiration from temperature alone, so it misses these pulses. RecoP models them explicitly:

```
R_eco(p) = B_mc + g(R) · f(t)      inside a rain pulse
R_eco    = baseline                everywhere else
```

| Term | What it is |
|---|---|
| **B_mc** | *Moisture-corrected* baseline: a Gamma GAM `te(soil T, soil water) + s(3-day soil water) + s(time)` fitted on measured night-time NEE outside pulses, with soil water held at its pre-rain level inside a pulse (the no-rain counterfactual) |
| **g(R)** | Pulse size: a monotone-increasing spline of gauge rain since rain onset (mm) |
| **f(t)** | Time course: an unconstrained spline of log(1 + hours since rain onset) |
| **Pulse windows** | Found from **rain and evapotranspiration only**: ≥ 5 mm in 6 h, on soil drier than the site's median, with an ET response above a background null. NEE is never used to find or time a pulse |

g and f are penalised regression splines (a generalised additive model), fitted by alternating least squares to measured (QC 0) night-time NEE. Every pulse is also predicted by a fit **without that pulse** (leave-one-pulse-out), which is how the method is scored.

## Quick start

1. **Install** (Anaconda Prompt, in the repository folder):
   ```
   pip install -r requirements.txt
   ```
2. **Point it at your site**: open `site_config.py`, set `SITE_ID` (the FLUXNET code, e.g. `US-SRM`) and `DATA_ROOT` (the folder with the site's `FLX_<SITE_ID>_..._FULLSET_HH_....csv`). Leave `FLUX_FILE`, `RAIN` and `SOIL` as `None` to use the FLUXNET file as downloaded. Save.
3. **Run**: `python run_all.py` (or open `run_all.py` in Spyder and run it). About 15–40 min.
4. **Look**: open `<OUTPUT_DIR>/<SITE_ID>/report.html`.

Full guide for a new site: [`docs/ADD_A_SITE.md`](docs/ADD_A_SITE.md). No data yet? `python tests/run_synthetic_test.py` builds a synthetic site and runs everything.

### Compare with FluxPulse (optional)

RecoP never runs FluxPulse (Nguyen et al. 2025) itself and does not redistribute its code or classifier. Make the site's FluxPulse outputs once with the official notebook, run unchanged by `tools/rerun_fluxpulse.py`, then set `COMPARE_NGUYEN = True` and the paths in `site_config.FLUXPULSE`. Every step reads them through `recop/fluxpulse.py`, which applies FluxPulse's own window rule (its days run from sunrise to sunrise). Guide: [`docs/FLUXPULSE.md`](docs/FLUXPULSE.md). With `COMPARE_NGUYEN = False` every FluxPulse comparison is skipped.

## What you get

| Output | |
|---|---|
| `reco_p.csv` | half-hourly `RECO_P` (use for GPP) with 95% band, `RECO_P_UNSEEN` (each pulse predicted without it), `RECO_P_CV` (fully out-of-sample), `GPP_P`, the baseline and B_mc |
| `skill/` | nightly-mean R² against measured night-time NEE, whole record and pulse windows: Reichstein 2005, FluxPulse (optional), R_eco(p); and every method on the same nights |
| `missed_carbon/` | respiration Reichstein 2005 misses inside pulses (g C m⁻²): total, % of the record, per year, per pulse |
| `pulse_figures/` | **one figure for every pulse**, R_eco(p) vs Reichstein 2005 with the missed CO₂ shaded, plus an all-pulses page |
| `tables/`, `figures/` | every table and figure of the paper and appendix, including the rain-trigger sensitivity analysis (Appendix B) |
| `report.html` | everything above on one page |
| `manuscript_numbers.json` | every number the paper quotes, from this run, keyed by the section that uses it |

Details: [`docs/OUTPUTS.md`](docs/OUTPUTS.md).

## Pipeline (`steps/`)

| Step | Does |
|---|---|
| 00 | Read the site's files and write standardised copies, plus a data check |
| 01 | Detect pulses from rain + ET (trigger → antecedent dryness → ET evidence vs a background null) |
| 02, 03 | Cross-check the rain onset with an independent rain-event detector |
| 04 | Baseline and moisture-corrected baseline B_mc; 10-day-block validation |
| 05 | R_eco(p): fit g(R)·f(t), leave-one-pulse-out, 95% band, pulse CO₂ |
| 06 | Skill: nightly R² vs Reichstein 2005 and (optional) FluxPulse |
| 07 | Carbon missed by Reichstein 2005 |
| 08 | One figure per pulse |
| 09–12 | FluxPulse comparisons *(optional)* and the GPP light-response check |
| 13 | Appendix B: rerun for rain triggers of 2–10 mm / 6 h |
| 14, 15 | Every figure, every table, `report.html` |

Restart from any step: `ONLY_FROM = "05_"` in `run_all.py`. The method in full: [`docs/METHOD.md`](docs/METHOD.md). Model history: [`docs/MODEL_VERSIONS.md`](docs/MODEL_VERSIONS.md).

## Repository layout

```
site_config.py      the only file you edit
run_all.py          runs every step
recop/              the method: paths, config, baseline, pulse_model, skill, carbon, fluxpulse, style
steps/              00_ ... 15_  one script per pipeline step (each runs on its own too)
tools/              rerun_fluxpulse.py: make FluxPulse outputs with the official notebook (optional)
tests/              rule and input tests, a synthetic end-to-end run, run-to-run and FluxPulse checks
docs/               METHOD, ADD_A_SITE, OUTPUTS, FLUXPULSE, MODEL_VERSIONS
```

## Tests

```
pytest tests/                                           # non-circularity rules and input guards
python tests/run_synthetic_test.py                      # whole pipeline on a synthetic site
python tests/verify_same_results.py <earlier> <new>     # two runs agree (FluxPulse comparison set apart)
python tests/check_fluxpulse.py                         # audit the FluxPulse inputs and every FluxPulse number
python tests/check_kapiti.py                            # KE-Kpt: the published numbers
```
The rules are: detection never reads NEE; the baseline never sees pulse data; a pulse's left-out prediction does not depend on that pulse; only measured night-time NEE is fitted and scored. Step 00 removes any columns a FluxPulse run added to the flux file and records the file's SHA-256 (`site_data/input_provenance.json`). GitHub Actions runs the tests and the synthetic site on every push.

## Data

The FLUXNET data are not redistributed here. KE-Kpt: FLUXNET FULLSET half-hourly file and the tower's rain gauge, from ILRI (see the paper's data availability statement). The synthetic site in `tests/` runs the whole pipeline without any data.

## Citation

If you use RecoP, please cite the software (`CITATION.cff`; every release is archived on Zenodo with its own DOI) and:
Slevin, R., Odongo, V., Leitner, S., Merbold, L. *R<sub>eco(p)</sub>: a pulse-aware ecosystem respiration model for eddy-covariance flux partitioning in East African semi-arid savannas* (in preparation).

## Licence

MIT (see `LICENSE`).
