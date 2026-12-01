# Comparing with FluxPulse (optional)

FluxPulse (Nguyen et al., 2025, *Nature Geoscience*, doi:10.1038/s41561-025-01754-9) detects rain pulses with a
random-forest classifier and bias-corrects night-time partitioned respiration with a decaying correction factor.
RecoP compares against it but never runs it inside the pipeline, and does not redistribute its code or classifier
(the FluxPulse repository carries no licence). You make the site's FluxPulse outputs once, with your own copy of the
official code, and point `site_config.FLUXPULSE` at them.

## 1. Make the FluxPulse outputs (once per site)

1. Get the official code next to the RecoP folder:
   ```
   git clone https://github.com/ngocnguyen99/FluxPulse.git
   ```
2. Get the trained classifier (`birch_effect_detection`, saved with scikit-learn 1.2.2) from the link in
   `FluxPulse/results/ML_detection/README.md`, and set its path as `site_config.FLUXPULSE["rf_model"]`.
3. Make a separate environment for FluxPulse (its notebook needs pandas < 2.2 and the classifier scikit-learn 1.2.2):
   ```
   python -m venv <env>
   <env>/Scripts/python -m pip install -r tools/requirements_fluxpulse.txt
   ```
4. Run the official notebook, unchanged:
   ```
   <env>/Scripts/python tools/rerun_fluxpulse.py
   ```
   It executes the code cells of `scripts/Application-new-site-RF-Aug252026.ipynb` in order. The only changes are the
   classifier path, the input file, the site name and the output folder, and all of them are logged together with
   the FluxPulse commit, the notebook's SHA-256 and the package versions (`rerun_log.txt`). If the flux file has
   already been through FluxPulse, the notebook gets a copy with FluxPulse's own columns removed.
   Outputs go to `<DATA_ROOT>/data/external/fluxpulse/official_rerun/`:
   `official_<SITE>.csv` (half-hourly, with `RECO_pulse` and FluxPulse's day `Time`), `official_windows_<SITE>.csv`
   (`SOP`, `EOP`), `official_df_pulse_test.csv` (the classifier's features).

## 2. How RecoP reads them (`recop/fluxpulse.py`)

- FluxPulse's day runs from sunrise to sunrise: night half-hours before noon belong to the previous date. A window
  `[SOP, EOP]` therefore starts at the first daytime half-hour of SOP and ends at sunrise after EOP. Every step uses
  this rule (from FluxPulse's own `Time` column, or rebuilt from the FLUXNET `NIGHT` flag).
- Duplicate timestamps with different values stop the run.
- FluxPulse corrects only measured half-hours of windows longer than two days; everywhere else `RECO_pulse` equals
  `RECO_NT_VUT_REF`. This is FluxPulse's design and is reported as such.

## 3. Check them

```
python tests/check_fluxpulse.py          # the files site_config points at
python tests/check_fluxpulse.py rerun    # the official rerun outputs
```
Independent of the pipeline's code: alignment with the FLUXNET file at lags of up to ±2 h, duplicates, which
half-hours FluxPulse corrected, the correction factor per window, every FluxPulse skill number recomputed from
scratch, the detection comparison with rain support, and the classifier's inputs.

## Where FluxPulse appears in the outputs

Step 06 (skill, FluxPulse in its own windows; `skill_same_nights.csv` puts every method on the same nights), step 08
(FluxPulse line in the pulse figures), step 09 (whole-record comparison, bootstrap differences), step 11 (detection
agreement, rain support, carbon attributed), step 12 (decay and first-24-h response), step 13 (sensitivity table),
steps 14 and 15 (figures, tables, report).
