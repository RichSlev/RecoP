# Outputs: which file is which

Everything goes to `<OUTPUT_DIR>/<SITE_ID>/`. Open `report.html` first: it shows every table and figure with its caption.

## Data series

| File | Columns |
|---|---|
| `reco_p.csv` | `RECO_P` (R_eco(p), fitted on all pulses; baseline outside windows; **use for GPP**), `RECO_P_P2_5` / `_P97_5` (95% band), `RECO_P_UNSEEN` (each pulse predicted without it), `RECO_P_CV` (fully out-of-sample), `RECO_P_DAY_EXTRAPOLATED` (daytime inside a window), `GPP_P` (= RECO_P − NEE), `RECO_BASE` / `RECO_BASE_CV` (baseline), `RECO_MC` (B_mc), `RECO_NO_PULSE` (no-rain counterfactual), `pulse_id`, `hours_since_onset`, `in_model_window` |
| `reco_p_per_pulse.csv` | per pulse: rows fitted, R² / RMSE in-sample and pulse left out, Reichstein RMSE, pulse CO₂ above B_mc (95% CI) |
| `reco_p_curves.csv` | g(R) and f(t) with 95% intervals |
| `reco_p_model_specs.csv`, `reco_p_metrics.json` | settings, smoothing, skill |
| `reco_pulse_co2_per_event.csv` | pulse CO₂ above B_mc per event (g C m⁻²), 95% intervals |
| `reco_baseline.csv`, `reco_baseline_metrics.json` | step 04 |
| `precip_et_pulse_outputs_fluxnet_gauge/pulse_events.csv` | every confirmed pulse and its detection statistics |
| `site_data/site_data_check.txt` | what step 00 found in your files |
| `site_data/input_provenance.json` | the flux file used: path, size, SHA-256, rows, FluxPulse columns removed |
| `manuscript_numbers.json` | every number the paper quotes, from this run, keyed by results section / table |

## Skill, carbon, pulses

| Folder | Files |
|---|---|
| `skill/` | `skill_nightly.csv` (nightly and half-hourly R², whole record and pulse windows, per method; FluxPulse in its own windows), `skill_same_nights.csv` (every method on the same half-hours: whole record, this method's windows, FluxPulse's windows), `skill_nightly.png` |
| `missed_carbon/` | `missed_carbon_summary.csv`, `missed_by_year.csv`, `missed_per_pulse.csv`, `missed_per_pulse.png` |
| `pulse_figures/` | `pulse_XX.png` (one per pulse), `all_pulses.png` / `.pdf` (every pulse on one page), `pulse_pages.pdf` (one page each), `pulse_figures.csv` |

## Figures (`figures/`, PNG 600 dpi + PDF, 17 cm wide; captions in `captions.md`)

| File | Shows |
|---|---|
| `main/Fig1_wet_dry_concept` | Rain split into wet and dry periods by the trigger (schematic) |
| `main/Fig2_detection_concept` | Detection (rain trigger, antecedent dryness, ET confirmation) and partitioning (schematic) |
| `main/Fig3_composite` | All pulses aligned on rain onset + three single pulses (`site_config.FIGURE_PULSES`) |
| `main/Fig4_light_response` | GPP (R_eco(p) − NEE, no light used) vs FLUXNET GPP_DT |
| `appendix/FigA1_method_example` | Detection and partitioning on one real pulse: rain trigger, deficit clock, ET evidence, R_eco(p) |
| `appendix/FigA2_timeseries` | Whole record: rain + deficit, soil water + temperature; nightly NEE vs R_eco(p), one panel per year |
| `appendix/FigA3_model` | Baseline responses with 95% bands; soil water in windows vs training; g(R) and f(t) |
| `appendix/FigA4_all_pulses` | Every pulse, R_eco(p) (pulse left out) vs Reichstein 2005 (from step 08) |
| `appendix/FigA5_nightly_skill` | Measured vs modelled nightly means, every method on the same nights |
| `appendix/FigB1_threshold_sensitivity` | Rain trigger 2–10 mm / 6 h: pulse-model skill, detection, pulse CO₂, whole record |
| `supplement/FigS1_decay_comparison` | Decay comparison with FluxPulse *(FluxPulse only)* |
| `supplement/FigS2_pulse_pages.pdf` | One page per pulse: rain, soil water, R_eco(p) with 95% band, Reichstein 2005, NEE |

## Tables (`tables/`, CSV)

| File | Contents |
|---|---|
| `Table1_pulse_inventory` | Every pulse: onset, window, rain, dryness, ET z, measured data, peak, pulse CO₂ (95% CI) |
| `Table2_event_funnel` | Rain events surviving each detection step |
| `Table3_model` | Baseline and pulse-term settings, fit, skill |
| `Table4_skill` | Every series on the same measured half-hours: all nights / inside / outside windows |
| `Table4b_skill_differences` | Bootstrap 95% intervals of the differences between methods *(FluxPulse only)* |
| `Table5_per_pulse` | Per pulse: skill with the pulse left out, pulse CO₂ |
| `Table_light_response_fits` | Light-response fits, this method vs GPP_DT |
| `TableB1_threshold_sensitivity` | Per rain trigger |
| `TableS1_decay_comparison` | Decay rate b, Nguyen et al.'s method with one change per row *(FluxPulse only)* |
