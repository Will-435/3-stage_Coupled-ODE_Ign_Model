# INSANEDOC modelling comparison

This folder contains one input CSV, a pandas cleaning script, three separate model scripts, and matplotlib outputs. It uses the actual fire/no-fire trials from Appendix A rather than manufacturing outcomes from digitised boundary curves.

## Start here

From this folder, using Python 3.11 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

On Windows, activate with `.venv\Scripts\activate` instead. No installation commands are executed by the supplied scripts. The extracted CSV is already included; rerunning OCR is not needed to run the models.

Or run the steps separately:

```bash
python clean_data.py
python regularised_logistic.py
python restrained_gam.py
python bayesian_hierarchical.py
python compare_models.py
```

Each method accepts `--data`, `--output` (tables), `--figures` (PNGs), `--seed` and an optional `--fluid`, such as `--fluid JP-8`. Use matching data, seed and fluid filters across methods for a fair comparison. `compare_models.py` checks identical held-out trials and plotted conditions before comparing results.

The default Bayesian run uses four chains, 1,000 warmup iterations and 1,000 retained draws per chain. A shorter exploratory run can use `--draws 300 --tune 500 --chains 2`, but inspect the reported convergence diagnostics before interpreting its intervals. The frequentist scripts default to 100 whole-day bootstrap replicates; `--bootstrap 0` produces point estimates only.

## Data and cleaning

`../data/input/numerical/models_transcription/insanedoc_input.csv` is the single input. Its source is Johnson, Roth and Moussa, **Hot Surface Ignition Tests of Aircraft Fluids**, AFWAL-TR-88-2101 (1988), the local `INSANEDOC.pdf`, Appendix A, PDF pages 143–195.

The input contains **1,859 transcribed candidate trial records** from across all 53 appendix pages. It is a provisional multi-pass transcription, not a certified exact count or a claim that every original row has been completely recovered. The initial exploratory extraction had only 1,208 numerical rows. This second pass combines the PDF text layer, full-page OCR and individual-row OCR, with manually checked fluid-heading transitions and a fully manually transcribed noisy page 144. Original pages should be consulted for final research validation.

The default cleaner currently retains **1,660 rows** and exports **199 excluded rows with reasons**. It rejects missing/invalid measurements, unresolved numerical conflicts, and fire symbols read only by a glyph classifier until they receive visual review. It preserves real repeat experiments even when their measurements are identical. Source dates used for grouping are reconstructed from headings, including continuations across page breaks; an inconsistent year in a source heading is recorded in the notes.

Cleaning exports:

- `../data/input/numerical/models_transcription/cleaned/all_fluids.csv`
- `../data/input/numerical/models_transcription/cleaned/JP-4.csv`
- `../data/input/numerical/models_transcription/cleaned/JP-8.csv`
- `../data/input/numerical/models_transcription/cleaned/MIL-H-5606.csv`
- `../data/input/numerical/models_transcription/cleaned/MIL-H-83282.csv`
- `../data/input/numerical/models_transcription/cleaned/MIL-L-7808.csv`
- `../data/input/numerical/models_transcription/cleaned/excluded_rows.csv` and `cleaning_summary.json`

The cleaner retains source-unit columns and adds SI columns; it never overwrites the input. To resolve an excluded record, check its source page, edit a copy of the input with the verified values and reading status, and run the cleaner with `--input your_checked_copy.csv`. Missing ignition delays remain missing. Fluid temperature is not present as a varying measured input in this appendix and is not invented or included in the models.

### Input column dictionary

| Column | Meaning |
|---|---|
| `trial_id` | Stable source-page/row-position identity; repeated numeric values are still separate trials |
| `fluid_type` | Source labels 5606, 83282, 7808, JP-4 or JP-8; the cleaner maps the first three to MIL specifications |
| `air_velocity_ft_s` | Published ventilation velocity, ft/s |
| `air_temp_F` | Published ventilation temperature, F |
| `air_pressure_psia` | Published absolute ventilation pressure, psia |
| `surface_temp_F` | Published initial duct temperature before injection, F |
| `ignition` | 1 = fire; 0 = no fire |
| `ignition_delay_s` | Recorded delay for a fire, where readable; unused by these three models |
| `apparatus` | Simple duct or high-realism apparatus |
| `injection_mode` / `injection_location` | Spray direction or stream/drip location reconstructed from headings |
| `heating_method`, `duct_configuration`, `orientation` | Recorded apparatus configuration, reconstructed from test sections/headings |
| `baffle_present`, `bleed_air_flow` | Special scenario flags |
| `test_day` | Experimental-day grouping, spanning page breaks |
| `pdf_page`, `appendix_page`, `source_y` | Source location for checking a reading |
| `raw_row_text` | Individual-row OCR, preserved for comparison with selected numerical values |
| `outcome_reading_method`, `extraction_status`, `transcription_notes` | How the reading was obtained and whether review is needed |

The cleaner adds `surface_temp_C`, `air_temp_C`, `air_velocity_m_s`, `air_pressure_kPa`, `log_air_pressure`, `test_group` and `scenario`. `scenario` combines apparatus, mode, location, heating, duct configuration, orientation, baffle and bleed-flow flags. Unrecorded injection flow-rate/duration variation is not reconstructed as invented numerical inputs; it remains a limitation of these initial models.

## Theory: what differs between the methods?

All models estimate the conditional probability of the report's ignition outcome. They do not estimate aircraft fire frequency per flight hour. Each uses surface temperature, ventilation velocity, air temperature, log pressure, fluid and apparatus/leak-scenario information. A non-decreasing surface-temperature effect is an explicit modelling assumption within each chosen regime. Boiling-regime changes may require relaxing that assumption in later research.

### 1. Regularised logistic baseline

`logit(p_i) = beta_0 + beta_T * standardised(Ts_i) + beta_env' * standardised(x_i) + categorical effects`

The fitted coefficients minimise:

`sum_i [log(1 + exp(eta_i)) - y_i*eta_i] + lambda/2 * beta' * P * beta`.

The intercept is unpenalised. Other coefficients receive L2 shrinkage; the surface-temperature coefficient is constrained to be positive. Four candidate penalty strengths are compared using three-fold grouped cross-validation on training days only.

Advantages: a readable baseline, stable coefficients and limited complexity. Limitations: environmental effects are linear in log odds, scenario effects are fixed, and sparse groups still require sharing assumptions. Coefficients are associations in this designed dataset, not causal estimates.

### 2. Restrained binomial GAM

`logit(p_i) = beta_0 + beta_T*standardised(Ts_i) + f_V(V_i) + f_A(Tair_i) + f_P(log(P_i)) + categorical effects`.

Each environmental function uses a cubic B-spline with **four knots**. A second-difference penalty discourages unnecessary curvature. Penalty strength is selected by the same grouped training procedure. Surface temperature remains a positive linear term, so the model is deliberately restrained: smooth environmental functions shift the conditional probability transition.

Advantages: captures curved, potentially non-monotone ventilation effects without a large black-box learner. Limitations: few independently varied settings constrain smoothness identification; additivity omits interactions; fixed categorical effects do not partially pool. The spline coefficients individually have little physical meaning. Small intervals do not remove source/transcription uncertainty.

### 3. Bayesian hierarchical threshold model

Use `t_i=(Ts_i-550)/100` and:

`Y_i ~ Bernoulli(logistic((t_i - mu_i)/width))`

`mu_i = mu0 + fluid_offset[fluid_i] + beta_env' * standardised(x_i) + scenario_effect_i + day_offset[day_i]`.

`mu_i` is a threshold location in 100 C units. Fluid effects share a learned scale, so sparse fluids borrow information. Day effects have a learned spread. `width > 0` controls the steepness of the ignition transition and is shared initially to restrain complexity.

Priors in the supplied code:

- `mu0 ~ Normal(0, 1.5)` in threshold units.
- Centred fluid offsets use standard-normal latent effects and `tau_fluid ~ HalfNormal(1)`.
- Environmental and scenario coefficients use `Normal(0, 0.75)`.
- Day effects use standard-normal latent effects and `tau_day ~ HalfNormal(0.35)`.
- `width ~ LogNormal(log(0.25), 0.6)`, a median prior width of 25 C.

PyMC runs NUTS sampling. Posterior mean probabilities are used for validation. Held-out/new-day predictions integrate a newly drawn day effect; no held-out outcomes are used to estimate that effect. The saved 95% bands include both posterior parameter uncertainty and new-day variability. These bands have a different scope from the frequentist bootstrap bands.

Advantages: partial pooling, explicit day variation and posterior uncertainty. Limitations: prior sensitivity, a shared transition-width assumption, correlated environmental inputs and potential sampling difficulties. The posterior reflects the specified model and recorded data; it does not remove transcription error or establish transfer to a different engine.

Optional sensitivity run:

```bash
python bayesian_hierarchical.py --temperature-error-c 13.9 --output ../data/output/numerical/models/bayesian_temperature_sensitivity --figures ../data/output/visual/models/bayesian_temperature_sensitivity
```

This integrates a **uniform bounded** temperature-error assumption using nine-point quadrature. It is not a claim that the report measured a uniform error distribution. The default run does not introduce a temperature-error distribution, to keep the initial comparison transparent. Systematic thermocouple bias is a separate possible extension.

## Comparison and outputs

A deterministic approximately 80/20 split holds out complete experimental days, preserving continuation pages. The split requires all test fluids and categorical scenarios to occur in training. Continuous input support may still be sparse. Hyperparameter selection and spline/scaling fitting use training data only. Grouped tuning can encounter rare scenario categories absent from a fold; they use the reference coding and emit a warning. This is a limitation of sparse scenario coverage, not additional experimental support.

Each method saves its tables to `../data/output/numerical/models/<method>/` and its PNGs to `../data/output/visual/models/<method>/`:

- `metrics.json`: grouped holdout log loss, Brier score and ROC AUC, with data fingerprint and day identities.
- `heldout_predictions.csv`: the same held-out trial IDs and outcomes, plus predictions.
- `probability_curves.csv` and `probability_curves.png`: conditional curves per fluid.
- `validation.png` and `calibration.csv`: held-out calibration and predictions.
- `thresholds.csv`: T10, T50 and T90 where the curve crosses that probability **inside its plotted temperature span**. Values outside the span are left unavailable. These are model quantiles, not historical MHSIT or validated safety limits.

The plotted scenario for each fluid is its most common training scenario. Other conditions come from one actual observed trial near that scenario's median conditions. The same operating point and temperature grid are used for all methods. Nearby 0/1 trial markers have somewhat different environmental conditions and are not empirical probabilities at every plotted temperature. This is a conditional comparison, not a marginal average over every apparatus.

The frequentist intervals resample whole experimental days, conditional on the selected penalty and feature map. They omit uncertainty in model selection, metadata and transcription. The Bayesian script additionally saves `posterior.nc`, `posterior_summary.csv` and `sampling_diagnostics.json`. Inspect divergences, R-hat and effective sample size; the script explicitly reports if its diagnostic criterion is not met.

`compare_models.py` saves the combined curve plot and validation comparison under `../data/output/numerical/models/comparison/` (table) and `../data/output/visual/models/comparison/` (plots). A better score on this single split does not establish universal superiority. Subsequent research should repeat grouped validation and test sensitivity to source selection, priors, measurement error and unmodelled leak details.

## Reproducibility and limitations

The source CSV is supplied so the modelling scripts are portable. The extraction working files in `../data/input/numerical/models_transcription/extraction/` and `../data/input/visual/models_transcription/extraction/` (scripts in `extraction/`) record how it was recovered from the scan, including OCR boxes, fluid transitions and manually checked page values. It is not needed for model execution. Some handwritten/poorly scanned records may still be omitted or misread, and unflagged rows are not all individually visually certified. The original PDF remains the authority.

The programme's 50 F temperature steps, adaptive stopping rule, missing fluid-temperature sweep, coupled pressure/velocity settings and apparatus dependence all remain relevant. The models condition on the observed test design. They cannot substantiate very small ignition probabilities simply by extending a sigmoid curve beyond observed mixed outcomes.

Research and API references:

- Colwell and Reza (2005): https://doi.org/10.1007/s10694-005-6388-6
- Tang et al. (2022): https://pmc.ncbi.nlm.nih.gov/articles/PMC9434596/
- Ulcay (2020): https://doi.org/10.25394/PGS.12252905
- PyMC 5 sampling API: https://www.pymc.io/projects/docs/en/v5.28.1/api/generated/pymc.sample.html
- Spline basis API: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html

