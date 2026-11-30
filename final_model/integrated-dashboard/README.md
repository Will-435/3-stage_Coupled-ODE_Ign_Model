# Hot-surface ignition dashboard (JP-8)

One dashboard for JP-8. It brings together:
- **the physical model, ODE3**, with the Monte Carlo leak rig built on it (`../../old models/monte-carlo-ignition`)
- **the final-optimisation comparison charts** (`../../old models/mdm3_final_optimisation`), with ODE3 in place of its coupled ODE
- **Bayesian uncertainty for ODE3**, using the shared `../ODE3/bayes_uncertainty_ode3.py` implementation from [Samuel Bennett's PR #54](https://github.com/Will-435/GAM-Logistic_Regression_Ignition_Threshold_mapping/pull/54)

## Data

Everything is fitted to, and scored on, the **Appendix A workbook**:

`data interrogation/Appendix_A_Hot_Surface_Ignition_Data (4)_6786771438545964822.xlsx`

It uses **JP-8 streams at location 5, with the baffle tests excluded, and 15 uninformative test rows left out (27 Nov 2026)**. That is 77 trials:
- 32 fires and 45 non-fires
- 8 test dates

The rows left out (`UNINFORMATIVE_ROW_IDS` in `../ODE3/bayes_uncertainty_ode3.py`, also exposed by the exporter) are:
- the ventilation-air-pressure tests 1556–1558, 1560–1562 and 1586–1588
- the high-speed trials 1617–1619 of 26 Apr 1988
- the baffle tests 1785–1787, already excluded

All 12 that were in the stream set are non-fires. The ventilation-air-pressure tests 1559, 1584 and 1585 stay in.

Before 27 Nov the fits used all 89 trials. Those were the rows of ODE3's first JP-8 fit, checked row by row against `jp8_trials_clean.csv`, and the same 89 trials the final-optimisation dashboard used. `--exclude-rows ""` reproduces that set.

## Run it

```bash
open "/Users/williambarry/Bristol/Year 3/Mathematical and Data Modelling/final_model/integrated-dashboard/index.html"
```

Everything runs locally, offline. The inputs on the left drive every section.

## What is on the page (top to bottom)

1. **Ignition probability** and **What does screening miss or flag?**
   - The first is probability against surface temperature at your air conditions, for ODE3 and logistic regression, each with a 95% credible band. Nearby trials are shown as points.
   - The second shows missed fires and false flags on held-out test dates for five policies: the fixed 200 °C screen, ODE3 and logistic regression at a 50% cutoff, and both at the 95% recall target.
2. **Comparison with the final-optimisation models: Where are the boundaries?** The 50% boundaries against air speed for ODE3 and logistic regression, each with a band, plus Table 9 (at its nominal conditions), the fixed 200 °C screen and your conditions.
3. **Bayesian uncertainty in the physical model.** Three panels show the surface temperature at which ODE3 predicts ignition probabilities of 50%, 10% and 1%, against air speed. Each has a median and 95% credible band, and the fixed 200 °C screen for reference. The lower edge of each band is the conservative design temperature. A grey region marks air speeds faster than any trial.
4. **Monte Carlo leak simulation.**
   - Summary tiles. The leak-event probability carries its 95% credible interval and a data-support flag.
   - Flow lines, droplet sizes by outcome, and the outcomes table.

## The Bayesian model

`../ODE3/bayes_uncertainty_ode3.py` owns the recommended priors, workbook selection, adaptive Metropolis sampler and diagnostics. `ode3_model.py` imports those priors, and the exporter calls that sampler against `ode3_model.py` directly. Sam's original PR used five parameters and air-only cooling; the shared implementation uses the current six-parameter droplet-and-air ODE3, with the same prior on the additional air cooling rate. It also retains the current 77-trial selection instead of the PR's hard-coded 89 trials.

**ODE3.** The gas next to the wall is heated by the surface and cooled by the droplet and the ventilation air, $dT/dt = k_s(T_s - T) + k_g(T_L - T) + k_a(T_a - T)$. For sprays, only the air cools it. So the model has six parameters: $\log k_s$, $\log k_g$, $\log k_a$, $\log t_{g,0}$, $\log\sigma$ and $b$. The posterior combines:
- ODE3's priors, which are Samuel's recommended priors from `ODE3/bayes_uncertainty_ode3.py` (ported 27 Nov, with $\log k_a$ given the same prior as $\log k_g$): $\log k_s, \log k_g, \log k_a \sim N(0, 2^2)$, $\ln t_{g,0} \sim N(\ln 1\ \mathrm{s}, 1.5^2)$, so 0.05 to 19 s is the plausible range for the still-air gas time, $\log\sigma \sim N(\ln 30\ \mathrm{K}, 1^2)$ and $b \sim$ half-normal(2). All sit inside ODE3's bounds. Before 27 Nov the rates had $N(0, 3^2)$, $t_{g,0}$ had width 1, and $\sigma$ and $b$ were flat. Without the $t_{g,0}$ prior, the JP-8 fit ran to its 30 s bound. That gave a 16 s gas time and spray predictions at the edge of the posterior
- the probit likelihood of all 77 trials

It is sampled by adaptive random-walk Metropolis:
- four chains of 60,000 iterations, with the first 20,000 as burn-in
- the Laplace covariance as the first proposal shape, re-estimated from the chain and tuned to about 23% acceptance

The checks are split R-hat (below 1.05 wanted) and the effective sample size. The dashboard's probability, boundary, ignition-temperature and data-support plots and `make_figures.py` all use the same 300 exported draws. The Monte Carlo interval uses the same first 150 draws in the dashboard and figure runner.

**Where the bands come from.**
- **Ignition-temperature panels:** for each draw, $T_P = \mathrm{MHSIT} + \sigma\,\Phi^{-1}(P)$, with ODE3 in its stream form at your air temperature and pressure. The median and the 2.5% and 97.5% points across draws give each band.
- **The rig:** 150 draws × 40 droplets that reached the surface, always including the most ignitable one.

**Logistic regression.** As in `bayes_uncertainty.py`: standardised inputs (pressure, velocity, air temperature, surface temperature), intercept $\sim N(0, 3^2)$, slopes $\sim N(0, 1)$, and a Laplace posterior.

**Data support.** This is the width of ODE3's 95% band on the 50% ignition temperature at your air conditions. If it is wider than at 95% of the trials' conditions, the point is flagged as sparse.

**What the bands leave out.** They are parameter uncertainty only. $\sigma$ already covers the trial-to-trial scatter, and the droplet flight model is not part of the fit.

## The screening comparison

This follows `mdm3_final_optimisation/evaluate.py`, with ODE3 in place of the coupled ODE:
- Each test date is left out in turn.
- ODE3 and logistic regression (scikit-learn, $C = 1$) are refitted on the other dates.
- The 95%-target cutoff is chosen from inner held-out dates inside the training data only.

The logistic and 200 °C rows reproduce the final-optimisation results exactly.

## Rebuilding the data

From this folder:

```bash
../../venv/bin/python export_dashboard_data.py
```

This takes about 6 minutes on 14 cores. It reads the workbook and refits everything, then writes:
- `js/params.js`: ODE3's JP-8 fit and its constants
- `js/data.js`: the posterior, logistic posterior, Table 9, trials and screening results
- `test/reference_cases.json`: for the parity test

**Choosing the rows.** By default the rows in `UNINFORMATIVE_ROW_IDS` are left out. `--exclude-rows` replaces that list with a comma-separated list of workbook `row_id`s, and `--exclude-rows ""` keeps every row. `--out-dir` writes the three files to another folder, so the dashboard's own data is left alone. `make_figures.py` takes the same rows and that folder:

```bash
../../venv/bin/python export_dashboard_data.py --exclude-rows 1556,1557 --out-dir ../data_outputs/without_tests/dashboard_data
```

```bash
../../venv/bin/python make_figures.py --data-dir ../data_outputs/without_tests/dashboard_data --exclude-rows 1556,1557 --out ../data_outputs/without_tests
```

`make_figures.py` stops if the model implementation, priors, training observations or fitted parameters differ from the export. `params.js`, `data.js`, the saved ODE3 fit and `figure_conditions.json` record the shared model's provenance. The dashboard also rejects mixed parameter and posterior files.

## Report figures

`make_figures.py` writes 27 matplotlib figures for the report to `../data_outputs/`, as 200 dpi PNG files with no text smaller than 18 pt (`FONTSIZE`). They cover:
- the physical model
- the data and the model comparison
- Bayesian uncertainty, including scalar maps
- the Monte Carlo rig, including a single-droplet flow line

How they are made:
- **Charts from ODE3.** These are computed in Python with ODE3 and all 300 posterior draws.
- **The Monte Carlo figures.** These run the page's own engine through Node (`tools/run_rig.js`), so the droplets match the page.

The inputs are the page's defaults, and can be changed with command-line options (`--help`). The inputs and model provenance are saved in `../data_outputs/figure_conditions.json`.

```bash
../../venv/bin/python make_figures.py
```

## Checks

```bash
node test/parity.js
```

This compares the JavaScript ODE3 with the Python ODE3 on drops, sprays and streams at random conditions.

```bash
../../venv/bin/python test/test_bayesian_integration.py
```

This checks the six recommended priors, standalone/export trial selection, saved-fit consistency, stale-export rejection and Python/JavaScript parity for Bayesian probability, boundary, ignition-temperature and support calculations, including the logistic boundary bands.

## Limits

- **Extrapolation in the rig.** ODE3 was fitted to 10 s, 2 ml/s streams. The rig applies it droplet by droplet, and its droplet flight model is not validated. See the rig's README.
- **A skewed posterior.** It has a long, flat direction (smallest Hessian eigenvalue about 0.1), so the bands are wide and skewed.
- **A different physical model.** It is ODE3, not the final-optimisation coupled ODE, so its numbers differ from that dashboard.
- **Table 9.** It is a summary at 120 °F and 14.4 psia, and may share trials with the fit. It is shown only near those conditions.

## Files

| File | Contents |
|---|---|
| `index.html`, `css/styles.css` | The dashboard |
| `js/app.js` | Inputs, sections and wiring |
| `js/charts.js` | Probability, screening, boundaries and ignition-temperature charts |
| `js/bayes.js` | Posterior propagation, logistic bands, data support |
| `js/sim.js` | Monte Carlo flight |
| `js/model.js` | ODE3 port: drop, spray and stream modes, and any parameter set |
| `js/params.js`, `js/data.js` | Generated by `export_dashboard_data.py` |
| `make_figures.py` | Writes the report figures as PNG files to `../data_outputs/` |
| `tools/run_rig.js` | Runs the page's Monte Carlo engine in Node for `make_figures.py`. `"summary_only": true` leaves out the droplets |
| `test/parity.js` | JavaScript against Python ODE3 |
