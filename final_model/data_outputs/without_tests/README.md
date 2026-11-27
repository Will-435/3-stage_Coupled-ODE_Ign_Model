# Data outputs without the listed tests

**Now the default.** Since 27 Nov the main fit and figures (`../`) leave these rows out as well, so this folder matches them. It is kept for its comparison with all 89 trials.

These are the same 27 report figures as `../`, refitted and redrawn with 15 workbook rows left out. The inputs are the same: JP-8 at 1.22 m/s, 48.9 °C air, 99.3 kPa, fuel at 20 °C, surface at 650 °C, and 2,000 droplets with seed 1.

## Rows left out

The `row_id`s are 1556, 1557, 1558, 1560, 1561, 1562, 1586, 1587, 1588, 1617, 1618, 1619, 1785, 1786 and 1787.

| Rows | What they are | In the model's data before? |
|---|---|---|
| 1556–1558, 1560–1562, 1586–1588 | Ventilation-air-pressure tests, 25 Apr 1988, all no fire | Yes |
| 1617–1619 | Regular trials, 26 Apr 1988, about 3.4 m/s, all no fire | Yes |
| 1785–1787 | Baffle tests, 28 Apr 1988 | No: baffle tests were already excluded |

That leaves 77 trials (32 fires, 45 non-fires) instead of 89. The ventilation-air-pressure tests 1559, 1584 and 1585 are not on the list, so they stay in.

The removal has two side effects:
- The 25 and 26 April test dates now hold only fires.
- No non-fires are left above 2.5 m/s.

## Headline numbers

| | All 89 trials (`../`) | Without the listed rows |
|---|---|---|
| ODE3 held-out Brier | 0.208 | 0.236 |
| Logistic held-out Brier | 0.204 | 0.230 |
| Fire rate of the training dates (baseline) | 0.232 | 0.246 |
| Fixed 200 °C screen | 0.640 | 0.584 |
| ODE3 at 50%: fires caught, missed, false flags | 17, 15, 6 | 24, 8, 21 |
| ODE3 scatter $\sigma$ | 65.8 K | 49.3 K |
| ODE3 $t_{g,0}$ | 1.62 s | 1.43 s |
| Rig leak-event probability at 650 °C | 51.5% (95% credible 31 to 84%) | 71.6% (43 to 96%) |
| MCMC worst R-hat | 1.045 | 1.011 |

The Brier scores are not directly comparable across the two columns, because the trials and the fire rate differ (36% against 42%). Compare each model with its own column's baseline instead.

## How these were made

From `../../integrated-dashboard`:

```bash
../../venv/bin/python export_dashboard_data.py --exclude-rows 1556,1557,1558,1560,1561,1562,1586,1587,1588,1617,1618,1619,1785,1786,1787 --out-dir ../data_outputs/without_tests/dashboard_data
```

```bash
../../venv/bin/python make_figures.py --data-dir ../data_outputs/without_tests/dashboard_data --exclude-rows 1556,1557,1558,1560,1561,1562,1586,1587,1588,1617,1618,1619,1785,1786,1787 --out ../data_outputs/without_tests
```

`dashboard_data/` holds this run's fitted parameters (`params.js`), posterior, screening results and trials (`data.js`), and the parity cases. The dashboard itself still uses all 89 trials. `figure_conditions.json` records the inputs, the rows left out and the headline numbers.
