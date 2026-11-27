# Data outputs

These are report figures for the JP-8 hot-surface ignition model, as 300 dpi PNG files. They are written by `../integrated-dashboard/make_figures.py` at the dashboard's default inputs:
- JP-8 at 1.22 m/s, 48.9 °C air, 99.3 kPa, fuel at 20 °C, surface at 650 °C
- Monte Carlo: 2,000 droplets, seed 1

The colours are red, green and blue throughout. The trio passes a colour-blind check, and every series also has its own line style or marker.

The same marks are used in every figure:
- trials that ignited: red triangles
- trials that did not ignite: open circles
- ODE3: blue
- logistic regression: green
- the fixed 200 °C screen: dotted black

## The physical model (ODE3)

| File | What it shows |
|---|---|
| `01_ode3_gas_heating.png` | The gas temperature next to the wall against time, for four surface temperatures. The surface heats the gas, and the droplet and the air cool it. The gas starts at the boiling point and leaves the hot zone at $t_g$ |
| `02_ode3_ignition_clock.png` | The ignition integral $I(t)$ for the same surfaces. A fire is predicted when $I$ reaches 1 before $t_g$ |
| `03_ode3_ignition_delay.png` | The ignition delay $\tau$ against gas temperature, with $t_g$ at three air speeds |
| `04_ode3_gas_time.png` | $t_g$ against air speed: the fit, the posterior median and the 95% band, with the trial speeds marked |
| `05_ode3_limiting_stage.png` | The film limit and the chemistry limit against air speed, with Table 9. For a stream, chemistry sets the MHSIT |

## The data and the model comparison

| File | What it shows |
|---|---|
| `06_trials.png` | (a) The 77 trials by air speed and surface temperature. (b) Fires and non-fires on each test date |
| `07_ignition_probability.png` | Ignition probability against surface temperature for both models, with 95% bands and the nearby trials |
| `08_screening_miss_or_flag.png` | Missed fires and false flags on held-out test dates for five screening policies |
| `09_held_out_brier.png` | The held-out Brier score of ODE3, logistic regression, the training fire rate and the 200 °C screen |
| `10_ignition_boundaries.png` | The 50% boundary against air speed for both models, with Table 9 and the 200 °C screen |
| `11_calibration.png` | Predicted probability against the observed fire fraction, in five bins of equal size |

## Bayesian uncertainty

| File | What it shows |
|---|---|
| `12_posterior_marginals.png` | Histograms of the six ODE3 parameters from the MCMC draws, with the fit and the median |
| `13_posterior_correlation.png` | Surface heating $k_s$ against air cooling $k_a$ for each draw, coloured by $t_{g,0}$: the strongest trade-off in the posterior |
| `14_mcmc_diagnostics.png` | Split R-hat and effective sample size for each parameter |
| `15_bayesian_ignition_temperature_by_probability.png` | The surface temperature for P = 50%, 10% and 1% against air speed |
| `16_bayesian_probability_map.png` | Scalar map: the posterior median ignition probability over air speed and surface temperature |
| `17_bayesian_uncertainty_map.png` | Scalar map: the width of the 95% credible band on that probability |
| `18_bayesian_data_support_map.png` | Scalar map: the band width on the 50% temperature over air speed and air temperature. The sparse region is hatched |
| `19_model_difference_map.png` | Scalar map: ODE3's probability minus logistic regression's |

## The Monte Carlo leak rig

| File | What it shows |
|---|---|
| `20_monte_carlo_single_droplet.png` | One droplet from the leak to the hot surface (the red rectangle). It is a faded flow line led by the droplet |
| `21_monte_carlo_flow_lines.png` | 400 of the 2,000 flow lines, coloured by outcome |
| `22_monte_carlo_flow_density.png` | Scalar map: the flow-line length of all droplets in each cell |
| `23_monte_carlo_droplet_sizes.png` | Droplet sizes by outcome |
| `24_monte_carlo_outcomes.png` | The share of fuel in each outcome, and the leak-event probability with its 95% interval |
| `25_monte_carlo_droplet_flight.png` | Flight time, and the height reached at the surface plane, against droplet size |
| `26_monte_carlo_event_probability.png` | The leak-event probability against surface temperature at three air speeds, with 95% bands |
| `27_monte_carlo_convergence.png` | Running fractions as droplets are added, and their standard error falling as $1/\sqrt{n}$ |
| `figure_conditions.json` | The inputs, ODE3's fit, the held-out Brier scores and the Monte Carlo headline results |

**`without_tests/`** was the trial run of leaving the 15 rows out. Since 27 Nov the main figures here leave them out too, so the two sets are the same. Its README compares the numbers with all 89 trials.

## Where the numbers come from

- **Data.** The Appendix A workbook, using JP-8 streams at location 5 with the baffle tests excluded and 15 uninformative test rows left out (77 trials, see `../integrated-dashboard/README.md`). The fits, posterior and screening results come from `../integrated-dashboard/js/data.js` and `js/params.js`, which are written by `export_dashboard_data.py`. The test dates and the fire-rate baseline are read from the workbook.
- **Figures 1 to 19.** These are computed in Python with ODE3 (`../ODE3/ode3_model.py`), using all 300 posterior draws. The dashboard uses 120 or 150 draws for some bands, so the band edges can differ from it slightly.
- **Figures 20 to 27.** These run the dashboard's own Monte Carlo engine (`js/sim.js`) through Node (`tools/run_rig.js`). The droplets are therefore the ones the dashboard shows for the same inputs and seed. Figure 26 runs the engine 51 times.

**The gas stage (27 Nov).** The gas next to the wall is heated by the surface and cooled by the droplet and the ventilation air. Sprays have evaporated before the clock starts, so only the air cools them. A prior keeps the still-air gas time $t_{g,0}$ near 1 s (0.14 to 7 s plausible). On JP-8 the fit gives $t_{g,0} = 1.62$ s, a gas time of 1.04 s at 1.22 m/s.

**Droplet size and MHSIT.** At the default conditions, every droplet that lands takes the spray route, and its MHSIT is the same to within 0.001 K, whatever its size. This is because the evaporation delay is short against $t_g$, and the part of the clock it removes is still cold. So droplet size matters only through whether and where a droplet lands (figure 25).

## Regenerate

From `../integrated-dashboard`, with the project venv and Node installed (about 30 seconds):

```bash
../../venv/bin/python make_figures.py
```

For other test conditions, for example:

```bash
../../venv/bin/python make_figures.py --U 3.35 --T_s 700
```

The options are:
- `--U` (m/s)
- `--p` (kPa)
- `--T_a` (°C)
- `--T_f` (°C)
- `--T_s` (°C)
- `--n` (droplets)
- `--seed`
- `--out` (folder)
