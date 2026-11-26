# Hot-surface ignition dashboard

One dashboard that brings together:
- **The Monte Carlo leak rig** (`../monte-carlo-ignition`): its inputs, its physical model (ODE3) and its outputs.
- **Bayesian uncertainty for the physical model**, using the method of `../mdm3_final_optimisation/bayes_uncertainty.py`, applied to ODE3.
- **The final-optimisation comparison charts**: boundaries, screening and ignition probability, now with ODE3 as the physical model.

## Run it

Open `index.html` in a browser: double-click it, or from a terminal run the command below. Everything runs locally, offline.

```bash
open "/Users/williambarry/Bristol/Year 3/Mathematical and Data Modelling/integrated-dashboard/index.html"
```

## What is on the page

1. **Inputs** (left): the rig's test conditions, geometry, leak, droplets and dispersion. They are unchanged from the rig.
2. **Summary tiles.** "Leak event ignites" now carries its 95% credible interval and a data-support flag.
3. **Rig outputs**: flow lines, droplet sizes by outcome and the outcomes table. These are unchanged.
4. **Bayesian uncertainty in the physical model.** A short plain-English explanation and the key numbers:
   - the rig's leak-event probability
   - the expected number of igniting droplets
   - the 50% ignition temperature for a trial at your conditions
   - data support
   - sampler checks
5. **Comparison with the final-optimisation models**, the three charts from that dashboard:
   - **Where are the boundaries?** The 50% boundaries against air speed: ODE3 and logistic regression, each with a 95% credible band, plus Table 9 (at its nominal conditions), the fixed 200 °C screen and your conditions. A grey region marks air speeds above the fastest trial.
   - **What does screening miss or flag?** Missed fires and false flags on held-out trials for five policies: the 200 °C screen, ODE3 and logistic regression at a 50% cutoff, and both at the 95% recall target.
   - **Ignition probability.** Probability against surface temperature at your air conditions: ODE3 and logistic regression, each with a 95% credible band. Trials within 0.35 m/s of your air speed are shown along the top (fires) and bottom (non-fires).

No other charts were added.

## The Bayesian model

**ODE3 (the physical model).** It has five parameters: $\log k_s$, $\log k_g$, $\log t_{g,0}$, $\log\sigma$ and $b$. The posterior combines:
- ODE3's priors: $\log k_s, \log k_g \sim N(0, 3^2)$, with the rest flat inside ODE3's bounds
- the probit likelihood of every fire/no-fire trial

It is sampled with adaptive random-walk Metropolis:
- four chains, started around the fitted peak and spread by the Laplace Gaussian
- the Laplace (Hessian) covariance as the first proposal shape
- during burn-in, the proposal re-estimated from the chain and its size tuned towards 23% acceptance

This is `bayes_uncertainty.py`'s method. The checks shown on the page are split R-hat (below 1.05 wanted) and the effective sample size (ESS). 300 thinned draws go to the browser.

**Propagation.** Each draw is pushed through the same ODE3 port the rig uses (`js/model.js`), and the 2.5%, 50% and 97.5% points give the band.
- **For the rig:** 150 draws × 40 droplets that reached the surface, always including the most ignitable one.
- **For the charts:** ODE3 in its stream form, exactly as fitted to the trials.

**Logistic regression.** As in `bayes_uncertainty.py`: standardised inputs (pressure, velocity, air temperature, surface temperature), intercept $\sim N(0, 3^2)$, slopes $\sim N(0, 1)$, and a Laplace posterior. Its band is exact for the log-odds.

**Data support.** This is the width of ODE3's 95% credible band on the 50% ignition temperature at your air conditions. If it is wider than at 95% of the trials' conditions, the point is flagged as sparse. The 3-variables dashboard used the spread of the log-odds instead. That mostly reflects how far the surface temperature is from the threshold, so it can call a point supported even well beyond the tested air speeds.

**What the bands leave out.** They are parameter uncertainty only. $\sigma$ already covers the trial-to-trial scatter. The droplet flight model is not part of the fit, so its uncertainty is not in the bands.

## The screening comparison

This follows `../mdm3_final_optimisation/evaluate.py`, with ODE3 in place of the coupled ODE:
- Each test group (JP-4: test series, JP-8: test dates) is left out in turn.
- ODE3 and logistic regression (scikit-learn, $C = 1$) are refitted on the rest.
- The 95%-target cutoff is chosen from inner held-out groups inside the training data only.

For JP-8 the logistic rows reproduce the final-optimisation results exactly. At the 95% target it detects 29 of 32 fires with 42 false flags. At the 50% cutoff it detects 14, misses 18 and gives 6 false flags.

## Rebuilding the data

```bash
../venv/bin/python export_dashboard_data.py
```

This refits everything and writes `js/data.js`. It takes about 6 minutes on 14 cores. If ODE3 is refitted, first rerun `export_params.py` (it writes `js/params.js`), then this.

## Checks

```bash
node test/parity.js
```

This compares the JavaScript ODE3 with the Python ODE3 on 68 cases (drops, sprays and streams, both fuels). The worst relative difference is $2 \times 10^{-15}$.

## Limits

- The rig's limits still apply; see `../monte-carlo-ignition/README.md`. ODE3 was fitted to streams, and the rig applies it droplet by droplet.
- The ODE3 posterior is not Gaussian: it has a long, flat direction (the smallest Hessian eigenvalue is about 0.09). Its credible intervals are wide and skewed, and the sampler checks are shown on the page.
- In the comparisons, the physical model is ODE3, not the final-optimisation coupled ODE. Its numbers therefore differ from that dashboard. The logistic regression and the 200 °C screen are the same.
- Table 9 is a summary at 120 °F and 14.4 psia, and may share trials with the fit. It is shown only near those conditions.

## Files

| File | Contents |
|---|---|
| `index.html`, `css/styles.css` | The dashboard |
| `js/app.js` | Inputs, rig outputs, Bayesian card and comparison wiring |
| `js/sim.js` | Monte Carlo flight (from the rig) |
| `js/model.js` | ODE3 port: drop, spray and stream modes, and any parameter set |
| `js/bayes.js` | Posterior propagation, logistic bands, data support |
| `js/charts.js` | The three comparison charts |
| `js/params.js` | ODE3 fits (from `export_params.py`) |
| `js/data.js` | Posterior draws, logistic posterior, Table 9, trials, screening results (from `export_dashboard_data.py`) |
| `test/parity.js` | JavaScript against Python ODE3 |
