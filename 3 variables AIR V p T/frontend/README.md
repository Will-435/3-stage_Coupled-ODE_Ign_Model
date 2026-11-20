# JP-4 ignition dashboard

A javascript dashboard for three models of the same 78 Appendix A injections (`../selected_trials.csv`: JP-4, stream
leak, location 5, high-realism rig). The engineer enters air pressure (kPa absolute), air velocity (m/s), air temperature
(°C) and surface temperature (°C).

## The three engines

**Logistic regression** (Zu's `../train.py`). The chance of ignition given the Appendix A data:

- Chance of ignition at the operating point
- Surface temperatures at which the chance is 50%, 10%, 1% and 0.1%, flagged when outside the tested range
- Chance against surface temperature at your conditions, plus Zu's three reference velocities (0, 0.61 and 2.4 m/s)
- Tested air conditions in two flat views of Zu's 3D plot, coloured by the predicted chance

**ODE2 model** (`../../ODE2/ode2_model.py`). Will's heating ODE combined with Zu's induction ODE. It replaces the old
Semenov model:

    dT/dt = k1 (T_s - T) - k2(v) (T - T_a),      T(0) = T_a
    dI/dt = (p / p0)^n exp(-E / RT) / f,         I(0) = 0
    ignition when I reaches 1 within the residence time t_res = L / sqrt(v^2 + u0^2)
    P(fire) = Phi((T_s - MHSIT) / sigma)

The JP-4 kinetics (E, f, n) are fixed from the report's Table C-1. k1, k2 at 1 m/s, the velocity exponent, u0 and sigma are
fitted to the 78 injections by maximum a posteriori. The page shows the ODE2 chance and MHSIT, its surface temperatures at
each chance, its dashed probability curve, and the threshold line (MHSIT against air velocity, with a 10% to 90% band, the
logistic 50% line, the tested injections, the report's Table 9 MHSITs and your operating point). The fit takes about half
a minute, so `server.py` caches it in `ode2_fit.json` and refits only when `selected_trials.csv` or `ode2_model.py`
changes. `ode_fit.json` is the old Semenov cache and is no longer used.

**Bayesian logistic regression** (`../../ODE/bayesian_logistic.py`, the engine from Sam's `jp8_bayesian_simple.py`).
Two outputs:

- Chance of ignition with a 95% credible interval at the operating point
- A data-support field: the posterior standard deviation of the log-odds over velocity and pressure, and over velocity
  and air temperature, with the other inputs held at your values. Darker means fewer tests nearby. Cells less certain
  than 95% of the tested injections are coloured orange to red.

## Abstention

As in `../predict.py`, nothing is predicted when any input lies outside the range seen in training. The status bar lists
which inputs, and the data-support field is still drawn so you can see why. Inside the ranges, an operating point less
well supported than 95% of the tested injections gets a warning, not a refusal.

## Validation

Every model is refitted with each test series held out in turn. The table shows the held-out Brier score per series for
the logistic regression, surface temperature alone, ODE2, and a constant fire rate (the baseline every model must beat).

## Run it

From this folder, with the packages in `../requirements.txt` installed:

```bash
python server.py
```

Then open http://localhost:8766. Use `--port` to change the port.

## API

- `GET /api/meta`: default inputs, tested ranges, fitted coefficients, validation scores, the tested trials, the
  calibration bins, the per-series scores, the ODE2 parameters and Table 9 check, and the Bayesian support threshold.
- `POST /api/predict` with JSON `{pressure_kPa, velocity_ms, air_temp_C, surface_temp_C}`. Always returns `withheld`,
  `reasons` and `bayes` (support field, sd of log-odds, support label). When not withheld it also returns `probability`,
  `thresholds`, `curve`, `reference_curves`, `trial_probabilities`, `bayes.probability` and `bayes.interval`, and `ode`
  (probability, mhsit_C, residence_s, thresholds, curve_probability, threshold_line).
