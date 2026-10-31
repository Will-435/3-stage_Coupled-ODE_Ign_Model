# Dashboard for the JP-4 logistic regression

A web page for the model in `../train.py`. The engineer enters air pressure (kPa absolute), air velocity (m/s), air
temperature (°C) and surface temperature (°C) and gets:

- the chance of ignition at that surface temperature (a point estimate; the model gives no interval)
- the surface temperatures at which the chance is 50%, 10%, 1% and 0.1%, read off the fitted curve, marked when
  they fall outside the tested surface temperatures
- a chart of the chance of ignition against surface temperature at those conditions, with the curves at Zu's three
  reference velocities (0, 0.61 and 2.4 m/s, as in `../plot_results.py`)
- the tested air conditions in two flat views of Zu's 3D plot (`../plot_three_variables.py`), coloured by the predicted
  chance at the chosen surface temperature, with the operating point marked
- the leave-one-series-out calibration and the Brier score of each held-out test series

As in `../predict.py`, a prediction is withheld when any input is outside the range seen in training. The model only
covers JP-4 stream leaks at location 5 on the high-realism rig.

The page (`index.html`, `style.css`, `app.js`) does no maths. The back end (`server.py`) fits the model in memory
with `train.py`'s own functions and `selected_trials.csv`, so it needs no `model.joblib`.

## Run it

From this folder, with the packages in `../requirements.txt` installed:

```bash
python server.py
```

Then open http://localhost:8766. Use `--port` to change the port.

## API

- `GET /api/meta`: default inputs (the README example), tested ranges, fitted coefficients, validation scores, the
  tested trials, the calibration bins and the per-series scores.
- `POST /api/predict` with JSON `{pressure_kPa, velocity_ms, air_temp_C, surface_temp_C}`. It returns `withheld` and
  `reasons`, or `probability`, `thresholds` (q, temperature_C, within_tested_surface), `curve`, `reference_curves` and
  `trial_probabilities`.
