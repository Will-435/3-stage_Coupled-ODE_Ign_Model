# Dashboard for the JP-4 logistic regression

I have built a javascript dashboard for the model in `../train.py`. The engineer will enter air pressure (kPa absolute), air velocity (m/s), air
temperature (°C) and surface temperature (°C) and gets:

- Chance of ignition at that surface temperature (a point estimate) - *I would like to add an interval at a later stage*
- Surface temperatures at which the chance is 50%, 10%, 1% and 0.1%, read off the fitted curve. The dashboard says if these points are outside our tested range.
- Chart of the chance of ignition vs surface temperature at those conditions. Also we have the curves at Zu's three ref velocities - 0, 0.61 and 2.4 m/s (like in `../plot_results.py`)
- Tested air conditions in two flat views of Zu's 3D plot (`../plot_three_variables.py`), coloured by the predicted chance at the chosen surface temperature, with the operating point marked
- The leave-one-series-out calibration and the Brier score of each held-out test series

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
