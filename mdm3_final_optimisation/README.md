# Hot surface ignition: JP-8 dashboard and screening comparison

This folder compares the fixed 200°C project baseline, a coupled ODE and logistic regression for the JP-8 stream at location 5. It includes the dashboard, fitted model, trial extract, validation script and report figure.

## Run the dashboard

Use Python 3.10 or newer. Open a terminal in this folder and run:

```sh
python -m pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:8000. The dashboard uses the saved model and does not retrain on launch. To use a different port, run `python server.py --port 8001`. Do not open the HTML file directly; it calls the local Python API.

## Read the boundary plot

The 200°C vertical line is the project's representation of the historic fixed screening rule, as described by the team. The initiation slides confirm the use of a constant threshold but do not specify its numeric value. Crossing this line flags a condition for screening; it does not imply a 100% probability of ignition.

The green line connects seven Table 9 MHSIT points by linear interpolation in air velocity (AFWAL-TR-88-2101, printed p. 75, PDF p. 89). It is shown for the nominal conditions of 120°F air and 14.4 psia, with the same stream and location; the API allows for display rounding. The line stops at the measured speeds and may share its source with the individual trials. The ODE I = 1 boundary and the two P = 50% contours are labelled separately. The probability contours describe fitted models and do not establish safety limits.

## Reproduce the results

```sh
python -m pip install -r requirements-training.txt
python evaluate.py
python plot_results.py
python test_dashboard.py
```

Each outer fold holds out one test date. The model is refit to the other dates; the cutoff is set using only inner held-out scores from those other dates. The 90%, 95% and 100% values are recall targets used to select those cutoffs, not probability cutoffs or achieved test recall. The dashboard does not use them for live classification.

| Screening policy | Fires detected (of 32) | Fires missed | False flags (of 57) |
| --- | ---: | ---: | ---: |
| Fixed 200°C | 32 | 0 | 57 |
| ODE, 50% probability cutoff | 11 | 21 | 11 |
| Logistic, 50% probability cutoff | 14 | 18 | 6 |
| ODE, 95% inner recall target | 30 | 2 | 48 |
| Logistic, 95% inner recall target | 29 | 3 | 42 |

Both models reduced false flags at the 95% training target but neither reached 95% recall on the held-out dates. These data support a comparison of trade-offs for this test setup. Neither model has been validated as a replacement screening rule.

- `server.py`, `engine.py`, `static/`: dashboard and local API.
- `data/trials.csv`, `data/jp8_table9_stream.csv`, `data/model.json`: Appendix A trial extract, Table 9 reference and fitted parameters. The legacy split column in the Table 9 file is not used here.
- `data/screening_metrics.csv`, `data/fold_cutoffs.csv`, `data/nested_predictions.csv`: overall and per-date results, cutoff selection and trial predictions.
- `static/final_comparison.png`: report figure.
- `equations.md`, `MODEL_BACKGROUND.md`: model definitions and previous calibration details. Capabilities and screening results for this version are described in this README.
