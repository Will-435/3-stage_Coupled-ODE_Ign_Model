# JP-8: airflow boundary and induction ablation

Install the dependencies in requirements.txt and run python run_tests.py.
The script writes a boundary plot, a boundary comparison CSV, held-out
predictions, scores by date and configuration, and summary JSON.

## 1. Airflow boundary

INSANEDOC.pdf, printed page 75 (PDF page 89), Table 9:
JP-8 stream, injection and thermocouple location 5, no baffle,
nominal 120 °F air and 14.4 psia. The CSV entries were checked against the
original scan. The deterministic ODE v2 uses the I=1 criterion. Fit at
0, 1, 2, 4 and 6 ft/s, with 8 and 11 ft/s held out. This is a holdout
within one report, not independent external validation. I=1 and reported
MHSIT have different definitions. Error bars show the source's approximate
measurement uncertainty (−75/+25 °F, converted to Celsius differences).

In-fit MAE 4.5 °C; held-out MAE 79.8 °C. Held-out errors: +38.6 °C at
8 ft/s and +120.9 °C at 11 ft/s. The measured boundary falls between
8 and 11 ft/s while the predicted boundary continues to rise.

## 2. Heating-only vs two ODEs

Same cleaned 167-trial data and leave-one-test-date-out split as the
previous JP-8 comparison, fitting stream (89) and spray (78) separately.
Heating-only retains the same temperature and residence-time equations and
thermal penalty, fitting a logistic head to exit temperature and absolute
pressure; it does not integrate chemical induction. Refit within each
training fold. This is a comparison of two complete predictor versions:
the observation layer changes as well as the induction state.

| Brier (lower better) | Logistic | Heating only | Two ODEs |
|---|---:|---:|---:|
| Stream | 0.2045 | 0.2026 | 0.2438 |
| Downstream spray | 0.2770 | 0.2387 | 0.2043 |

Heating-only improved spray Brier relative to logistic but did not match
the two ODEs. The two-ODE spray advantage in the pooled out-of-fold Brier
was driven by two dates; heating-only scored lower on the other four spray
dates. Log loss is also reported and penalises confident misses.

The reference holdout columns are from the previous comparison. The
logistic rerun reproduces the reference to numerical precision. The
two-ODE rerun reproduces spray Brier to three decimals but stream does not
reproduce the archived score (0.244 rather than 0.233); exact repeatability
of the older nonlinear fit is unresolved. Treat its fine-grained stream
ranking as tentative. This is an experimental model comparison; it does
not establish an operating limit.
