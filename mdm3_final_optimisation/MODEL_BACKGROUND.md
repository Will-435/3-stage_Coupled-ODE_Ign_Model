# Ignition dashboard

A local dashboard comparing the group's latest coupled ODE model with logistic regression. Both probability models use the same 89 JP-8 stream/location-5 regular high-realism trials (32 fires, eight test dates). This is a new self-contained dashboard, not a patch to an existing interface that was not supplied.

## Start

Python 3.10 or newer is required. Open this folder in VS Code, open its terminal, then run:

```
python -m pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:8000 in Chrome, Edge, Firefox or Safari. Keep the terminal open. Ctrl+C stops the server. If the port is occupied, run `python server.py --port 8001` and open the corresponding address. In VS Code you can also run server.py with the Run Python File button.

Do not open index.html directly: the page needs its local Python API. Once dependencies are installed, the dashboard needs no internet connection. No CDN, external font or remote chart library is used. Dependencies must be installed while online unless already available. The server listens on the local computer only.

## What is included

- server.py: local HTTP server and the two API endpoints.
- engine.py: coupled ODE, residence time, deterministic I=1 threshold, calibrated probability and logistic prediction.
- static/index.html, style.css, app.js: HTML/CSS/JavaScript interface and local SVG charts.
- data/model.json: the complete exported parameters for both fitted models. Includes the logistic scaler, coefficients and intercept as well as ODE coefficients and probability a,b.
- data/trials.csv: the selected 89 trials from the existing Appendix A extraction.
- data/calibration_results.json: imported fit and leave-date-out evaluation results from the latest calibration.
- data/reference_curves.csv: previously generated curves used for regression checks.
- train.py: reproduces the effective ODE calibration and date-held-out comparison, then exports model.json.
- export_model.py: re-exports an existing ODE fit and fits the matched logistic baseline.
- test_dashboard.py: API and numerical consistency checks.

Starting the dashboard loads saved parameters; it does not retrain anything.

## Use

Enter surface temperature, air temperature, air velocity and absolute air pressure. Click Update comparison.

The page shows:

1. Probability from the coupled ODE plus fitted statistical mapping.
2. Probability from logistic regression.
3. The deterministic surface-temperature boundary for reaching I=1 before departure.
4. Both probability curves over a surface-temperature sweep at fixed air conditions.
5. The pre-ignition parcel temperature history and induction progress.
6. Residence time, ignition time if reached, and each model's statistical 50% crossing.
7. The fitted coefficients and held-out Brier scores.

Hover over a chart for numeric values. Download CSV, JSON or the comparison SVG using the buttons. A vertical grey guide shows the selected surface temperature. A dashed guide shows the deterministic boundary if it lies inside the plotted range. The boundary card may show a temperature outside that sweep. The deterministic I=1 boundary is not the probability 50% crossing.

Optional training-outcome points include all training air conditions. They are not repeated trials at the selected operating point. Pale shading marks surface temperatures outside individual observed ranges; ranges do not establish joint support. Current-point range status is also shown. The hard input limits are computation limits, not validated applicability ranges.

## Model

Thermal balance:

dT/dt = k1 (Ts - T) + k2_ref (v/v_ref)^0.5 (Ta - T), T(0)=Ta.

Chemical induction:

dI/dt = 1/tau_chem(T,p), I(0)=0.

tau_chem = tau0 (p/p0)^(-2) exp(Ea/(R T)).

t_res = L_eff / sqrt(v² + u_local²).

The physical trajectory is integrated with scipy.integrate.solve_ivp (Radau), stopping at I=1 or the residence limit. The boundary is a bracketed root of log(I_exit)=0 over 0-1500°C. Failure to find a boundary within that interval is reported, not treated as evidence of safety.

For probability, use the analytic temperature solution and 96-node quadrature over the complete finite residence interval:

P_ODE(Fire) = sigmoid(a + b log(I_exit)).

The induction feature is allowed to exceed one; it is a counterfactual unreacted progress score, not a post-ignition combustion simulation. Otherwise all igniting conditions would be censored to the same I=1. The statistical mapping is not added as a third ODE.

Logistic regression uses standardized absolute pressure, velocity, air temperature and surface temperature. The scaler and all coefficients are exported in model.json. No pickle files are needed to run predictions.

Thermal rates k1=23.1101458869 /s and k2_ref=0.3885290590 /s; local speed floor=0.4720499909 m/s. The probability intercept is -1.9666191631 and positive slope is 0.6646204287. The length remains a legacy 0.5715 m scenario proxy. The delay correlation retains provisional legacy values, not independently verified near-atmospheric JP-8 kinetics. This model omits evaporation, mixture-strength variation and chemical reaction heating feedback.

These are effective data-calibrated parameters, not individually measured h, A, mass or specific heat. The v^0.5 scaling is motivated by a particular flat-plate laminar correlation; geometry and flow-regime applicability are not established. Both probability models are trained on the same outcomes and cannot independently validate each other.

## Evaluation

Whole-date held-out Brier scores imported from the latest comparison (lower is better):

| Model | Score |
|---|---:|
| Coupled ODE + probability | 0.229555 |
| Logistic regression | 0.204500 |
| Training-fold fire-rate baseline | 0.232025 |

The dashboard curves are full-data fits. There are no confidence intervals. No new claim of accuracy is introduced by the interface.

## Refit

Only needed when deliberately updating the selected data or fitting method:

```
python -m pip install -r requirements-training.txt
python train.py
```

train.py performs the previously specified six-start, regularized calibration and eight-date holdout comparison, writes results into data/, then re-exports model.json. Restart the server after exporting. Preserve the current schema and scope of trials.csv; adding other fuels/configurations requires a deliberate new modeling decision. If the training dataset changes, regenerate reference_curves.csv for the test comparison, rather than expecting the original curve regression test to match.

## API for another dashboard

GET /api/meta returns scope, coefficients, observed individual ranges, evaluation and provenance.

POST /api/predict accepts:

```json
{
  "surface_C": 650,
  "air_C": 48.888889,
  "velocity_m_s": 0.6096,
  "pressure_kPa_abs": 99.284505,
  "curve_min_C": 550,
  "curve_max_C": 800
}
```

The response includes ode_probability, logistic_probability, boundary, ode_p50, logistic_p50, trajectory, curves and support. All API temperature inputs/outputs are Celsius unless named otherwise; pressure is absolute kPa, velocity m/s and time seconds. engine.py converts to SI internally.

To call without HTTP:

```python
from engine import predict
result = predict({"surface_C": 650, "velocity_m_s": 0.6096})
print(result["ode_probability"], result["logistic_probability"])
```

No adaptation of the old Semenov scripts is necessary to run this package. They use a different reaction-heating model and are not silently substituted for the current coupled ODE.

## Checks

```
python test_dashboard.py
```

Seven checks cover API responses and validation, static assets, zero imposed velocity, the analytic thermal solution, induction integration, event stopping, boundary consistency and reproduction of the previously saved probability curves. Additional DOM-based JavaScript checks passed for initial charts, input updates at zero speed, reset, the training-point toggle and all three downloads. A full browser visual preview could not be completed in this workspace because the browser could not reach the local server. These check implementation, not physical validity.

## References

- Existing Appendix A extraction of Hot Surface Ignition Tests of Aircraft Fluids (AFWAL-TR-88-2101, 1988).
- Heat-transfer correlation context: https://help.altair.com/flowsim/topics/internal/solver_technical_manual/general_functions_routines/gfr_htc_correlations_internal.htm
- Legacy delay discussion, section 4.1: https://rosap.ntl.bts.gov/view/dot/13265/dot_13265_DS1.pdf
- High-pressure JP-8 delay study and its limited transferability: https://hanson.stanford.edu/publications/shock-tube/jet-fuel-ignition-delay-times-shock-tube-experiments-over-wide-conditions
