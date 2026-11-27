# ODE3: drop, vapour film, gas heating and induction clock

The model in `mdFiles/HotSurfaceIgnitionModel.md` (Sections 3 and 4), coded in `ode3_model.py`.

## Stages

| Stage | Equation | When |
|---|---|---|
| 0. Flight | $dT_d/dt = k_{ad}(U)(T_a - T_d)$, $T_d(0) = \min(T_f, T_b)$ | Until landing at $t_c$ |
| 1. Drop on the duct | $dT_d/dt = k_d(T_s - T_d) + k_{ad}(U)(T_a - T_d)$ | Until $T_d = T_L$ |
| Gate | Film must form before the fuel leaves: $t_L - t_c < t_{\mathrm{res}}(U)$, with $t_{\mathrm{res}}(U) = t_{\mathrm{res},0}/(1 + a\ln(1 + U/U_{\mathrm{ref}}))$ | – |
| 2. Gas next to the wall | $dT/dt = k_s(T_s - T) + k_g(T_L - T) + k_a(T_a - T)$, $T = T_L$ at the start: the surface heats the gas, the droplet (at $T_L$) and the ventilation air cool it | From film formation |
| Clock | $dI/dt = (p/p_0)^{n} e^{-E/RT}/f$, failure if $I \ge 1$ within $t_g = t_{g,0}/(1 + b\ln(1 + U/U_{\mathrm{ref}}))$ (default), or $L_g/\sqrt{U^2 + u_0^2}$ with `t_g_form = "hypot"` | During stage 2 |
| Spray | Droplets evaporate in $t_{\mathrm{evap}}$ (d²-law), clock runs from $t_{\mathrm{evap}}$ to $t_g$. No liquid is left, so only the air cools the gas: $dT/dt = k_s(T_s - T) + k_a(T_a - T)$ | Replaces stages 0–1 |

The output is MHSIT = max(film threshold, chemistry threshold), with $P(\mathrm{fire}) = \Phi((T_s - \mathrm{MHSIT})/\sigma)$.

**Rate constants:**
- $k_d = 3h_d/(2\rho_l c_l D_d)$
- $k_{ad} = 3h_{ad}/(\rho_l c_l D_d)$, with $h_{ad}$ from Ranz–Marshall
- $k_s$, $k_g$ and $k_a$ are fitted. They have no velocity dependence.

## Fitted and fixed

- **Fitted** (maximum a posteriori on fire/no-fire, ODE2's priors on $k_s$ and $k_g$, the same prior on $k_a$, and $\ln t_{g,0} \sim N(\ln 1\ \mathrm{s}, 1^2)$): $k_s$, $k_g$, $k_a$, $t_{g,0}$, $b$, $\sigma$. With `gas_cooling = "air"`: the old air-only gas stage $dT/dt = k_s(T_s - T) + k_g(T_a - T)$ and no $k_a$. With `t_g_form = "hypot"` (air-only cooling): $k_s$, $k_g$, $u_0$, $\sigma$ (prior on $u_0$ too).
- **Default since 27 Nov: droplet-and-air gas cooling.** The droplet alone loses all dependence on air temperature (JP-8 held-out Brier 0.212 → 0.226). The droplet can't carry the air effect either, because a 3 mm droplet takes about 5 s to change temperature against about 2 s of gas time. Adding the air term keeps the air effect. Details are in Section 4.4 of the model document.
- **Default since 26 Nov: the log1p gas time.** It was the one change in the parameter study that improved held-out accuracy (0.217 → 0.185). The old hypot form is kept as an option and is what the study scripts use for their base fits.
- **Scenario values** (`DEFAULT_SCENARIO`): stream, fuel at 20 °C, no flight, $T_L = T_b$, 3 mm drop, $h_d = 440$ W m⁻² K⁻¹, $t_{\mathrm{res},0} = 10$ s with $a = 0$, $L_g = 22.5$ in. Each can be overridden, including `k_d`, `k_ad_multiplier`, `t_res0_s`, `t_res_log_coef`, `gas_path_m`, `duct_diameter_m` and `diameter_exponent`.
- **Naming:** $t_{\mathrm{res}}(U)$ is the fuel's time on the duct (called $t_{\mathrm{drop}}$ before 25 Nov). ODE2's old $t_{\mathrm{res}}$ is the gas time $t_g$ here.
- **Parameter study:** `parameter_study.py` tunes these one at a time and all together. Results are in `PARAMETER_STUDY.md`.

## Run

From this folder, with the project venv:

```bash
../../venv/bin/python test_ode3.py
```

```bash
../../venv/bin/python ode3_model.py
```

The first runs 24 checks. They include an exact reduction to ODE2 with the hypot gas time, the gas starting at $T_a$ and no velocity in $k_g$. They also include the three-term gas stage against a numerical solution, its two limits (air only and droplet only), and the $t_{g,0}$ prior. The second prints the saved fitted weights. `--fit-jp4` instead fits JP-4 stream location 5 with each test series held out in turn, in about 2 minutes, and saves nothing.

## Fitted weights

`fit_results/ode3_fit_jp8.json` is the one saved fit. It holds:
- ODE3 fitted to JP-8 streams at location 5 from the Appendix A workbook: 77 trials, with the 15 uninformative test rows left out
- the parameters
- the data they came from
- the held-out Brier scores by test date
- the posterior 95% ranges and MCMC checks
- the Table 9 comparison

`../integrated-dashboard/export_dashboard_data.py` writes it each time it refits, so it always matches the dashboard. To use the weights:

```python
import ode3_model as ode3
params, kin, record = ode3.load_saved_fit()
mhsit_K = ode3.threshold(T_a_K, U_m_s, p_kPa, params, kin)
```

| Parameter | Value |
|---|---|
| $k_s$ (surface heats the gas) | 4.79 1/s |
| $k_g$ (droplet cools the gas) | 0.287 1/s |
| $k_a$ (air cools the gas) | 1.07 1/s |
| $t_{g,0}$ (gas time in still air) | 1.43 s |
| $b$ (speed coefficient of the gas time) | 0.228 |
| $\sigma$ (trial-to-trial scatter) | 49.3 K |

## Results, JP-4 stream, location 5 (25 Nov 2026)

**Why the Brier score.** We use it because we wanted to compare against the naive model, the fixed 200 °C screening rule. So penalising a model that is too safe (false alarms) matters as much as making sure it is safe (no missed fires). The Brier score penalises both. Missed fires at the 5% threshold are reported alongside as the safety check.

| Model | Held-out Brier |
|---|---|
| Logistic regression, four inputs | **0.145** |
| **ODE3** (default, droplet-and-air gas cooling with the $t_{g,0}$ prior, 27 Nov) | **0.173**, 0 of 27 fires missed at 5% |
| ODE3, droplet-and-air gas cooling without the $t_{g,0}$ prior | 0.176 |
| ODE3 with air-only gas cooling (`gas_cooling = "air"`, 26 Nov default) | 0.185, 0 of 27 fires missed at 5% |
| Logistic, surface temperature only | 0.194 |
| ODE2 | 0.203 |
| ODE3 with the hypot gas time (`t_g_form = "hypot"`, 25 Nov default) | 0.217 |
| Constant fire rate | 0.231 |
| Fixed 200 °C rule (naive model: flags every trial, misses no fire) | 0.654 |

**Parameter study (25–26 Nov), `PARAMETER_STUDY.md`. Open checks: `SCRUTINY_CHECKLIST.md`.** The study used the air-only gas cooling. Its scripts pin `gas_cooling = "air"`, so they reproduce their results. Tuning $L_g$, $t_{\mathrm{res}}(U)$, $k_d$, $k_{ad}$, the drop diameter or the duct diameter term does not improve held-out accuracy on these streams. The film gate never binds for a 10 s injection, and the duct term is absorbed by $k_g$ on one geometry. The one change that helps is Eloise's log1p form for the gas time, $t_g = t_{g,0}/(1 + b\ln(1 + U/U_{\mathrm{ref}}))$ with $t_{g,0} = 0.85$ s and $b = 0.19$, and it carries over to JP-8.

- **Fitted values (default, 27 Nov):** $k_s = 4.32$ 1/s, $k_g = 0.417$ 1/s (droplet), $k_a = 0.463$ 1/s (air), $t_{g,0} = 1.06$ s, $b = 0.304$, $\sigma = 26.6$ K. Nothing on a bound.
- **Table 9:** RMSE 17.8 °C, worst at 0 m/s (637 °C against 677 °C).
- **Held-out Brier by series:** S088 0.155, S110 0.126, S118 0.116, S120 0.115, S138 0.113, S156 0.227.
- **JP-8 (dashboard data, 77 trials):** $k_s = 4.79$, $k_g = 0.287$, $k_a = 1.07$ 1/s, $t_{g,0} = 1.43$ s, $b = 0.228$, $\sigma = 49.3$ K. Held-out Brier 0.236 by test date (fire-rate baseline 0.246, logistic 0.230). The fit uses 77 trials, with 15 uninformative test rows left out on 27 Nov (see the dashboard README). On all 89 trials it gave $\sigma = 65.8$ K and held-out 0.208 (baseline 0.232).
- **The $t_{g,0}$ prior.** $\ln t_{g,0} \sim N(\ln 1\ \mathrm{s}, 1^2)$, so 0.14 to 7 s is plausible. Without it, the stream data can't tell a cool gas held for a long time from a hot gas held briefly. On JP-8 the fit then ran to the 30 s bound, giving a 16 s gas time at 1.22 m/s and a spray MHSIT of 544 °C in the rig. With the prior, JP-8 loses 0.3 in log-likelihood, the stream MHSIT is unchanged (659 °C), and the held-out Brier improves from 0.216 to 0.208. A looser prior (width 2) gives $t_{g,0} = 2.7$ s and held-out 0.210, so the result doesn't depend on the exact width.
- **Air-only form (26 Nov default):** $k_s = 3.72$ 1/s, $k_g = 0.436$ 1/s, $t_{g,0} = 0.847$ s, $b = 0.188$, $\sigma = 26.5$ K. Held-out by series: S088 0.153, S110 0.127, S118 0.308, S120 0.116, S138 0.113, S156 0.226.
- **Hypot form (25 Nov default):** $k_s = 23.3$ 1/s, $k_g = 3.84$ 1/s, $u_0 = 2.0$ m/s (on its cap, as for ODE2), $\sigma = 24.6$ K. Table 9 within 18 °C (RMSE 11.1 °C). Held-out by series: S088 0.119, S110 0.115, S118 0.503, S120 0.107, S138 0.333, S156 0.226.
- **Why the hypot form was slightly behind ODE2.** On streams the drop stage is inactive (the film threshold is about 130 °C against a chemistry threshold of about 660 °C), and starting the gas at $T_L$ moves MHSIT by under 1 K. So the only real change from ODE2 is removing velocity from the gas cooling term. The Strasser smooth-cylinder data favour that (Section 6.3), but the cluttered location-5 data preferred a velocity exponent of 0.33.

## Using it from other code

These keep ODE2's signatures and return keys. With the default log1p form, `params` has `t_g0` and `b_g` and `u0` is `None`. `residence_time(v, params)` then returns the log1p $t_g$ (its length argument is not used). `gas_time(v, params, scenario)` covers both forms:
- `kinetics`, `threshold`, `probability`, `residence_time`, `load_or_fit`, `fit_and_validate`
- `params` also carries ODE2's names as aliases (`k1`, `k2_ref`, `m_velocity = 0`)

Each also accepts an optional `scenario` dict: `mode` ("stream", "drop" or "spray"), `fuel_temperature_C`, `flight_time_s`, `film_onset_C`, `drop_diameter_m`, `duct_diameter_m` and the others in `DEFAULT_SCENARIO`.

`stages(...)` returns every intermediate quantity, such as `time_to_film`, `t_res`, `gate_open`, `t_g`, `T_film` and `T_chem`.
