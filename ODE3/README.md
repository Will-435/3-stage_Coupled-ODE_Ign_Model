# ODE3: drop, vapour film, gas heating and induction clock

The model in `mdFiles/HotSurfaceIgnitionModel.md` (Sections 3 and 4), coded in `ode3_model.py`.

## Stages

| Stage | Equation | When |
|---|---|---|
| 0. Flight | $dT_d/dt = k_{ad}(U)(T_a - T_d)$, $T_d(0) = \min(T_f, T_b)$ | Until landing at $t_c$ |
| 1. Drop on the duct | $dT_d/dt = k_d(T_s - T_d) + k_{ad}(U)(T_a - T_d)$ | Until $T_d = T_L$ |
| Gate | Film must form before the fuel leaves: $t_L - t_c < t_{\mathrm{res}}(U)$, with $t_{\mathrm{res}}(U) = t_{\mathrm{res},0}/(1 + a\ln(1 + U/U_{\mathrm{ref}}))$ | – |
| 2. Gas next to the wall | $dT/dt = k_s(T_s - T) + k_g(T_a - T)$, $T = T_L$ at the start | From film formation |
| Clock | $dI/dt = (p/p_0)^{n} e^{-E/RT}/f$, failure if $I \ge 1$ within $t_g = t_{g,0}/(1 + b\ln(1 + U/U_{\mathrm{ref}}))$ (default), or $L_g/\sqrt{U^2 + u_0^2}$ with `t_g_form = "hypot"` | During stage 2 |
| Spray | Droplets evaporate in $t_{\mathrm{evap}}$ (d²-law), clock runs from $t_{\mathrm{evap}}$ to $t_g$ | Replaces stages 0–1 |

The output is MHSIT = max(film threshold, chemistry threshold), with $P(\mathrm{fire}) = \Phi((T_s - \mathrm{MHSIT})/\sigma)$.

**Rate constants:**
- $k_d = 3h_d/(2\rho_l c_l D_d)$
- $k_{ad} = 3h_{ad}/(\rho_l c_l D_d)$, with $h_{ad}$ from Ranz–Marshall
- $k_s$ and $k_g$ are fitted. They have no velocity dependence.

## Fitted and fixed

- **Fitted** (maximum a posteriori on fire/no-fire, ODE2's priors on $k_s$ and $k_g$): $k_s$, $k_g$, $t_{g,0}$, $b$, $\sigma$. With `t_g_form = "hypot"`: $k_s$, $k_g$, $u_0$, $\sigma$ (prior on $u_0$ too).
- **Default since 26 Nov: the log1p gas time.** It was the one change in the parameter study that improved held-out accuracy (0.217 → 0.185). The old hypot form is kept as an option and is what the study scripts use for their base fits.
- **Scenario values** (`DEFAULT_SCENARIO`): stream, fuel at 20 °C, no flight, $T_L = T_b$, 3 mm drop, $h_d = 440$ W m⁻² K⁻¹, $t_{\mathrm{res},0} = 10$ s with $a = 0$, $L_g = 22.5$ in. Each can be overridden, including `k_d`, `k_ad_multiplier`, `t_res0_s`, `t_res_log_coef`, `gas_path_m`, `duct_diameter_m` and `diameter_exponent`.
- **Naming:** $t_{\mathrm{res}}(U)$ is the fuel's time on the duct (called $t_{\mathrm{drop}}$ before 25 Nov). ODE2's old $t_{\mathrm{res}}$ is the gas time $t_g$ here.
- **Parameter study:** `parameter_study.py` tunes these one at a time and all together. Results are in `PARAMETER_STUDY.md`.

## Run

From this folder, with the project venv:

```bash
../venv/bin/python test_ode3.py
```

```bash
../venv/bin/python ode3_model.py
```

The first runs 17 checks, including an exact reduction to ODE2 with the hypot gas time, the gas starting at $T_a$ and no velocity in $k_g$. The second fits JP-4 stream location 5 with each test series held out in turn, and writes `fit_results/ode3_fit_jp4.json`. It takes about 1 minute.

## Results, JP-4 stream, location 5 (25 Nov 2026)

**Why the Brier score.** We use it because we wanted to compare against the naive model, the fixed 200 °C screening rule. So penalising a model that is too safe (false alarms) matters as much as making sure it is safe (no missed fires). The Brier score penalises both. Missed fires at the 5% threshold are reported alongside as the safety check.

| Model | Held-out Brier |
|---|---|
| Logistic regression, four inputs | **0.145** |
| **ODE3** (default, log1p gas time) | **0.185**, 0 of 27 fires missed at 5% |
| Logistic, surface temperature only | 0.194 |
| ODE2 | 0.203 |
| ODE3 with the hypot gas time (`t_g_form = "hypot"`, 25 Nov default) | 0.217 |
| Constant fire rate | 0.231 |
| Fixed 200 °C rule (naive model: flags every trial, misses no fire) | 0.654 |

**Parameter study (25–26 Nov), `PARAMETER_STUDY.md`. Open checks: `SCRUTINY_CHECKLIST.md`.** Tuning $L_g$, $t_{\mathrm{res}}(U)$, $k_d$, $k_{ad}$, the drop diameter or the duct diameter term does not improve held-out accuracy on these streams. The film gate never binds for a 10 s injection, and the duct term is absorbed by $k_g$ on one geometry. The one change that helps is Eloise's log1p form for the gas time, $t_g = t_{g,0}/(1 + b\ln(1 + U/U_{\mathrm{ref}}))$ with $t_{g,0} = 0.85$ s and $b = 0.19$, and it carries over to JP-8.

- **Fitted values (default, 26 Nov):** $k_s = 3.72$ 1/s, $k_g = 0.436$ 1/s, $t_{g,0} = 0.847$ s, $b = 0.188$, $\sigma = 26.5$ K. Nothing on a bound.
- **Table 9:** RMSE 17.8 °C, worst at 0 m/s (638 °C against 677 °C).
- **Held-out Brier by series:** S088 0.153, S110 0.127, S118 0.308, S120 0.116, S138 0.113, S156 0.226.
- **Hypot form (25 Nov default):** $k_s = 23.3$ 1/s, $k_g = 3.84$ 1/s, $u_0 = 2.0$ m/s (on its cap, as for ODE2), $\sigma = 24.6$ K. Table 9 within 18 °C (RMSE 11.1 °C). Held-out by series: S088 0.119, S110 0.115, S118 0.503, S120 0.107, S138 0.333, S156 0.226.
- **Why the hypot form was slightly behind ODE2.** On streams the drop stage is inactive (the film threshold is about 130 °C against a chemistry threshold of about 660 °C), and starting the gas at $T_L$ moves MHSIT by under 1 K. So the only real change from ODE2 is removing velocity from the gas cooling term. The Strasser smooth-cylinder data favour that (Section 6.3), but the cluttered location-5 data preferred a velocity exponent of 0.33.

## Using it from other code

These keep ODE2's signatures and return keys. With the default log1p form, `params` has `t_g0` and `b_g` and `u0` is `None`. `residence_time(v, params)` then returns the log1p $t_g$ (its length argument is not used). `gas_time(v, params, scenario)` covers both forms:
- `kinetics`, `threshold`, `probability`, `residence_time`, `load_or_fit`, `fit_and_validate`
- `params` also carries ODE2's names as aliases (`k1`, `k2_ref`, `m_velocity = 0`)

Each also accepts an optional `scenario` dict: `mode` ("stream", "drop" or "spray"), `fuel_temperature_C`, `flight_time_s`, `film_onset_C`, `drop_diameter_m`, `duct_diameter_m` and the others in `DEFAULT_SCENARIO`.

`stages(...)` returns every intermediate quantity, such as `time_to_film`, `t_res`, `gate_open`, `t_g`, `T_film` and `T_chem`.
