# ODE3 parameter study (25–26 Nov 2026)

**Model form.** This study used ODE3's air-only gas stage, $dT/dt = k_s(T_s - T) + k_g(T_a - T)$. Since 27 Nov the default gas stage is heated by the surface and cooled by both the droplet and the air (`README.md`). The study scripts pin `gas_cooling = "air"`, so they still reproduce the results below.

Which of ODE3's fixed constants can the fire/no-fire data tune, what are their best values, and does tuning them improve accuracy on trials the fit has not seen? This covers the heated path length $L_g$, the fuel residence time $t_{\mathrm{res}}(U)$, the drop's wall-heating rate $k_d$, its air-cooling rate $k_{ad}$, the drop diameter $D_d$ and the duct diameter term $(D/D_{\mathrm{ref}})^{-q}$. Each was varied one at a time, in pairs and all together.

Data: JP-4 streams at location 5 (78 trials, 27 fires, six test series), from Johnson, Roth and Moussa (1988). Checks on JP-8 streams at location 5 (89 trials, 32 fires, eight test dates) and on the Strasser et al. (1971) smooth cylinders (52 thresholds, 1 to 4 in).

## 1. Answers first

| Constant | Best value | How well the data pin it down | Does fitting it help held-out accuracy? |
|---|---|---|---|
| Heated path length $L_g$ | In-sample best at 0.05–0.1 m (bottom of the range), against 0.57 m (22.5 in) by default | Poorly. It trades off against $k_s$, $k_g$ and $u_0$ | **No.** Held-out Brier 0.236 when fitted, against 0.217 |
| Gas time $t_g(U)$ in Eloise's log1p form (replaces $L_g$ and $u_0$) | $t_{g,0} = 0.85$ s, $b = 0.19$ | $b$ well (0 is clearly worse). $t_{g,0}$ about 0.5–4 s | **Yes.** 0.185, no missed fires at 5% |
| Fuel residence $t_{\mathrm{res}}(U) = t_{\mathrm{res},0}/(1 + a\ln(1 + U/U_{\mathrm{ref}}))$ | Not identifiable alone. Bounds: $a \lesssim 3$ and $t_{\mathrm{res},0} \gtrsim 1$ s at the default $k_d$ | Only together with $k_d$, as $k_d\,t_{\mathrm{res},0}$ | No (see Section 5) |
| Drop wall-heating rate $k_d$ | Not identifiable alone. Any $k_d \ge 0.021$ 1/s fits equally with the 10 s injection | Only as $k_d\,t_{\mathrm{res},0}$. At the best gate fit $k_d\,t_{\mathrm{res},0} = 0.133$ | No |
| Drop air-cooling rate $k_{ad}$ | Not identifiable. Ranz–Marshall × 0.01 to × 10 fit identically at the default $k_d$ | Upper bound only: about 10–20 × Ranz–Marshall at the default $k_d$ (up to about 50 × when $k_d$ is larger) | No |
| Drop diameter $D_d$ | Not identifiable (0.2–20 mm flat on its own) | None | No |
| Duct diameter term ($D$, $q$) | $q = 2.06$ from Strasser (1.5–3) | **Not at all from location 5**: one duct, so $k_g$ absorbs the factor exactly | No on location 5. **Yes** on Strasser: held-out RMSE 55 → 28 K |

**In short.** Of the constants you asked about, none improves held-out accuracy when fitted. The film gate never binds for the report's 10 s streams, so $k_d$, $k_{ad}$, $t_{\mathrm{res}}$ and $D_d$ do nothing until they make the gate bind, and then the fit usually collapses. $L_g$ just trades off against the gas rates. The one change that clearly helps is putting Eloise's log1p relationship into the **gas** residence time $t_g(U)$ (model D8): held-out Brier 0.217 → 0.185, missed fires 3 → 0. It also transfers to JP-8. A floor on MHSIT at about 650 °C at low air speed fits JP-4 better in-sample (AIC 6.5 lower). But it makes held-out accuracy worse when its level is chosen without the held-out series, and it does not behave like drop physics on JP-8 (Section 5.2).

## 2. The heated path length: why it came from another study

$L_g = 22.5$ in comes from the same report as our data (Johnson et al. 1988, Appendix D, PDF pp. 215–219), but from its **spray** analysis. There it is the projected heated length used to work out how long a spray drop stays in the hot layer. Nobody measured it for streams at location 5. So it was a reasonable starting value, not a measured one. That is why it is now tuned. The result: the data cannot separate $L_g$ from the heating and cooling rates. A shorter path with faster heating fits about as well as a longer one with slower heating, and fitting it makes held-out accuracy worse. In the log1p form (D8) $L_g$ and $u_0$ are replaced by $t_{g,0}$ and $b$, which removes the problem.

## 3. How it was done

- **Fitted every time:** $k_s$, $k_g$, $u_0$ and $\sigma$ (or $k_s$, $k_g$, $\sigma$, $t_{g,0}$, $b$ in the log1p form), by maximum a posteriori with ODE2's weak priors. Tuned constants have flat priors inside wide bounds.
- **Held-out score:** each test series left out in turn, refitted on the rest, and scored on the series left out. Lower Brier is better.
- **Why the Brier score.** We use it because we wanted to compare against the naive model, the fixed 200 °C screening rule. So penalising a model that is too safe (false alarms) matters as much as making sure it is safe (no missed fires). The Brier score penalises both. The 200 °C rule flags every trial, so it never misses a fire but scores **0.654** (all 51 no-fires wrong). Fires missed at the 5% threshold ($P < 0.05$ on a trial that fired) are reported alongside as the safety check.
- **Also reported:** in-sample log-likelihood, AIC and BIC (fewer parameters preferred), and the error against the report's Table 9 summary.
- **Code:** `parameter_study.py` (parts A–G), `parameter_study_refine.py` (H1, H2, H4), `parameter_study_check.py` (H6), `parameter_study_profiles.py`, `parameter_study_jp8.py`, `parameter_study_floor.py` (part I). Figures by `plot_parameter_study.py`. All outputs are in `parameter_study/` (`results.json`, `refine.json`, `check.json`, `profiles_D9.json`, `jp8_transfer.json`, `floor.json`, CSV tables and PNG figures).

Reference scores on the same 78 trials and folds: logistic regression with four inputs 0.145, logistic on surface temperature only 0.194, ODE2 0.203, constant fire rate 0.231, fixed 200 °C rule 0.654.

## 4. One at a time (parts A and B)

Figures: `parameter_study/B_one_at_a_time_held_out.png` (held-out Brier) and `A_B_one_at_a_time_loglik.png` (in-sample fit, with the others frozen or refitted).

| Constant (default) | Range tried | What happens |
|---|---|---|
| $L_g$ (0.57 m) | 0.05–5 m | Held-out 0.192 at 0.05 m and 0.200 at 2.6 m, 0.217 at the default. In-sample gain at most 2.6 log-units, at 0.05 m, with $k_s$ rising to 550 1/s. Weak, two-sided, and it disappears when $L_g$ is fitted inside each fold (0.236) |
| $t_{\mathrm{res},0}$ (10 s) | 0.01–100 s | No change at 1 s and above. Below 0.6 s the fuel leaves before it makes vapour, and the fit collapses (log-likelihood down by up to 230) |
| $a$ in $t_{\mathrm{res}}(U)$ (0) | 0–50 | No change up to 3. At 5: held-out 0.212 but in-sample 13.6 worse. Above 7 the gate binds at high speed and the fit collapses |
| $k_d$ (0.14 1/s) | 0.001–10 1/s | No change at 0.021 and above. A narrow held-out dip at 0.017–0.019 (0.169–0.188) with no in-sample gain, a cross-validation artefact (Section 5). Below 0.015 the fit collapses |
| $k_{ad}$ multiplier (1) | 0.01–1000 | No change up to 10. Above 20 the drop is cooled too much to reach $T_L$ and the fit collapses |
| $D_d$ (3 mm) | 0.2–20 mm | No change at all |
| $q$ at $D = 4$ in (2.1) | −2 to 6 | Flat. $k_g$ absorbs $(D/D_{\mathrm{ref}})^{-q}$ exactly (it runs from 1.1 to 231 1/s). The 0.1 log-unit wobble is the prior on $k_g$ |
| $D$ at $q = 2.1$ (2 in) | 0.5–8 in | Flat, for the same reason |

**Pairs (part C,** `C_two_at_a_time.png`**).** $(t_{\mathrm{res},0}, a)$, $(k_d, t_{\mathrm{res},0})$ and $(k_d, k_{ad})$ show the same picture in two dimensions: a large region of no change and a cliff where the gate starts to bind. The best cells gain 0.01 log-units in-sample. The diagonal edge in $(k_d, t_{\mathrm{res},0})$ is the ridge $k_d\,t_{\mathrm{res},0} \approx$ constant. One cell, $t_{\mathrm{res},0} = 5.3$ s with $a = 2$, has a held-out 0.175, but its in-sample fit is 0.9 worse. It sits right on the cliff edge, like the $k_d$ dip.

## 5. All together (parts D, E, H and I)

### 5.1 Nested joint fits

Figure: `D_joint_fits.png`. Ten random starts per fit, every fold refitted.

| Fit | Free | $k$ | Log-lik | ΔAIC | Held-out Brier | Log loss | Missed at 5% (of 27) | Table 9 RMSE |
|---|---|---|---|---|---|---|---|---|
| D0 base | $k_s, k_g, u_0, \sigma$ | 4 | −31.27 | 0 | 0.217 | 0.873 | 3 | 11.1 °C |
| D1 | + $L_g$ | 5 | −28.84 | −2.9 | 0.236 | 0.980 | 3 | 11.9 °C |
| D2 | + $t_{\mathrm{res},0}$, $a$ | 6 | −31.27 | +4.0 | 0.217 | 0.873 | 3 | 11.1 °C |
| D3 | + $k_d$, $k_{ad}$ | 6 | −31.08 | +3.6 | 0.225 | 0.832 | 3 | 11.1 °C |
| D4 | + $t_{\mathrm{res}}(U)$, $k_d$, $k_{ad}$ | 8 | −31.27 | +8.0 | 0.217 | 0.873 | 3 | 11.1 °C |
| D5 | + $L_g$, $t_{\mathrm{res}}(U)$, $k_d$, $k_{ad}$ | 9 | −28.84 | +5.1 | 0.237 | 1.779 | 3 | 11.9 °C |
| D6 all | + $L_g$, $t_{\mathrm{res}}(U)$, $k_d$, $k_{ad}$, $D_d$ | 10 | −28.84 | +7.1 | 0.236 | 0.980 | 3 | 11.9 °C |
| D7 | D6 + $q$ ($D$ = 4 in) | 11 | −28.76 | +9.0 | 0.229 | 0.919 | 3 | 12.0 °C |
| **D8** | **log1p $t_g$: $k_s, k_g, \sigma, t_{g,0}, b$** | **5** | −31.48 | +2.4 | **0.185** | 0.936 | **0** | 17.8 °C |
| D9 | D8 + $t_{\mathrm{res}}(U)$, $k_d$, $k_{ad}$, $D_d$ | 10 | −31.48 | +12.4 | 0.211 | 1.252 | 3 | 17.8 °C |

In these fits the drop constants stayed at or near their defaults: the gate never bound. Only $L_g$ moved, to 0.10 m, with $u_0$ coming off its 2 m/s cap to 0.9 m/s.

### 5.2 The film-gate region

The profile scan (part E) found points that beat D6. The random starts had missed a region where the gate **does** bind. Restarting from those points (H4) gave better in-sample fits:

| Fit, restarted | Log-lik | Gain on base | Held-out Brier (optimistic, see below) | Table 9 RMSE |
|---|---|---|---|---|
| D6 | −28.21 | 3.1 | 0.255 | 10.6 °C |
| D5 | −28.29 | 3.0 | 0.215 | 10.6 °C |
| **D9** | **−26.01** | **5.3** | **0.157** | **10.2 °C** |

The held-out scores in this table are optimistic: each fold started from the full-data fit (point 1 below).

At the best D9 the gate makes a **floor**. MHSIT is the film threshold, about 654–658 °C, up to about 0.6 m/s, and the chemistry threshold above that. That follows Table 9's low, level values at 0–2 ft/s (677, 649 and 649 °C) and its rise above that (677 to 716 °C). The fitted gate values are $t_{\mathrm{res},0} = 0.43$ s, $a = 0$, $k_d = 0.31$ 1/s, $k_{ad}$ = Ranz–Marshall × 7.2 at $D_d$ = 9.7 mm (0.009, 0.047 and 0.099 1/s at 0, 0.61 and 3.35 m/s), $t_{g,0} = 0.56$ s, $b = 0.43$, $k_s = 7.6$, $k_g = 0.34$ 1/s, $\sigma = 17.6$ K.

**Why it does not survive the checks.**

1. **The held-out 0.157 is optimistic.** Its folds were started from the full-data optimum, which has seen the held-out series. Restarting every fit from a fixed grid of 33 starts chosen without the data (H6) never found this basin, and gave 0.211. The basin is a thin ridge in $k_d\,t_{\mathrm{res},0}$ (`E_profiles_D9.png`): $t_{\mathrm{res},0}$ has to sit within about 0.43–0.46 s at $k_d = 0.31$ 1/s, and the posterior jumps by 5.3 either side.
2. **A no-peeking test of the floor itself (part I,** `I_film_floor.png`**).** The floor is the one drop-stage quantity the data can see, so it was scanned directly on a fixed grid (600–760 °C for JP-4), with $k_{ad}$ off and $k_d\,t_{\mathrm{res},0}$ set by the floor. The floor for each held-out series was chosen by that fold's training fit alone.

   | JP-4, location 5 | No floor | Floor chosen in each training fold |
   |---|---|---|
   | Log1p $t_g$ (D8) | Brier 0.185, log loss 0.936, 0 missed | Brier **0.207**, log loss 0.797, 2 missed |
   | Hypot $t_g$ (D0) | Brier 0.217, log loss 0.873, 3 missed | Brier 0.204, log loss 0.829, 3 missed |

   In-sample the floor is clearly better: best at 650 °C (95%: 640–660 °C), log-likelihood up 4.3 and AIC 6.5 lower than D8. With the hypot form it also lets $u_0$ come off its 2 m/s cap to 0.32 m/s, close to Strasser's 0.25 m/s. But held out, the log1p model gets **worse** (0.185 → 0.207). The loss is all in one fold. S156 is the only series with low air speeds (0–2.5 m/s), and without it the training fits pick 630 °C instead of 650 °C, which then scores S156 badly. A floor fixed at 650–670 °C would score 0.159–0.166, but picking that value needs S156 itself. So the floor's level rests on one series.
3. **It fails on JP-8.** Physically, $T_{\mathrm{film}} \approx T_L + (T_L - T_c)/(e^{k_d t_{\mathrm{res}}} - 1)$. JP-8 boils at 192 °C against 99 °C for JP-4, so the same drop constants give JP-8 a floor of about **1400 °C**. JP-8 actually ignites at about 630 °C at low speed. With the JP-4 gate constants frozen, JP-8's held-out Brier is 0.341 and **all 32 fires are missed**. Refitted on JP-8 alone, the gate switches itself off. Scanning a floor on JP-8 directly picks 580 °C (95%: 560–600 °C, held-out 0.212 → 0.203). That is **lower** than JP-4's 650 °C, the opposite of what drop heating predicts for a fuel that boils 93 °C higher. So if there is a low-speed plateau, it is not drop heating. A more likely cause is the one Johnson gives for the dip in MHSIT at 0–1 ft/s: natural convection taking over the gas residence time when the ventilation is slow (§5.1.2, PDF p. 123).

### 5.3 What the data identify (Hessian and profiles)

At the part-D optima (D4, D6) the Hessian has four or five zero eigenvalues: $t_{\mathrm{res},0}$, $a$, $k_d$, $k_{ad}$ and $D_d$ have no effect at all there. At the best D9 (`E_profiles_D9.png`), using a rise of 1.92 in $-\log$ posterior as the 95% limit:

| Parameter | 95% range at the best D9 |
|---|---|
| $\sigma$ | 12–28 K |
| $b$ in $t_g(U)$ | about 0.1–1 (0 is 4.2 worse, 4 and above at least 12 worse) |
| $t_{g,0}$ | about 0.5–4 s |
| $k_s$ | about 8–10 1/s (a narrow, rugged valley) |
| $k_g$ | anything below about 1.2 1/s |
| $k_d\,t_{\mathrm{res},0}$ | 0.13–0.14 (separately: unidentified) |
| $a$ | 0 only (any $a > 0$ loses the floor) |
| $k_{ad}$ multiplier | 0.01–56 (unidentified) |
| $D_d$ | 2.9 mm and above (unidentified) |

## 6. Diameter terms (part F, Strasser smooth cylinders)

The location-5 data have one duct, so they cannot see $q$. Strasser's 1, 2 and 4 in cylinders can. Figure: `F_strasser_diameter_length.png`. Each target's own length is used as $L_g$.

| Fit | $q$ | $L_g$ scale | In-sample RMSE | Held-out RMSE (leave one condition out) | AIC |
|---|---|---|---|---|---|
| S0 no diameter term | 0 | 1 | 49.6 K | 55.5 K | 541.1 |
| **S1 $q$ fitted** | **2.06** | 1 | **24.0 K** | **27.8 K** | 467.7 |
| S2 $q$ and $L_g$ scale fitted | 1.38 | 2.5 | 23.3 K | 29.7 K | 464.3 |
| S3 $L_g$ scale only | 0 | 0.84 | 49.4 K | 59.4 K | 543.1 |

- **$q$ profile:** held-out RMSE 26.5 K at $q = 2$, within 1 K for $q$ = 1.5–2.5, and 55 K at $q = 0$. ODE3 agrees with ODE2's $q = 2.1$.
- **$L_g$ scale profile:** flat from 1 to 4 times the target length (27.7–29.0 K), worse below 0.5 (30–38 K). Using the target length is fine. $q$ and the length scale trade off, which is why S2 moves $q$ to 1.4.
- **The drop diameter $D_d$** is not identifiable on any data set here (Sections 4 and 5.3).

## 7. JP-8 transfer (part G)

JP-8 streams at location 5, eight test dates held out in turn. Brier for the 200 °C rule: 0.640.

| Fit | Held-out Brier | Missed at 5% (of 32) | Table 9 RMSE |
|---|---|---|---|
| G0 base refit | 0.214 | 2 | 18.6 °C |
| G1 all constants refitted (D6 set) | 0.224 | 2 | 18.4 °C |
| G2 base refit, JP-4's D6 constants frozen | 0.218 | 2 | 21.2 °C |
| **G3 base refit, JP-4's log1p $t_g$ constants frozen** | **0.209** | 2 | 17.5 °C |
| G5 log1p $t_g$ refitted on JP-8 | 0.212 | 2 | 16.4 °C |
| G4 JP-4's best D9 gate constants frozen | 0.341 | **32** | 764 °C |

The log1p gas time carries over to JP-8 (G3 is JP-8's best, and it uses JP-4's $t_{g,0}$ and $b$). The film floor does not (G4).

## 8. Optimal values to report

- **$k_d$:** not identifiable from these data. With the 10 s injection, any $k_d \ge 0.021$ 1/s gives the same fit, so keep the literature estimate, 0.14 1/s ($h_d$ = 440 W m⁻² K⁻¹, 3 mm). If the gate is forced to bind, the data fix only the product, $k_d\,t_{\mathrm{res},0} = 0.133$ (JP-4).
- **$k_{ad}$:** not identifiable. Ranz–Marshall (0.0125, 0.044 and 0.086 1/s at 0, 0.61 and 3.35 m/s for a 3 mm drop) is consistent with the data. At the default $k_d$, anything above about 10–20 × Ranz–Marshall is ruled out, because the drop then never reaches $T_L$. The limit scales with $k_d$ (about 50 × at the best D9, where $k_d = 0.31$ 1/s).
- **$t_{\mathrm{res}}(U)$ in the log1p form:** with the defaults, $a \lesssim 3$ and $t_{\mathrm{res},0} \gtrsim 1$ s. The data do not support a velocity dependence ($a > 0$) for the **fuel's** residence. They do support it for the **gas** residence: $b = 0.19$ in $t_g(U) = t_{g,0}/(1 + b\ln(1 + U/U_{\mathrm{ref}}))$, $t_{g,0} = 0.85$ s.
- **$L_g$:** not separately identifiable. Keep 22.5 in for the hypot form, or drop it by using the log1p $t_g$.
- **Diameters:** $q = 2.06$ (1.5–2.5) from Strasser, needed only when the duct size changes. $D_d$ is not identifiable.

## 9. Recommendations

The open checks on whether the log1p gas time is genuinely better are in `SCRUTINY_CHECKLIST.md`.

`parameter_study/D_mhsit_vs_velocity.png` shows MHSIT against air speed for the base fit, D8 and D8 with the 650 °C floor, over the trials and Table 9.

1. **Use the log1p gas time (D8) as ODE3's default.** *Done 26 Nov: `t_g_form = "log"` is now the default in `ode3_model.py`, refitted with starts chosen without the data. Held-out Brier 0.185, 0 of 27 fires missed.* It is the only change that improves held-out accuracy (0.217 → 0.185), it removes the missed fires at 5% (3 → 0), it adds just one parameter, and it carries over to JP-8. Its cost is a worse match to the Table 9 summary (17.8 °C against 11.1 °C), mainly at 0 and 3.35 m/s.
2. **Keep the drop constants at their literature values for streams, and do not fit them.** The stream data only set bounds on them. They matter for single drops and short residence times, where they need their own data.
3. **Treat the low-speed floor as a hypothesis, not a result.** It fits JP-4 and JP-8 better in-sample (650 and 580 °C), but its level rests on one JP-4 series (S156), it worsens held-out accuracy for the log1p model, and its fuel ordering contradicts drop heating. If it is kept, model it as a natural-convection plateau in the gas residence time, not as the film gate. Low-speed tests in other series would settle it.
4. **Keep $q$ = 2.1** for other duct sizes.
5. **The dashboard still runs ODE2.** If it is switched to ODE3, its cached fit refreshes automatically (the cache fingerprint covers the script and scenario). It reads `u0`, which is `None` in the log1p form, so its display of $u_0$ would need to show $t_{g,0}$ and $b$ instead.

## 10. Reproduce

From `final_model/ODE3/` with the project venv:

```bash
../../venv/bin/python parameter_study.py
```

```bash
../../venv/bin/python parameter_study_refine.py
```

```bash
../../venv/bin/python parameter_study_check.py
```

```bash
../../venv/bin/python parameter_study_profiles.py D9
```

```bash
../../venv/bin/python parameter_study_jp8.py
```

```bash
../../venv/bin/python parameter_study_floor.py
```

```bash
../../venv/bin/python plot_parameter_study.py
```

The first takes about 35 minutes on 14 cores. The floor scan takes about 40 minutes (`--lean`, log1p form only, about 10). The others take 5–25 minutes each. `--quick` on the first is a 5-minute smoke test.
