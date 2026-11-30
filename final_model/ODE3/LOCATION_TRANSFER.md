# ODE3 at the other release locations (28 Nov 2026)

Does ODE3, fitted to JP-8 streams at location 5, predict JP-8 streams released at locations 1, 2, 4 and 6?

**Held fixed.** The fuel (JP-8), release method (stream), test article (high realism), model, scenario and priors stay the same. Only the release location changes.

**Rows used.** Every row whose `special_condition` column holds any note is left out. That covers the ventilation-air-pressure tests and the baffle tests. Rows 1556–1558, 1560–1562, 1586–1588 and 1785–1787 are also left out. None of the rows at locations 1, 2, 4 and 6 has a note, so only location 5 changes. **Location 3 is not scored**, because it has 8 trials from a single test date.

**Refit.** ODE3 is refitted on the 77 clean location-5 trials (29 fires, seven test dates), so the same rule governs the fit and the scores. This is a different set of 77 from the saved fit (`fit_results/ode3_fit_jp8.json`). The saved fit kept the noted fires 1559, 1584 and 1585, and left out 1617–1619, which are no-fires at 11–12 ft/s with no note. The refit gives $k_s = 2.99$, $k_g = 0.257$, $k_a = 0.708$ 1/s, $t_{g,0} = 2.32$ s, $b = 0.389$ and $\sigma = 47.2$ K, against 3.46, 0.374, 0.796, 2.11, 0.240 and 48.0 for the saved fit. The saved weights give almost the same scores at the other locations (Section 4).

**Location 5's score** is held out by test date: each date is left out in turn, ODE3 is refitted on the rest, and the date left out is scored. The other locations were never seen by any fit.

**Code and outputs.** `location_transfer.py` runs in about 30 s. Outputs are in `location_transfer/`: `results.json`, `trials.csv` (one row per trial, with its MHSIT and probabilities), `brier_by_location.png` and `margin_by_location.png`.

![Brier score and trials by location](location_transfer/brier_by_location.png)

## 1. Answers first

| Location | Trials (fires) | Test dates | ODE3 Brier [95% CI] | 200 °C rule Brier [95% CI] | Fires missed at 5% | AUC | Threshold offset, K [95% CI] |
|---|---|---|---|---|---|---|---|
| 1 | 51 (25) | 3 | **0.393** [0.277, 0.512] | 0.510 [0.373, 0.647] | **13 of 25** | 0.73 | **−124** [−143, −105] |
| 2 | 23 (8) | 2 | 0.201 [0.083, 0.339] | 0.652 [0.435, 0.826] | 1 of 8 | 0.95 | −55 [−85, −24] |
| 4 | 17 (8) | 2 | 0.220 [0.115, 0.336] | 0.529 [0.294, 0.765] | 0 of 8 | 0.72 | −9 [−40, 22] |
| 6 | 19 (7) | 2 | 0.278 [0.176, 0.390] | 0.632 [0.421, 0.842] | 0 of 7 | 0.76 | +43 [14, 72] |
| 2, 4 and 6 together | 59 (23) | – | 0.231 | 0.610 | 1 of 23 | – | – |
| 1, 2, 4 and 6 together | 110 (48) | – | 0.306 [0.239, 0.374] | 0.564 [0.473, 0.655] | 14 of 48 | 0.66 | −57 [−70, −44] |
| **5, held out by date** | 77 (29) | 7 | **0.220** [0.163, 0.280] | 0.623 [0.519, 0.727] | 3 of 29 | 0.75 | −10 [−22, 2] |

- **200 °C rule** is the naive screen: flag any surface at or above 200 °C. Every trial here is above 200 °C, so it predicts a fire every time. It never misses a fire, and its Brier score is the fraction of trials that did not ignite.
- **Threshold offset** $\Delta$ is the shift that best fits the location in $P = \Phi((T_s - \mathrm{MHSIT} - \Delta)/\sigma)$, with $\sigma$ held at the fitted value. $\Delta < 0$ means fuel at that location ignites at lower surface temperatures than ODE3 predicts, which is the unsafe direction.

**In short.**

- **ODE3 beats the 200 °C rule at every location.** Its Brier scores are 0.20–0.39, against 0.51–0.65 for the 200 °C rule. The 200 °C rule scores badly because it flags every trial, so every non-fire counts as a false alarm.
- **Locations 2, 4 and 6 do about as well as location 5.** Their Brier scores are 0.201, 0.220 and 0.278, against 0.220 on location 5, and together they score 0.231. Their 95% intervals all contain location 5's score. Their offsets (−55, −9 and +43 K) lie within location 5's own day-to-day scatter, which runs from −85 to +47 K (Section 2). At location 6, ODE3 is about 40 K cautious: it raises false alarms but misses no fires.
- **Location 1 is the problem.**
  - Its Brier score is 0.393. That is the worst of any location, and well above ODE3's 0.220 on location 5. It is still better than the 200 °C rule (0.510), but the 200 °C rule misses none of location 1's fires, while ODE3 misses about half.
  - Fuel there ignites about 124 K below ODE3's predicted MHSIT. Fires happen at surface temperatures as low as 418 °C, against a predicted MHSIT of about 600–650 °C.
  - ODE3 gives location 1 an average fire probability of 7%, but 49% of its trials fired. It misses 13 of its 25 fires at the 5% level, and 24 of 25 at the 50% cutoff. Every miss is in the unsafe direction.
- **It is the level, not the shape.** Within a location, ODE3 still ranks the trials reasonably well (AUC 0.73 at location 1, 0.95 at location 2). What fails at location 1 is the level of the threshold. A single offset there would bring its Brier score from 0.393 to 0.231. That figure is in-sample, so it is the best a location term could do. Even then a constant offset does not fit location 1 fully (Section 3).
- **Not specific to ODE3.** The four-input logistic regression, trained on the same 77 clean location-5 trials, also fails at location 1 (Brier 0.383). So the failure comes from a difference between locations, not from the ODE3 equations.

## 2. Location 1 is a location effect, not a bad test day

Locations 1, 2, 4 and 6 were tested between 29 Feb and 3 Mar 1988. Most location-5 trials were run between 31 Mar and 29 Apr. So a cold or hot test day could pass for a location effect. Two checks rule that out for location 1.

**Day-to-day scatter at location 5.** Fitting the offset separately to each location-5 test date, using held-out predictions, gives −85, −36, +2, +5, +7, +42 and +47 K. Locations 2, 4 and 6 fall inside that range. Location 1 falls well outside it, on all three of its test dates.

**Locations compared on the same day** (offset in K):

| Date | Loc 1 | Loc 2 | Loc 4 | Loc 5 | Loc 6 |
|---|---|---|---|---|---|
| 29 Feb 1988 | **−170** | −43 | −53 | – | – |
| 1 Mar 1988 | – | −65 | +15 | −36 | +37 |
| 2 Mar 1988 | **−123** | – | – | – | +48 |
| 3 Mar 1988 | **−89** | – | – | – | – |

- On 29 Feb, location 1 sits about 120 K below locations 2 and 4.
- On 2 Mar, it sits about 170 K below location 6.
- On 1 Mar, the only day location 5 was tested alongside the others, locations 2, 4, 5 and 6 agree within about 100 K, and their intervals overlap.

![Outcomes against the model margin](location_transfer/margin_by_location.png)

## 3. Location 1 also has a different speed trend

Location 1 is the only other location tested away from 1 ft/s. Its gap to ODE3 is largest at low air speed:

| Air speed | Trials (fires) | ODE3 MHSIT | Lowest $T_s$ that ignited | Gap | Fires missed at 5% | Test date |
|---|---|---|---|---|---|---|
| 0 ft/s | 5 (2) | 604 °C | 460 °C | 144 K | 2 | 2 Mar |
| 1 ft/s | 14 (9) | 621 °C | 426 °C | 195 K | 4 | 29 Feb |
| 2 ft/s | 8 (4) | 634 °C | 418 °C | 216 K | 4 | 2 Mar |
| 4 ft/s | 6 (1) | 641 °C | 513 °C | 128 K | 1 | 2 Mar |
| 6 ft/s | 11 (5) | 648 °C | 570 °C | 78 K | 1 | 2–3 Mar |
| 8 ft/s | 7 (4) | 653 °C | 568 °C | 86 K | 1 | 3 Mar |

The 0, 2 and 4 ft/s trials, and 5 of the 11 at 6 ft/s, were all run on the same day (2 Mar). The gap is about 145–215 K at 0–2 ft/s and about 80 K at 6–8 ft/s, and 10 of the 13 missed fires are at 2 ft/s or below. At location 1, the ignition temperature rises with air speed much more steeply than ODE3's location-5 trend allows, so a constant offset would not fully fix it.

## 4. Checks

- **Saved weights instead of the refit.** On the same rows, the saved fit scores 0.378 at location 1 (11 of 25 fires missed at 5%), 0.201 at location 2, 0.219 at location 4 and 0.274 at location 6. Across all four locations it scores 0.299, against 0.306 for the refit. The conclusions do not depend on which fit is used.
- **Location 5 under the new rule.** Its held-out Brier score is 0.220. The saved fit's 0.237 was on a different set of rows, so the two can't be compared directly. The in-sample Brier is 0.156, but that is not a fair comparison.
- **Sample sizes.** Locations 2, 4 and 6 have 17–23 trials from two days each, so their intervals are wide. A Brier score that matches location 5's at one of them means it transfers within that precision, not that it is proven equal. Location 1 has 51 trials, and its offset is clear of zero on every test date (likelihood-ratio p < 10⁻¹⁵ overall).
- **Conditions are inside the training range.** Air temperature at the other locations is 30–93 °C, pressure is 98.8–100.0 kPa and speed is 0–2.5 m/s. All of these lie within the clean location-5 trials (23–302 °C, 98.1–100.0 kPa, 0–3.8 m/s). So location 1's failure is not extrapolation in the conditions.
- **What the locations are.** The workbook gives only the location number. Its physical meaning (position on the high-realism article, and whether the stream lands on a clamp, a flat or a pocket where fuel can pool) is in the report's description of the rig, which I did not check. A pooling or sheltered spot would fit both findings at location 1: a lower threshold, and a strong speed effect.
- **Earlier pooling check.** The 6 Nov minutes record "JP-8 locations 1 and 5 poolable" (Layan). This test says ODE3's location-5 threshold is about 120 K too high at location 1. The two should be reconciled before the report says the location-5 fit covers location 1.

## 5. What this means for the model

- ODE3's JP-8 fit holds at location 5. The evidence also supports locations 2, 4 and 6, within its usual day-to-day scatter.
- Do not use it as a safety screen at location 1. There it misses about half the fires at the 5% level, all in the unsafe direction.
- Location 3 has too few trials to judge.
- Within each location the model still ranks trials sensibly, so what is missing is a location-dependent level. At location 1 that term must also steepen the speed trend. In ODE3's terms it could be a location-specific heating rate $k_s$, gas time $t_{g,0}$ or film gate (fuel staying longer on the duct). With 17–51 trials per location, it is best fitted as a hierarchical location term rather than a separate fit per location.
