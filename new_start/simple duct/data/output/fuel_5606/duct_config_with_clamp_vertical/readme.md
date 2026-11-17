# 5606: with clamp (vertical)

Retained trials: 16. Excluded invalid trials: 0.

Source: data/input/App_A.xlsx, data sheet. Units shown: °C, m/s and kPa absolute.

Groups use report-guided nominal velocity, air temperature and pressure, replacing kNN and ±1 measured-value bins. Simple-duct targets are 1,2,4,6,8 ft/s, 120°F and 14.4 psia (Table 4). Unique nearest velocity assignment requires an offset no greater than 0.5 ft/s; ambiguous/far readings are retained but flagged. Recorded values and assignment provenance remain in the DataFrames. Heating, duct and release conditions remain separate; test days are pooled.

Both raw points and hollow-circle minima are displayed at NOMINAL velocity; actual measured velocities are retained in JSON. The minimum is selected using MEASURED surface temperature, not a rounded or invented nominal surface setpoint. All minima in the same nominal condition are connected in nominal-velocity order. No-fire-only groups have no minimum. The exported curves contain knots and piecewise-linear segments; they are descriptive observed minima, not probability-calibrated safety limits or reconstructed stopping-rule MHSIT.

Each named PNG is one combined image: available nominal pressures across columns, heating/held conditions down rows, all nominal velocities within each cell. Shared axis limits and velocity ticks allow direct comparison. The present simple-duct subset has only one pressure column. Layout provenance is in comparison_layout.json under the JSON directory.

The JSON files preserve source row IDs, group ranges, counts and selected boundary observations. They are stored in `data/output/json/fuel_5606/duct_config_with_clamp_vertical/`.

## Missing comparisons

- vent_air_press_psia: Panel 1: no matching data for a supported multi-line comparison (only one nominal condition tested; no line has two boundary points).
- vent_air_press_psia, panel 1, condition 0, airflow group 1.0: no matching data with an observed ignition.
- vent_air_press_psia, panel 1, condition 0, airflow group 2.0: no matching data with an observed ignition.
- vent_air_press_psia, panel 1, condition 0, airflow group 4.0: no matching data with an observed ignition.
- vent_air_press_psia, panel 1, condition 0, airflow group 6.0: no matching data with an observed ignition.
- vent_air_press_psia, panel 1, condition 0, airflow group 8.0: no matching data with an observed ignition.
- vent_air_temp_f: Panel 1: no matching data for a supported multi-line comparison (only one nominal condition tested; no line has two boundary points).
- vent_air_temp_f, panel 1, condition 0, airflow group 1.0: no matching data with an observed ignition.
- vent_air_temp_f, panel 1, condition 0, airflow group 2.0: no matching data with an observed ignition.
- vent_air_temp_f, panel 1, condition 0, airflow group 4.0: no matching data with an observed ignition.
- vent_air_temp_f, panel 1, condition 0, airflow group 6.0: no matching data with an observed ignition.
- vent_air_temp_f, panel 1, condition 0, airflow group 8.0: no matching data with an observed ignition.
