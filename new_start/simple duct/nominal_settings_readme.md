# Nominal settings and connected minimum-ignition curves

The measured columns in `data/input/App_A.xlsx` are unchanged. `clean_trials()` now adds nominal columns to every imported DataFrame. `reconstruct_nominals.py` exports the entire annotated DataFrame under `data/output/json/nominal_settings/`; each configuration's `filtered_trials.json` also contains the new columns.

## Columns

| Column | Meaning |
|---|---|
| `nominal_velocity_ftps` | Unique nearest applicable report target; not a rounded measured value |
| `nominal_air_temp_f` | Intended air-temperature condition |
| `nominal_pressure_psia` | Intended absolute-pressure condition |
| `nominal_flow_rate_ml_s` | Printed injection flow rate, or the documented simple-duct default |
| `nominal_injection_time_s` | Printed injection duration, or the documented simple-duct default |
| `nominal_surface_temp_f` | Unavailable unless an absolute commanded target can be established; currently blank |
| `nominal_fluid_temp_f` | Unavailable in the workbook; blank |
| `nominal_velocity_m_s`, `nominal_air_temp_c`, `nominal_pressure_kpa` | Nominal values converted to SI units |
| `nominal_*_status`, `nominal_*_basis` | How the assignment was made, with source references where applicable |
| `nominal_*_candidate_*` | Nearest proposed target retained for inspecting unresolved assignments |
| `nominal_*_offset_*` | Measured value minus assigned nominal value |
| `nominal_review_flag` | Large drift, unresolved velocity, or unverified experimental-series assignment |
| `nominal_group_eligible` | Whether the row can enter the current report-guided simple-duct plots |
| `nominal_assignment_status` | Overall interpretation of the row's assignments |

Categorical inputs such as fuel, heating and configuration keep their recorded categories. Fire/no-fire and ignition delay are outcomes and have no nominal target. The nominal surface-temperature column is not filled by rounding to 50°F: a 50°F step does not establish the starting setpoint or the commanded value for an individual trial. Measured surface temperature always determines the minimum.

## Simple-duct reconstruction

Section 4.1 and Table 4 (PDF pages 67 and 73) support:

- Air velocity targets: **1, 2, 4, 6, 8 ft/s** for the current programme, without borrowing 0 ft/s entries from General Dynamics.
- Air temperature: **120°F**.
- Absolute pressure: **14.4 psia**.
- Spray flow rate and duration: **8 ml/s for 5 seconds**.

The nearest velocity must be unique and at most 0.5 ft/s away. This maximum offset is an analyst review limit, not a stated instrument uncertainty. For instance 1.15 and 1.36 ft/s map to 1 ft/s; 1.78 and 2.07 ft/s map to 2 ft/s. A tie at 1.5 ft/s remains unassigned. Measured air-temperature drift does not create a new nominal condition: a target of 120°F remains 120°F, with the actual reading and its offset retained. An absolute temperature offset above 25°F is flagged for review without silently changing the documented target or deleting the row.

All **249 simple-duct rows** receive eligible assignments, including the 29 JP-4 trials whose duct configuration is recorded as `not stated`. Those 29 are not relabelled as bare: the five nonempty requested bare/clamp selections contain **220 rows**, and JP-4 vertical-clamp remains empty.

## High-realism reconstruction is provisional

The other **1,612 rows** receive the same nominal columns, candidate targets and explicit review statuses. Tables 7–9 list pressure levels 5, 10, 14.4, 20 psia, air-temperature levels 120, 300, 600°F, and velocity levels including 0 and 11 ft/s. However, those lists do not prove which test series each row belongs to.

Nearest-level high-realism values are labelled `candidate_requires_series_review`, with separate out-of-range and ambiguity flags. They are **not eligible** for the current nominal-group plots. An explicit 20 fps heading is preserved as a nominal target but flagged because its recorded measurements conflict. The special no-bleed-air temperature sweep is not forced into the main 120/300/600°F levels. Missing surface/fluid-temperature targets and unstated high-realism injection settings remain blank.

This makes uncertainty visible rather than claiming every historical target has been recovered. Further high-realism plotting needs a series-level review against the appendix headings and report.

## How the graphs are rebuilt

1. Select the fuel and recorded duct configuration with pandas.
2. Separate heating, release method, location, impingement, special conditions and nominal injection settings.
3. Group by nominal pressure and air temperature, then nominal velocity. Pool dates within the same held conditions.
4. Select the lowest **measured** surface temperature with fire in each nominal-velocity group. Ties use the lowest source row ID.
5. Plot that temperature against **nominal** velocity and connect all selected minima in velocity order. Raw trials also use nominal y coordinates so the comparison within each velocity setting is clear. Actual measured velocities remain in the data.

No kNN or ±1 ft/s grouping remains in this workflow. The 1 and 2 ft/s settings cannot be merged. Pressure/air-temperature figures now have one nominal line per heating/configuration condition because the simple-duct programme held those inputs constant. They show the same underlying velocity response in blue or red; they do not establish separate pressure or air-temperature effects.

The 14 current PNGs each retain their own labelled plotting function/block, with pandas preparation at the top of the file and no plotting loops. Pooled correlation/covariance matrices still use **measured** variables and all valid trials for the selected fuel; they are descriptive matrices, not matrices of reconstructed treatment levels.

Both named configuration PNGs now use a combined grid: available nominal pressures across columns, heating/held-condition combinations down rows, and all nominal velocities within each cell. The axes stay as measured surface temperature on x and nominal velocity on y, with shared scales and consistent velocity ticks. The current simple-duct data supply only one pressure column. `comparison_layout.json` records the complete cell membership and limits; newly verified pressure conditions require corresponding explicit plotting blocks before rendering.

## Exported functions and provenance

The `curves` entries in `pressure_groups.json` and `air_temperature_groups.json` contain nominal-velocity knots, actual minimum temperatures, selected source row IDs, and piecewise-linear segments. Each segment stores its velocity interval, slope in °C per ft/s and intercept, describing `T_min(V) = slope * V + intercept` on that interval. `evaluate_observed_minimum()` in `plot_common.py` evaluates those connected-minima curves and refuses extrapolation outside their observed domain.

These functions are empirical summaries of the observed minimum ignitions. They do not reconstruct the report's complete three-non-ignition stopping sequence, account for unequal numbers of trials, establish a minimum where no fire occurred, or assign an ignition probability. Connecting points is not evidence that the interpolated temperatures are safe limits.
