# Data interrogation

Finds the set-point (nominal) values of the ventilation variables in the INSANEDOC Appendix A data, and shows how
the testers combined them.

```bash
python nominal_values.py      # KNN grouping, writes output/numerical/
python plotting.py            # figures, writes output/visual/
```

Needs pandas, numpy, scikit-learn and matplotlib. `nominal_values.py` reads `appendixA_clean.csv` from
`../GAM method 1/data/input/numerical/` or `../data/input/numerical/`, or the path given with `--input`.

## What the testers varied

From Johnson, Roth and Moussa, *Hot Surface Ignition Tests of Aircraft Fluids* (AFWAL-TR-88-2101, 1988). The test
matrices are Table 5 (high realism, PDF page 80) and Table 3 (simple duct, PDF page 68). The summary on PDF page 5
says "ventilation air pressure, temperature, velocity and fluid flowrate were varied".

| Variable | Set by the testers | Levels in the report |
| --- | --- | --- |
| Air velocity | yes, independently | 0 to 8 ft/s sweeps (0, 1, 2, 4, 6, 8); 11 ft/s for ram simulation and baffle tests |
| Air pressure | yes | 5, 10, 14.4 psia (altitude simulation, at 2 ft/s); 14.4, 20 psia (ram simulation, at 11 ft/s) |
| Air temperature | yes | 120, 300, 600 °F (at 2 ft/s); one no-bleed-air run listed at "480/600 °F" |
| Fluid | yes, categorical | JP-4, JP-8, MIL-H-5606, MIL-H-83282, MIL-L-7808 |
| Delivery | yes, categorical | spray from upstream or downstream, stream at locations 1–6, drip |
| Flowrate and duration | yes, few tests | spray 4, 8, 12 ml/s for 5 s; stream 1, 2, 3 ml/s for 10 s; 10 s or 40 s |
| Test article and set-up | yes, categorical | simple duct or high realism; hot-air or resistance heating; clamp; baffle; nacelle orientation |
| Duct (surface) temperature | the search variable | stepped down 50 °F after each ignition; not a set of levels |
| Fluid temperature | not varied | about 80 °F throughout |
| Ignition, delay | the response | fire or no fire; delay in seconds for fires |

Only velocity, pressure and air temperature are continuous set points, so those are the three the scripts group.

## Method

1. A run is one step-down search at fixed set points, so groups are found per run from the run's mean measured value.
   Every injection inherits its run's group.
2. Runs whose mean is close to a documented level seed that level. A k-nearest-neighbours classifier (k = 5) trained on
   the seeds then labels every run.
3. Runs far from every documented level (one run at 19 to 26 ft/s) form their own "unlisted" group.
4. Each group's nominal value is the most common `np.round()` integer of its measured values.

The KNN groups match the nominal labels already in the transcription for every run.

## Results

| Variable | Nominal values found (runs) |
| --- | --- |
| Air velocity, ft/s | 0 (16), 1 (86), 2 (96), 4 (32), 6 (31), 8 (36), 11 (33), and 20 (1, unlisted) |
| Air pressure, psia | 5 (11), 10 (12), 14 (298), 20 (10) |
| Air temperature, °F | 117 (287), 296 (27), 572 (17) |

The air temperatures come out at 117, 296 and 572 °F rather than 120, 300 and 600 °F. Readings scatter by tens of
degrees within a run, so the most common integer is not the set point. `output/numerical/appendixA_nominal.csv` keeps
both: `<variable>_group` is the documented level and `<variable>_nominal` is the integer.

Pairwise straight-line fits, one point per run (`independent_pairs.png`):

| Pair | r | R² |
| --- | --- | --- |
| velocity and pressure | 0.29 | 0.09 |
| velocity and air temperature | −0.05 | 0.00 |
| pressure and air temperature | 0.01 | 0.00 |

The low r values understate the dependence. Most runs sit at 14.4 psia and about 120 °F, and the other levels were
tested one variable at a time from that baseline (`output/numerical/nominal_combinations.csv`):

- 5 and 10 psia were only tested at 2 ft/s, and 20 psia only at 11 ft/s. Pressure and velocity cannot be separated
  away from 14.4 psia.
- 300 °F air was tested at 2 and 11 ft/s, and 600 °F air only at 0 and 2 ft/s. Only one run each combines 5 or
  10 psia with 300 °F air, and none combines a non-standard pressure with 600 °F air.

So a model can estimate each variable's effect along its own sweep. Combined changes, such as low pressure with hot
air, are extrapolation.

## Outputs

- `output/numerical/appendixA_nominal.csv`: the input rows with group and nominal columns for each variable
- `output/numerical/nominal_groups.csv`: one row per group, with counts, measured range and agreement with the transcription
- `output/numerical/independent_pairs_regression.csv`: slope, intercept and r for each pair
- `output/numerical/nominal_combinations.csv`: runs at each tested combination of nominal values
- `output/visual/nominal_groups_1d.png` and `.svg`: every injection's measured value on one axis per variable, coloured by group
- `output/visual/independent_pairs.png` and `.svg`: the three pairs with least-squares lines
