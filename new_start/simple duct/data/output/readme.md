This folder contains the generated figures and supporting JSON records for fuels 5606 and JP-4. Each fuel has three configuration directories and one `pooled_matrices/` directory. Run `../../run_all.py` to regenerate them.

Configuration plots show nominal air velocity (m/s) against measured hot surface temperature (°C). Both pressure and air-temperature figures group by report-guided nominal settings, replacing the old measured-value bins and kNN matching. Hollow circles mark minimum measured ignition temperatures at each nominal velocity; lines connect minima under the same nominal held conditions. Heating and release conditions remain separate. These are descriptive observed-minimum curves, not probability-calibrated MHSIT estimates. The simple-duct programme has only one nominal pressure and air temperature.

Every output directory has a README, including explicit “no matching data” explanations where a requested comparison is unsupported. Fluid temperature is omitted. See `../../readme.md` for the grouping method and limitations.

All JSON output is stored in `json/`, mirroring the fuel/configuration and pooled-matrix directory structure. This includes numeric data, grouping records, summaries, generated-file manifests and `figure_functions.json`. The existing fuel directories contain PNG figures and explanatory READMEs.

The existing `pressure_01.png` and `air_temperature_01.png` names now each contain a combined grid: one column per available nominal pressure, separate rows for heating/held conditions, and all nominal velocities plotted within each cell. The axes and scales are shared for direct comparison. Current simple-duct files have only the 14.4 psia column. The layout and exact source membership are saved in each configuration's `comparison_layout.json` under `json/`.

`json/nominal_settings/` contains the full annotated DataFrame, assignment rules and status summary. Per-curve JSON includes knots and piecewise-linear segment coefficients. See `../../nominal_settings_readme.md` for provenance, assignment uncertainty and unverified high-realism candidates. Pooled matrices continue to use measured variables.
