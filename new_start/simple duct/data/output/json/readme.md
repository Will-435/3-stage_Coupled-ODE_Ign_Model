# JSON output data

All generated JSON for `new_start` is stored here. The `fuel_5606/` and `fuel_JP-4/` directories mirror the corresponding figure-output directories: three duct configurations plus `pooled_matrices/`. They hold filtered trials, grouping records, observed boundary selections, numeric matrices, summaries and generated-file manifests.

`figure_functions.json` maps each of the 14 graph functions to its Python file and PNG output. Groups now use nominal settings rather than kNN or measured-value tolerance bins. Records include actual measurements, reconstructed targets, assignment statuses, group membership, selected minimum rows, curve knots and piecewise-linear coefficients. Figures themselves remain in `../fuel_5606/` and `../fuel_JP-4/`.

`nominal_settings/` holds `annotated_trials.json` for the full 1,861-row DataFrame, `assignment_rules.json` and `assignment_summary.json`. High-realism candidate values are flagged for series review; they are not treated as verified targets. Missing surface/fluid-temperature targets are explicitly unavailable. Re-running `../../../run_all.py` regenerates all outputs.
