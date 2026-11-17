# Fuel JP-4: Python scripts

Run `duct_type_bare.py`, `duct_type_w_clamp.py` or `duct_type_w_clamp_v.py` to import the workbook with pandas, select fuel JP-4 and the named duct configuration, and plot observed ignition boundaries with raw trial markers. These are files, not subdirectories. Each PNG has its own standalone, loop-free plotting function in this directory's Python files. Shared data preparation lives in the parent `plot_common.py`; it does not draw graphs. The complete function index is in `../../../plotting_functions.md`.

`corr_cov.py` creates Pearson correlation and sample covariance matrices pooled across every valid trial for this fuel, including unspecified configurations. Outputs belong in `../../output/fuel_JP-4/`, with configuration subdirectories and `pooled_matrices/`. Fluid temperature is omitted. See `../../../readme.md` for running instructions, tolerance rules and interpretation.

Pandas loading and filtering are at the start of each file, followed by matching/preparation. Separate labelled graph functions are at the bottom. JSON data and manifests are stored in `../../output/json/fuel_JP-4/`, mirroring the figure subdirectories.

