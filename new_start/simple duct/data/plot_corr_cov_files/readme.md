# Plotting scripts

The `fuel_5606/` and `fuel_JP-4/` directories contain three configuration **Python files**, replacing the configuration directories in the original skeleton, plus `corr_cov.py` for pooled matrices. Each file reads `../input/App_A.xlsx` with pandas and explicitly filters its fuel and, for configuration plots, its duct configuration. Actual paths resolve relative to the scripts, so the working directory does not matter.

`nominal_settings.py` adds report-guided nominal values, candidate values, source references and review statuses. `plot_common.py` contains cleaning, grouping by those nominal settings, observed-minimum extraction, piecewise-linear curve support and metadata writing. It contains no matplotlib drawing. Each output PNG has its own standalone, loop-free plotting function inside the corresponding fuel/configuration file or `corr_cov.py`. Subplots, individual lines and matrix annotations are written explicitly. Per-file `main()` functions call the plotting functions directly, without a figure loop.

All outputs go under `../output/`; no results are written into this code directory. See `../../plotting_functions.md` for the complete function-to-figure index and `../../readme.md` for execution and the matching definition.

Each file now has pandas code at the start, matching/preparation next, and separately labelled graph blocks at the bottom. The data are read once per file, not once per graph. All JSON output is stored under `../output/json/`, with fuel/configuration subdirectories; PNG figures stay in their existing fuel/configuration output directories.
