# High-realism ignition bubble plots

Only the **67 temperature-named bubble PNGs** are retained. The older all-temperature line graphs, review PNGs and matrix PNGs have been removed, and scripts no longer generate them. Simple-duct analyses in the sibling directory are unchanged. Supporting trial data and numeric correlation/covariance matrices remain available.

## Run

Install `requirements.txt` in your Python environment, then run `python run_all.py` from this directory, or invoke that file by its quoted path. Run checks with `python -m unittest discover -s . -p test_plots.py -v`. All paths are relative to the script location, independent of your working directory.

## Output names and location

Open `data/output/fuel_<fuel>/release_method_<method>/spray_direction_<direction>/` or `combined/`. The retained image names are:

- `bubble_air_temperature_120F.png` — 48.9°C nominal air temperature.
- `bubble_air_temperature_300F.png` — 148.9°C nominal air temperature.
- `bubble_air_temperature_600F.png` — 315.6°C nominal air temperature.

Only temperatures with eligible observations are printed. Each PNG holds one nominal air temperature and separates populated pressure, physical-context and direction combinations into panels. Combined selections put both upstream and downstream in the same PNG but keep their panels distinct. Empty panels and empty figures are skipped. No-ignition-only panels remain because they contain observations. Missing combinations are documented in each output README.

Red circles denote ignition, blue crosses denote no ignition, and symbol area is 65 points² per trial of that outcome at the exact measured surface-temperature/nominal-velocity coordinate. Hollow black circles show minimum observed ignition points, joined by a black line within matching held conditions. Mixed outcomes overlap. Nearby surface temperatures are never rounded or merged to enlarge bubbles. Most coordinates have few repeated trials, so the main benefit is separating nominal air temperatures.

These are observed outcomes and minimum-ignition curves, not inferred continuous fire/no-fire zones or calibrated ignition probabilities. Blank areas are untested.

## Directory template

```text
high realism/
├── readme.md
├── requirements.txt
├── run_all.py
├── reconstruct_nominals.py
├── test_plots.py
├── nominal_settings_readme.md
├── report_protocol.md
├── plotting_functions.md
├── figure_catalogue.py
└── data/
    ├── input/App_A.xlsx
    ├── plot_corr_cov_files/
    │   ├── plot_common.py
    │   ├── nominal_settings.py
    │   └── fuel_<fuel>/
    │       ├── corr_cov.py             # numeric matrix exports only
    │       └── release_method_<method>/
    │           ├── upstream.py
    │           ├── downstream.py
    │           ├── not_applicable.py
    │           └── combined.py
    └── output/
        ├── csv/                        # supporting trial tables
        ├── json/                       # ALL JSON and numeric matrices
        └── fuel_<fuel>/
            ├── pooled_matrices/        # documentation; numeric data under json/
            └── release_method_<method>/
                ├── spray_direction_upstream/
                ├── spray_direction_downstream/
                ├── spray_direction_not_applicable/
                └── combined/
```

The same skeleton exists for five fuels (5606, 7808, 83282, JP-4 and JP-8) and three release methods (spray, stream and drip). Stream/drip direction is not applicable. Only 5606 has drip trials in this workbook. Void combinations contain a README saying **no matching data**, without an invented graph.

## Pandas first, explicit plotting below

Each direction/combined Python file reads the workbook with pandas, cleans and selects the apparatus/fuel/release/direction, then prepares all DataFrames above the drawing functions. Every retained PNG has its own named function and explicit `# %% GRAPH:` block. There are no loops or comprehensions in plotting functions, their main functions or the figure runner. Data preparation and metadata exports may use loops.

`plotting_functions.md`, `figure_catalogue.py` and `data/output/json/figure_functions.json` map each retained PNG to its function and source. A layout guard prevents new conditions from being silently omitted. Update explicit plotting blocks when the input design changes.

## Data and interpretation

The complete read-only workbook contains 1,861 Appendix A trials; this workflow selects the 1,612 high-realism trials. There are 1,389 provisional nominal-grouped trials and 223 unassigned/conflicting records retained for review in CSV/JSON. No review PNG is produced. `data/output/csv/` and `data/output/json/` mirror the fuel/release/direction structure. `bubble_groups.json` preserves source row IDs, counts, observed fire fractions and minimum row IDs; an observed fraction is not a calibrated probability.

High-realism nominal assignments are **provisional** nearest-report-level candidates, not individually verified experimental-series settings. See `nominal_settings_readme.md`. Conflicting 20-fps records and no-bleed-air temperature sweeps do not enter nominal curves. Grouping retains direction, location, flow, duration, impingement and special conditions. General spray defaults (8 ml/s, 5 s) and stream defaults (2 ml/s, 10 s), from Section 2.2.2, are explicitly inferred where the workbook omits them; they are not confirmed per-trial settings. Drip unknowns remain unknown. Measured columns and source headings are preserved. Fluid-temperature data are unavailable.

`corr_cov.py` now exports only numeric Pearson correlation and sample covariance of the four measured SI variables for each fuel's high-realism trials. These pooled associations do not isolate causal effects. No simple-duct trials enter these matrices.
