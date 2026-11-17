# Observed ignition boundaries and pooled matrices

This is a standalone analysis of `data/input/App_A.xlsx` (the workbook is named **App_A**, not Ann_A). All scripts and outputs for this analysis stay inside `new_start/simple duct`. The source workbook is read-only. The scope is fuels **5606** and **JP-4**. Fluid temperature is omitted because the workbook does not record it.

## Run

From `new_start`, with Python 3.11 or newer:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
.venv/bin/python -m unittest discover -s . -p test_plots.py -v
```

An individual file also runs directly, from any working directory:

```sh
.venv/bin/python data/plot_corr_cov_files/fuel_5606/duct_type_bare.py
.venv/bin/python data/plot_corr_cov_files/fuel_5606/corr_cov.py
```

Each file starts with straightforward pandas preparation (including nominal-setting assignment): read the Excel sheet, clean/convert measurements, then select rows using boolean conditions such as `(df["fuel"] == FUEL) & (df["duct_config"] == DUCT_CONFIG)`. Matching is done once next. The bottom of each file contains separately labelled `# %% GRAPH:` plotting blocks, one per output PNG. The matrix files calculate `.corr()` and `.cov()` at the top and draw their two figures below. Shared nominal assignment and grouping and metadata writing are in `plot_common.py`.

Missing or `not stated` configurations are never interpreted as bare ducts. True repeated trials are retained. Invalid/missing measurements, nonpositive absolute pressures, negative velocities and unknown ignition labels are excluded and their row IDs reported.

## One standalone function per figure

There are **14 individually named plotting functions**, one per output PNG, listed in [plotting_functions.md](plotting_functions.md). Panels now use report-guided nominal groups. Each figure contains its own explicit subplot, scatter, line, annotation and save commands. There are no `for`/`while` loops or comprehensions inside these plotting functions. The per-file `main()` functions and `run_all.py` call them explicitly. Data cleaning, grouping and metadata writing still use loops where needed; they do not draw graphs.

For example, `plot_5606_bare_air_temperature_01()` in `data/plot_corr_cov_files/fuel_5606/duct_type_bare.py` draws only that one figure. It takes no arguments and uses the prepared DataFrames above it. Importing the file prepares the data once but does not draw anything; calling the function returns its saved image path. To run only that function from `new_start`:

```sh
.venv/bin/python -c "from data.plot_corr_cov_files.fuel_5606.duct_type_bare import plot_5606_bare_air_temperature_01; plot_5606_bare_air_temperature_01()"
```

The explicit figure layout matches the current workbook. If a changed workbook adds/removes panels or line conditions, a layout check raises a clear error so the corresponding standalone function can be updated. It never silently omits extra panels. `data/output/json/figure_functions.json` records the one-to-one mapping between function, source file and PNG. No figure source generator is required or included in the project.

## Directory roles

```text
new_start/simple duct/
├── readme.md
├── requirements.txt
├── run_all.py
├── test_plots.py
├── reconstruct_nominals.py
├── nominal_settings_readme.md
├── plotting_functions.md
├── report_protocol.md
└── data/
    ├── input/
    │   └── App_A.xlsx
    ├── plot_corr_cov_files/
    │   ├── plot_common.py
    │   ├── nominal_settings.py
    │   ├── fuel_5606/
    │   │   ├── duct_type_bare.py
    │   │   ├── duct_type_w_clamp.py
    │   │   ├── duct_type_w_clamp_v.py
    │   │   └── corr_cov.py
    │   └── fuel_JP-4/          # same four Python files
    └── output/
        ├── json/             # all JSON, including manifests and the figure index
        │   ├── figure_functions.json
        │   ├── nominal_settings/  # full annotated trials, rules and summary
        │   ├── fuel_5606/    # mirrors configuration / pooled_matrices directories
        │   └── fuel_JP-4/
        ├── fuel_5606/
        │   ├── duct_config_bare/
        │   ├── duct_config_with_clamp/
        │   ├── duct_config_with_clamp_vertical/
        │   └── pooled_matrices/
        └── fuel_JP-4/        # same output directories
```

The configuration layer in the **code** tree is now Python files. Output configuration directories remain directories, to hold the figures and their supporting JSON records. Re-running replaces only files recorded in a generated-file manifest, preserving unrelated user files.

## Nominal grouping

The current workflow reconstructs nominal target settings from the report, replacing both measured-value tolerance bins and the exploratory kNN method. See [nominal_settings_readme.md](nominal_settings_readme.md) for the full column definitions, target rules, provisional assignments and connected-curve interpretation.

For simple-duct trials, velocity targets are 1,2,4,6,8 ft/s, air temperature is 120°F, pressure is 14.4 psia, and injection is 8 ml/s for 5 s. Surface temperature remains measured when selecting minima. Unknown absolute surface/fluid-temperature targets are explicitly unavailable. High-realism assignments remain provisional and are not silently used as verified conditions.

All points in the ignition figures use nominal y coordinates, while measured velocities are retained in the exported DataFrames. Curves connect measured minimum ignition temperatures at the same nominal held conditions. Pooled matrices continue to describe measured variables.

## Outputs and inspection

Each existing `pressure_01.png` and `air_temperature_01.png` is now one combined comparison grid for its fuel/duct configuration. **Columns represent available nominal pressures; rows separate heating methods and other exact held conditions.** Every cell includes all available nominal velocities on y, with measured surface temperature on x. All cells share the same limits and velocity ticks. Air-temperature curves are labelled in each cell; pressure PNGs use blue shades by pressure column, and air-temperature PNGs use red shades by temperature curve. Filenames, function names and the separate plotting-code blocks are retained.

The current simple-duct selections have only 14.4 psia, so the current images contain one pressure column. They do not borrow provisional high-realism trials or invent missing pressures. Layout preparation supports additional pressure columns, but the explicit plotting blocks must be extended when verified new conditions are introduced; a guard prevents silent omission. `comparison_layout.json` records the pressure columns, row conditions, source row IDs and shared limits under `data/output/json/`.

Each nonempty configuration figure directory contains:

- `air_temperature_01.png` and, if needed, additional numbered pages.
- `pressure_01.png` and additional pages: the retained observations at matching air temperatures, even when pressure is effectively constant.
- `readme.md`: interpretation and explicit **no matching data** explanations for void comparisons.

The complete annotated DataFrame, assignment rules and summary are in `data/output/json/nominal_settings/`. Each groups JSON also exports curve knots and piecewise-linear segments.

All JSON output is under **`data/output/json/`**, mirroring the fuel/configuration tree. For example, bare-5606 figure data are in `data/output/json/fuel_5606/duct_config_bare/`. These include `air_temperature_groups.json`, `pressure_groups.json`, `filtered_trials.json`, `summary.json` and `generated_files.json`. They preserve group ranges, source row IDs, fire/no-fire counts, boundary observations and the generated-file manifest. No JSON is written alongside the PNG figures.

`pooled_matrices/` contains `correlation.png`, `covariance.png` and a README. Its `matrices.json` and manifest are under `data/output/json/fuel_<fuel>/pooled_matrices/`. These matrices pool **all valid trials for the fuel**, including unspecified duct configurations, restricted to simple-duct tests. They are not averages of separate matrices. The four variables are surface temperature, air velocity, air temperature and pressure. Pearson correlation is dimensionless; covariance uses the products of the displayed SI units and an n−1 denominator. These associations can reflect experimental design and mixtures of configurations.

## Initial workbook results

| Fuel | Bare | With clamp | Vertical clamp | Pooled matrix trials |
|---|---:|---:|---:|---:|
| 5606 | 64 | 76 | 16 | 156 |
| JP-4 | 16 | 48 | 0 | 93 |

No invalid measurements were excluded from the six requested configuration selections. All 220 trials in the five nonempty selections have eligible nominal assignments. Pressure and air temperature each have only one planned level in the simple-duct programme. The apparent extra curves produced by measured drift have been removed. 5606 vertical-clamp and JP-4 bare have no observed ignitions; JP-4 vertical-clamp has no matching trials. Their READMEs explain these gaps.

The full annotated DataFrame has 1,861 rows: 249 simple-duct rows use documented programme targets and inferred nearest velocity targets; the other 1,612 have provisional high-realism candidates requiring series review. See [nominal_settings_readme.md](nominal_settings_readme.md).

The original `data/input/readme.md`, fuel-level READMEs and generated per-output READMEs describe their respective directories. The earlier projects outside `new_start` have not been changed by this analysis.

## Phase separation
Moved intact from the previous `new_start` location. The input remains the complete original workbook. Configuration plots select simple-duct trials; pooled matrices now also explicitly select `test_article == "simple duct"` to avoid mixing apparatuses. Nominal audit exports retain both phases for provenance. The sibling `../high realism` workflow handles the other apparatus separately.
