# Separate nominal-group plotting blocks

Every file starts with pandas preparation, including nominal columns, and ends with a separate loop-free plotting block per PNG. There are 14 figures. Hollow circles connect measured minimum ignition temperatures at nominal airflow settings, keeping heating and other held conditions separate. Both raw and minimum points use nominal velocity on y; actual velocities remain in the data. Pressure and temperature each have one nominal treatment level in this simple-duct subset. Pooled matrices still describe measured variables.

| Function | Python file | Figure |
|---|---|---|
| `plot_5606_bare_pressure_01()` | [fuel_5606/duct_type_bare.py](data/plot_corr_cov_files/fuel_5606/duct_type_bare.py) | [pressure_01.png](data/output/fuel_5606/duct_config_bare/pressure_01.png) |
| `plot_5606_bare_air_temperature_01()` | [fuel_5606/duct_type_bare.py](data/plot_corr_cov_files/fuel_5606/duct_type_bare.py) | [air_temperature_01.png](data/output/fuel_5606/duct_config_bare/air_temperature_01.png) |
| `plot_5606_w_clamp_pressure_01()` | [fuel_5606/duct_type_w_clamp.py](data/plot_corr_cov_files/fuel_5606/duct_type_w_clamp.py) | [pressure_01.png](data/output/fuel_5606/duct_config_with_clamp/pressure_01.png) |
| `plot_5606_w_clamp_air_temperature_01()` | [fuel_5606/duct_type_w_clamp.py](data/plot_corr_cov_files/fuel_5606/duct_type_w_clamp.py) | [air_temperature_01.png](data/output/fuel_5606/duct_config_with_clamp/air_temperature_01.png) |
| `plot_5606_w_clamp_v_pressure_01()` | [fuel_5606/duct_type_w_clamp_v.py](data/plot_corr_cov_files/fuel_5606/duct_type_w_clamp_v.py) | [pressure_01.png](data/output/fuel_5606/duct_config_with_clamp_vertical/pressure_01.png) |
| `plot_5606_w_clamp_v_air_temperature_01()` | [fuel_5606/duct_type_w_clamp_v.py](data/plot_corr_cov_files/fuel_5606/duct_type_w_clamp_v.py) | [air_temperature_01.png](data/output/fuel_5606/duct_config_with_clamp_vertical/air_temperature_01.png) |
| `plot_5606_pooled_correlation()` | [fuel_5606/corr_cov.py](data/plot_corr_cov_files/fuel_5606/corr_cov.py) | [correlation.png](data/output/fuel_5606/pooled_matrices/correlation.png) |
| `plot_5606_pooled_covariance()` | [fuel_5606/corr_cov.py](data/plot_corr_cov_files/fuel_5606/corr_cov.py) | [covariance.png](data/output/fuel_5606/pooled_matrices/covariance.png) |
| `plot_JP_4_bare_pressure_01()` | [fuel_JP-4/duct_type_bare.py](data/plot_corr_cov_files/fuel_JP-4/duct_type_bare.py) | [pressure_01.png](data/output/fuel_JP-4/duct_config_bare/pressure_01.png) |
| `plot_JP_4_bare_air_temperature_01()` | [fuel_JP-4/duct_type_bare.py](data/plot_corr_cov_files/fuel_JP-4/duct_type_bare.py) | [air_temperature_01.png](data/output/fuel_JP-4/duct_config_bare/air_temperature_01.png) |
| `plot_JP_4_w_clamp_pressure_01()` | [fuel_JP-4/duct_type_w_clamp.py](data/plot_corr_cov_files/fuel_JP-4/duct_type_w_clamp.py) | [pressure_01.png](data/output/fuel_JP-4/duct_config_with_clamp/pressure_01.png) |
| `plot_JP_4_w_clamp_air_temperature_01()` | [fuel_JP-4/duct_type_w_clamp.py](data/plot_corr_cov_files/fuel_JP-4/duct_type_w_clamp.py) | [air_temperature_01.png](data/output/fuel_JP-4/duct_config_with_clamp/air_temperature_01.png) |
| `plot_JP_4_pooled_correlation()` | [fuel_JP-4/corr_cov.py](data/plot_corr_cov_files/fuel_JP-4/corr_cov.py) | [correlation.png](data/output/fuel_JP-4/pooled_matrices/correlation.png) |
| `plot_JP_4_pooled_covariance()` | [fuel_JP-4/corr_cov.py](data/plot_corr_cov_files/fuel_JP-4/corr_cov.py) | [covariance.png](data/output/fuel_JP-4/pooled_matrices/covariance.png) |

JP-4 vertical-clamp has no matching trials and therefore no plotting block. Its script writes a README and empty records.

See [nominal_settings_readme.md](nominal_settings_readme.md) for assignment provenance and the connected curve functions. All JSON is under data/output/json/. If the input layout changes, update the explicit blocks and figure_functions.json.
