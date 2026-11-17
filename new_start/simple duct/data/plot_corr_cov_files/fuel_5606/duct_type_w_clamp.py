"""5606, with clamp: pandas preparation first; one drawing block per graph below."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import (DATA, INPUT_WORKBOOK, AIR_TEMP, PRESSURE, clean_trials,
                         build_panels, prepare_plot_data, require_layout,
                         run_configuration, prepare_matrices, prepare_comparison_grid)

# %% 1. Read the workbook and select this fuel and duct configuration.
FUEL = '5606'
DUCT_CONFIG = 'with clamp'
OUTPUT = DATA / "output" / f"fuel_{FUEL}" / 'duct_config_with_clamp'

df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
df, invalid_rows = clean_trials(df)  # Validate measurements and add SI columns.
data = df.loc[(df["fuel"] == FUEL) & (df["duct_config"] == DUCT_CONFIG)].copy()
rejected = invalid_rows.loc[
    (invalid_rows["fuel"] == FUEL) & (invalid_rows["duct_config"] == DUCT_CONFIG)
].copy()

# %% 2. Prepare matching groups once. No graphs are drawn in this section.
# Group by report-guided nominal settings. clean_trials adds the nominal columns without changing measured values.
# One combined image: nominal-pressure columns, heating/held-condition rows.
pressure_grid = prepare_comparison_grid(data, PRESSURE, plt.get_cmap("Blues"))
air_temperature_grid = prepare_comparison_grid(data, AIR_TEMP, plt.get_cmap("Reds"))
pressure_panels = pressure_grid["panels"]
air_temperature_panels = air_temperature_grid["panels"]
require_layout(air_temperature_panels, (1, 1))
if (pressure_grid["nrows"], pressure_grid["ncols"]) != (2, 1):
    raise ValueError("Comparison grid changed; extend the explicit plot blocks for the new rows/pressure columns.")


# %% GRAPH: pressure_01.png
def plot_5606_w_clamp_pressure_01():
    """Draw just pressure_01.png using the prepared data above."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 10.6), sharex=True, sharey=True, squeeze=False)

    # Subplot 1.
    ax = axes.flat[0]
    panel = pressure_grid["cells"][(0, 0)]

    # Condition 1: fire markers, no-fire markers, then observed boundary.
    line = panel["lines"][0]
    fires, no_fires, boundary = line["fires"], line["no_fires"], line["boundary"]
    ax.scatter(fires["surface_temp_c"], fires["plot_velocity_m_s"], color=line["colour"], marker=".", s=18, alpha=0.4)
    ax.scatter(no_fires["surface_temp_c"], no_fires["plot_velocity_m_s"], color=line["colour"], marker="x", s=24, alpha=0.4)
    ax.plot(boundary["surface_temp_c"], boundary["plot_velocity_m_s"], color=line["colour"],
            marker=line["marker"], linestyle=line["linestyle"], markersize=line["markersize"], markerfacecolor="none", markeredgewidth=1.7, linewidth=2.2, zorder=4, label=line["label"])

    ax.set_title(panel["title"] + ("\n" + panel["note"] if panel["note"] else ""), fontsize=10)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Nominal air velocity (m/s)")
    ax.grid(alpha=0.2)
    ax.set_xlim(pressure_grid["x_limits"])
    ax.set_ylim(pressure_grid["y_limits"])
    ax.set_yticks(pressure_grid["velocity_ticks_m_s"], pressure_grid["velocity_tick_labels"])
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.legend(title='Nominal air temperature', fontsize=8)

    # Subplot 2.
    ax = axes.flat[1]
    panel = pressure_grid["cells"][(1, 0)]

    # Condition 1: fire markers, no-fire markers, then observed boundary.
    line = panel["lines"][0]
    fires, no_fires, boundary = line["fires"], line["no_fires"], line["boundary"]
    ax.scatter(fires["surface_temp_c"], fires["plot_velocity_m_s"], color=line["colour"], marker=".", s=18, alpha=0.4)
    ax.scatter(no_fires["surface_temp_c"], no_fires["plot_velocity_m_s"], color=line["colour"], marker="x", s=24, alpha=0.4)
    ax.plot(boundary["surface_temp_c"], boundary["plot_velocity_m_s"], color=line["colour"],
            marker=line["marker"], linestyle=line["linestyle"], markersize=line["markersize"], markerfacecolor="none", markeredgewidth=1.7, linewidth=2.2, zorder=4, label=line["label"])

    ax.set_title(panel["title"] + ("\n" + panel["note"] if panel["note"] else ""), fontsize=10)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Nominal air velocity (m/s)")
    ax.grid(alpha=0.2)
    ax.set_xlim(pressure_grid["x_limits"])
    ax.set_ylim(pressure_grid["y_limits"])
    ax.set_yticks(pressure_grid["velocity_ticks_m_s"], pressure_grid["velocity_tick_labels"])
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.legend(title='Nominal air temperature', fontsize=8)

    fig.suptitle(f"{FUEL} · {DUCT_CONFIG}\nPressure conditions: velocity-response curves\nColumns: nominal pressure · Rows: heating / held conditions", fontsize=12)
    fig.text(0.5, 0.025, "Dots: fire   ×: no fire   Hollow circles: minimum ignition\nLines connect minima across nominal velocities; shared scales in every panel", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'pressure_01.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# %% GRAPH: air_temperature_01.png
def plot_5606_w_clamp_air_temperature_01():
    """Draw just air_temperature_01.png using the prepared data above."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 10.6), sharex=True, sharey=True, squeeze=False)

    # Subplot 1.
    ax = axes.flat[0]
    panel = air_temperature_grid["cells"][(0, 0)]

    # Condition 1: fire markers, no-fire markers, then observed boundary.
    line = panel["lines"][0]
    fires, no_fires, boundary = line["fires"], line["no_fires"], line["boundary"]
    ax.scatter(fires["surface_temp_c"], fires["plot_velocity_m_s"], color=line["colour"], marker=".", s=18, alpha=0.4)
    ax.scatter(no_fires["surface_temp_c"], no_fires["plot_velocity_m_s"], color=line["colour"], marker="x", s=24, alpha=0.4)
    ax.plot(boundary["surface_temp_c"], boundary["plot_velocity_m_s"], color=line["colour"],
            marker=line["marker"], linestyle=line["linestyle"], markersize=line["markersize"], markerfacecolor="none", markeredgewidth=1.7, linewidth=2.2, zorder=4, label=line["label"])

    ax.set_title(panel["title"] + ("\n" + panel["note"] if panel["note"] else ""), fontsize=10)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Nominal air velocity (m/s)")
    ax.grid(alpha=0.2)
    ax.set_xlim(air_temperature_grid["x_limits"])
    ax.set_ylim(air_temperature_grid["y_limits"])
    ax.set_yticks(air_temperature_grid["velocity_ticks_m_s"], air_temperature_grid["velocity_tick_labels"])
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.legend(title='Nominal air temperature', fontsize=8)

    # Subplot 2.
    ax = axes.flat[1]
    panel = air_temperature_grid["cells"][(1, 0)]

    # Condition 1: fire markers, no-fire markers, then observed boundary.
    line = panel["lines"][0]
    fires, no_fires, boundary = line["fires"], line["no_fires"], line["boundary"]
    ax.scatter(fires["surface_temp_c"], fires["plot_velocity_m_s"], color=line["colour"], marker=".", s=18, alpha=0.4)
    ax.scatter(no_fires["surface_temp_c"], no_fires["plot_velocity_m_s"], color=line["colour"], marker="x", s=24, alpha=0.4)
    ax.plot(boundary["surface_temp_c"], boundary["plot_velocity_m_s"], color=line["colour"],
            marker=line["marker"], linestyle=line["linestyle"], markersize=line["markersize"], markerfacecolor="none", markeredgewidth=1.7, linewidth=2.2, zorder=4, label=line["label"])

    ax.set_title(panel["title"] + ("\n" + panel["note"] if panel["note"] else ""), fontsize=10)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Nominal air velocity (m/s)")
    ax.grid(alpha=0.2)
    ax.set_xlim(air_temperature_grid["x_limits"])
    ax.set_ylim(air_temperature_grid["y_limits"])
    ax.set_yticks(air_temperature_grid["velocity_ticks_m_s"], air_temperature_grid["velocity_tick_labels"])
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.legend(title='Nominal air temperature', fontsize=8)

    fig.suptitle(f"{FUEL} · {DUCT_CONFIG}\nAir-temperature curves at each nominal pressure\nColumns: nominal pressure · Rows: heating / held conditions", fontsize=12)
    fig.text(0.5, 0.025, "Dots: fire   ×: no fire   Hollow circles: minimum ignition\nLines connect minima across nominal velocities; shared scales in every panel", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'air_temperature_01.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# %% Run the blocks explicitly and write the supporting JSON data.
def main():
    summary = run_configuration(data, rejected, FUEL, DUCT_CONFIG, ['pressure_01.png', 'air_temperature_01.png'])
    plot_5606_w_clamp_pressure_01()
    plot_5606_w_clamp_air_temperature_01()
    return summary


if __name__ == "__main__":
    main()
