"""5606 drip not_applicable: pandas first; one explicit plotting function per PNG."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plot_common import (DATA, INPUT_WORKBOOK, JSON_OUTPUT, clean_trials, prepare_panels,
                         check_layout, export_selection, save_json, prepare_temperature_bubbles)

# %% 1. Read and clean with pandas, then select this apparatus/fuel/release/direction.
FUEL = '5606'
METHOD = 'drip'
DIRECTION = 'not_applicable'
OUTPUT = DATA / "output" / 'fuel_5606/release_method_drip/spray_direction_not_applicable'
df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
df, invalid_rows = clean_trials(df)  # Only high-realism rows; measured columns preserved.
data = df.loc[(df["fuel"] == FUEL) & (df["release_method"] == METHOD) & (df["direction_group"] == DIRECTION)].copy()
rejected = invalid_rows.loc[(invalid_rows["fuel"] == FUEL) & (invalid_rows["release_method"] == METHOD)].copy()
# %% 2. Prepare all DataFrames and groups before any plotting commands.
panels = prepare_panels(data, combined=False)
review = data.loc[~data["candidate_group_eligible"]].copy()
bubble_figures = prepare_temperature_bubbles(data)
# Guard against silently omitting newly added conditions from explicit plot blocks.
check_layout(panels, '80a829518ef7309dccc7d49dfd0de1c89ba34ff6151721d69465745e87a96c1e')
X_LIMITS = (float(318.7888888888889), float(725.1))
Y_LIMITS = (0.0, float(2.6841200000000005))




# %% GRAPH: bubble_air_temperature_120F.png
def plot_5606_drip_not_applicable_bubble_120F():
    """Bubble outcomes at just 120°F; each populated panel is explicit."""
    if not bubble_figures[0]["panels"]:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.200000000000001), sharex=True, sharey=True, squeeze=False)

    # Panel 1: a single air temperature, pressure, direction and held context.
    ax = axes.flat[0]
    panel = bubble_figures[0]["panels"][0]
    fires = panel["fire_bubbles"]
    no_fires = panel["no_fire_bubbles"]
    minimum_bubbles = panel["minimum_bubbles"]
    minima = panel["lines"][0]["minima"]
    ax.scatter(fires["surface_temp_c"], fires["nominal_velocity_m_s"], s=65*fires["n_fire"], color="#CC3311", alpha=.7, edgecolors="#882211", linewidths=.5, label="Ignition")
    ax.scatter(no_fires["surface_temp_c"], no_fires["nominal_velocity_m_s"], s=65*no_fires["n_no_fire"], color="#0077BB", marker="x", linewidths=1.5, label="No ignition")
    ax.plot(minima["surface_temp_c"], minima["nominal_velocity_m_s"], color="black", linewidth=1.8, label="Observed minimum-ignition curve")
    ax.scatter(minimum_bubbles["surface_temp_c"], minimum_bubbles["nominal_velocity_m_s"], s=65*minimum_bubbles["n_fire"], facecolors="none", edgecolors="black", linewidths=1.8, zorder=4)
    ax.set_title(panel["title"], fontsize=8)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Candidate nominal air velocity (m/s)")
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(Y_LIMITS)
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)

    # Panel 2: a single air temperature, pressure, direction and held context.
    ax = axes.flat[1]
    panel = bubble_figures[0]["panels"][1]
    fires = panel["fire_bubbles"]
    no_fires = panel["no_fire_bubbles"]
    minimum_bubbles = panel["minimum_bubbles"]
    minima = panel["lines"][0]["minima"]
    ax.scatter(fires["surface_temp_c"], fires["nominal_velocity_m_s"], s=65*fires["n_fire"], color="#CC3311", alpha=.7, edgecolors="#882211", linewidths=.5, label="Ignition")
    ax.scatter(no_fires["surface_temp_c"], no_fires["nominal_velocity_m_s"], s=65*no_fires["n_no_fire"], color="#0077BB", marker="x", linewidths=1.5, label="No ignition")
    ax.plot(minima["surface_temp_c"], minima["nominal_velocity_m_s"], color="black", linewidth=1.8, label="Observed minimum-ignition curve")
    ax.scatter(minimum_bubbles["surface_temp_c"], minimum_bubbles["nominal_velocity_m_s"], s=65*minimum_bubbles["n_fire"], facecolors="none", edgecolors="black", linewidths=1.8, zorder=4)
    ax.set_title(panel["title"], fontsize=8)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Candidate nominal air velocity (m/s)")
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(Y_LIMITS)
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)

    # Panel 3: a single air temperature, pressure, direction and held context.
    ax = axes.flat[2]
    panel = bubble_figures[0]["panels"][2]
    fires = panel["fire_bubbles"]
    no_fires = panel["no_fire_bubbles"]
    minimum_bubbles = panel["minimum_bubbles"]
    minima = panel["lines"][0]["minima"]
    ax.scatter(fires["surface_temp_c"], fires["nominal_velocity_m_s"], s=65*fires["n_fire"], color="#CC3311", alpha=.7, edgecolors="#882211", linewidths=.5, label="Ignition")
    ax.scatter(no_fires["surface_temp_c"], no_fires["nominal_velocity_m_s"], s=65*no_fires["n_no_fire"], color="#0077BB", marker="x", linewidths=1.5, label="No ignition")
    ax.plot(minima["surface_temp_c"], minima["nominal_velocity_m_s"], color="black", linewidth=1.8, label="Observed minimum-ignition curve")
    ax.scatter(minimum_bubbles["surface_temp_c"], minimum_bubbles["nominal_velocity_m_s"], s=65*minimum_bubbles["n_fire"], facecolors="none", edgecolors="black", linewidths=1.8, zorder=4)
    ax.set_title(panel["title"], fontsize=8)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Candidate nominal air velocity (m/s)")
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(Y_LIMITS)
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)

    # Panel 4: a single air temperature, pressure, direction and held context.
    ax = axes.flat[3]
    panel = bubble_figures[0]["panels"][3]
    fires = panel["fire_bubbles"]
    no_fires = panel["no_fire_bubbles"]
    minimum_bubbles = panel["minimum_bubbles"]
    minima = panel["lines"][0]["minima"]
    ax.scatter(fires["surface_temp_c"], fires["nominal_velocity_m_s"], s=65*fires["n_fire"], color="#CC3311", alpha=.7, edgecolors="#882211", linewidths=.5, label="Ignition")
    ax.scatter(no_fires["surface_temp_c"], no_fires["nominal_velocity_m_s"], s=65*no_fires["n_no_fire"], color="#0077BB", marker="x", linewidths=1.5, label="No ignition")
    ax.plot(minima["surface_temp_c"], minima["nominal_velocity_m_s"], color="black", linewidth=1.8, label="Observed minimum-ignition curve")
    ax.scatter(minimum_bubbles["surface_temp_c"], minimum_bubbles["nominal_velocity_m_s"], s=65*minimum_bubbles["n_fire"], facecolors="none", edgecolors="black", linewidths=1.8, zorder=4)
    ax.set_title(panel["title"], fontsize=8)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Candidate nominal air velocity (m/s)")
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(Y_LIMITS)
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)

    # Panel 5: a single air temperature, pressure, direction and held context.
    ax = axes.flat[4]
    panel = bubble_figures[0]["panels"][4]
    fires = panel["fire_bubbles"]
    no_fires = panel["no_fire_bubbles"]
    minimum_bubbles = panel["minimum_bubbles"]
    minima = panel["lines"][0]["minima"]
    ax.scatter(fires["surface_temp_c"], fires["nominal_velocity_m_s"], s=65*fires["n_fire"], color="#CC3311", alpha=.7, edgecolors="#882211", linewidths=.5, label="Ignition")
    ax.scatter(no_fires["surface_temp_c"], no_fires["nominal_velocity_m_s"], s=65*no_fires["n_no_fire"], color="#0077BB", marker="x", linewidths=1.5, label="No ignition")
    ax.plot(minima["surface_temp_c"], minima["nominal_velocity_m_s"], color="black", linewidth=1.8, label="Observed minimum-ignition curve")
    ax.scatter(minimum_bubbles["surface_temp_c"], minimum_bubbles["nominal_velocity_m_s"], s=65*minimum_bubbles["n_fire"], facecolors="none", edgecolors="black", linewidths=1.8, zorder=4)
    ax.set_title(panel["title"], fontsize=8)
    ax.set_xlabel("Hot surface temperature (°C)")
    ax.set_ylabel("Candidate nominal air velocity (m/s)")
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(Y_LIMITS)
    ax.tick_params(labelbottom=True, labelleft=True)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
    fig.delaxes(axes.flat[5])
    fig.suptitle('5606 · drip · not_applicable | nominal air temperature 120 °F (48.9 °C)' + "\nPROVISIONAL nominal groups; tested observations only", fontsize=12, y=0.9869565217391304)
    fig.text(.5, 0.01847826086956522, "Symbol area ∝ trial count at each exact coordinate; circle = fire, × = no fire\nHollow circles/black lines = observed minima. Mixed outcomes overlap; blank areas are untested, not safe zones.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.08695652173913043, 1, 0.907608695652174), h_pad=2.5)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'bubble_air_temperature_120F.png'
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


# %% Export the audit data, then run each figure explicitly.
def main():
    export_selection(data, rejected, panels, OUTPUT, ['bubble_air_temperature_120F.png'])
    plot_5606_drip_not_applicable_bubble_120F()


if __name__ == "__main__":
    main()
