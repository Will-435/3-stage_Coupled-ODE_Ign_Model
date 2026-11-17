"""5606 stream not_applicable: pandas first; one explicit plotting function per PNG."""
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
METHOD = 'stream'
DIRECTION = 'not_applicable'
OUTPUT = DATA / "output" / 'fuel_5606/release_method_stream/spray_direction_not_applicable'
df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
df, invalid_rows = clean_trials(df)  # Only high-realism rows; measured columns preserved.
data = df.loc[(df["fuel"] == FUEL) & (df["release_method"] == METHOD) & (df["direction_group"] == DIRECTION)].copy()
rejected = invalid_rows.loc[(invalid_rows["fuel"] == FUEL) & (invalid_rows["release_method"] == METHOD)].copy()
# %% 2. Prepare all DataFrames and groups before any plotting commands.
panels = prepare_panels(data, combined=False)
review = data.loc[~data["candidate_group_eligible"]].copy()
bubble_figures = prepare_temperature_bubbles(data)
# Guard against silently omitting newly added conditions from explicit plot blocks.
check_layout(panels, '5c71425459fe83ff6b0d83f5ab46969f72cf3ef0f619ac702b6082121768e8b9')
X_LIMITS = (float(261.81111111111113), float(746.5222222222222))
Y_LIMITS = (0.0, float(3.9978080000000005))




# %% GRAPH: bubble_air_temperature_120F.png
def plot_5606_stream_not_applicable_bubble_120F():
    """Bubble outcomes at just 120°F; each populated panel is explicit."""
    if not bubble_figures[0]["panels"]:
        return None
    fig, axes = plt.subplots(4, 3, figsize=(18.0, 16.6), sharex=True, sharey=True, squeeze=False)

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

    # Panel 6: a single air temperature, pressure, direction and held context.
    ax = axes.flat[5]
    panel = bubble_figures[0]["panels"][5]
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

    # Panel 7: a single air temperature, pressure, direction and held context.
    ax = axes.flat[6]
    panel = bubble_figures[0]["panels"][6]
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

    # Panel 8: a single air temperature, pressure, direction and held context.
    ax = axes.flat[7]
    panel = bubble_figures[0]["panels"][7]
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

    # Panel 9: a single air temperature, pressure, direction and held context.
    ax = axes.flat[8]
    panel = bubble_figures[0]["panels"][8]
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

    # Panel 10: a single air temperature, pressure, direction and held context.
    ax = axes.flat[9]
    panel = bubble_figures[0]["panels"][9]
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

    # Panel 11: a single air temperature, pressure, direction and held context.
    ax = axes.flat[10]
    panel = bubble_figures[0]["panels"][10]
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

    # Panel 12: a single air temperature, pressure, direction and held context.
    ax = axes.flat[11]
    panel = bubble_figures[0]["panels"][11]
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
    fig.suptitle('5606 · stream · not_applicable | nominal air temperature 120 °F (48.9 °C)' + "\nPROVISIONAL nominal groups; tested observations only", fontsize=12, y=0.9927710843373494)
    fig.text(.5, 0.010240963855421687, "Symbol area ∝ trial count at each exact coordinate; circle = fire, × = no fire\nHollow circles/black lines = observed minima. Mixed outcomes overlap; blank areas are untested, not safe zones.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.048192771084337345, 1, 0.9487951807228916), h_pad=2.5)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'bubble_air_temperature_120F.png'
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


# %% GRAPH: bubble_air_temperature_300F.png
def plot_5606_stream_not_applicable_bubble_300F():
    """Bubble outcomes at just 300°F; each populated panel is explicit."""
    if not bubble_figures[1]["panels"]:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.5), sharex=True, sharey=True, squeeze=False)

    # Panel 1: a single air temperature, pressure, direction and held context.
    ax = axes.flat[0]
    panel = bubble_figures[1]["panels"][0]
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
    panel = bubble_figures[1]["panels"][1]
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
    fig.suptitle('5606 · stream · not_applicable | nominal air temperature 300 °F (148.9 °C)' + "\nPROVISIONAL nominal groups; tested observations only", fontsize=12, y=0.9781818181818182)
    fig.text(.5, 0.03090909090909091, "Symbol area ∝ trial count at each exact coordinate; circle = fire, × = no fire\nHollow circles/black lines = observed minima. Mixed outcomes overlap; blank areas are untested, not safe zones.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.14545454545454548, 1, 0.8454545454545455), h_pad=2.5)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'bubble_air_temperature_300F.png'
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


# %% GRAPH: bubble_air_temperature_600F.png
def plot_5606_stream_not_applicable_bubble_600F():
    """Bubble outcomes at just 600°F; each populated panel is explicit."""
    if not bubble_figures[2]["panels"]:
        return None
    fig, axes = plt.subplots(1, 1, figsize=(6.0, 5.5), sharex=True, sharey=True, squeeze=False)

    # Panel 1: a single air temperature, pressure, direction and held context.
    ax = axes.flat[0]
    panel = bubble_figures[2]["panels"][0]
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
    fig.suptitle('5606 · stream · not_applicable | nominal air temperature 600 °F (315.6 °C)' + "\nPROVISIONAL nominal groups; tested observations only", fontsize=12, y=0.9781818181818182)
    fig.text(.5, 0.03090909090909091, "Symbol area ∝ trial count at each exact coordinate; circle = fire, × = no fire\nHollow circles/black lines = observed minima. Mixed outcomes overlap; blank areas are untested, not safe zones.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.14545454545454548, 1, 0.8454545454545455), h_pad=2.5)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'bubble_air_temperature_600F.png'
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


# %% Export the audit data, then run each figure explicitly.
def main():
    export_selection(data, rejected, panels, OUTPUT, ['bubble_air_temperature_120F.png', 'bubble_air_temperature_300F.png', 'bubble_air_temperature_600F.png'])
    plot_5606_stream_not_applicable_bubble_120F()
    plot_5606_stream_not_applicable_bubble_300F()
    plot_5606_stream_not_applicable_bubble_600F()


if __name__ == "__main__":
    main()
