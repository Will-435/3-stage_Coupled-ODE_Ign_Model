"""
Figures for parameter_study.py. Reads parameter_study/results.json and writes PNGs next to it.

Run from this folder with the project venv:
    ../../venv/bin/python plot_parameter_study.py [path/to/results.json]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ode3_model as ode3  # noqa: E402
import parameter_study as study  # noqa: E402

# Reference palette (dataviz skill, light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = LinearSegmentedColormap.from_list("better_worse", ["#b8322f", "#e88a87", "#f0efec", "#6da7ec", "#184f95"])

# Earlier held-out Brier scores on the same 78 trials and folds (ODE3/README.md, 25 Nov 2026)
REFERENCES = {"Logistic, four inputs": 0.145, "ODE2": 0.203, "Constant fire rate": 0.231}
NAIVE_200C = 0.654      # fixed 200 deg C rule: flags every JP-4 trial, so its Brier is the no-fire share (51 of 78)
ORDER = ["L_g", "t_res0", "a_res", "k_d", "k_ad_mult", "D_drop", "q", "D_duct"]
LOG_AXIS = {"L_g", "t_res0", "k_d", "k_ad_mult", "D_drop", "D_duct", "t_g0"}
SHORT = {"L_g": "L_g (m)", "t_res0": "t_res0 (s)", "a_res": "a in t_res(U)", "k_d": "k_d (1/s)",
         "k_ad_mult": "k_ad multiplier", "D_drop": "Drop diameter D_d (mm)", "q": "Duct exponent q (D = 4 in)",
         "D_duct": "Duct diameter D (in), q = 2.1", "t_g0": "t_g0 (s)", "b_g": "b in t_g(U)"}
SCALE = {"D_drop": 1e3, "D_duct": 1 / 0.0254}


def style() -> None:
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2.0,
                         "legend.frameon": False})


def log_x(ax) -> None:
    """
    Log x axis with plain number labels at 1, 2 and 5 times each power of ten.
    """
    ax.set_xscale("log")
    low, high = ax.get_xlim()
    ax.xaxis.set_major_locator(LogLocator(base = 10, subs = (1.0,) if high / low > 300 else (1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def x_values(name: str, values):
    return np.asarray(values, dtype = float) * SCALE.get(name, 1.0)


def default_x(name: str, results: dict) -> float | None:
    extras = results["meta"]["extras"]
    if name == "q":
        return 2.1
    default = extras[name]["default"]
    return None if default is None else default * SCALE.get(name, 1.0)


def profiles_figure(results: dict, out: Path) -> None:
    """
    Part B: held-out Brier for each constant moved alone (k_s, k_g, u0, sigma refitted), one panel per constant.
    """
    rows = results["B_profiled"]
    base = results["D_joint"]["D0"]["brier_held"]
    fig, axes = plt.subplots(2, 4, figsize = (12, 5.6), sharey = True)
    for ax, name in zip(axes.flat, ORDER):
        part = sorted((r for r in rows if r["parameter"] == name), key = lambda r: r["value"])
        x = x_values(name, [r["value"] for r in part])
        y = [r["brier_held"] for r in part]
        ax.axhline(base, color = MUTED, linestyle = "--", linewidth = 1.2)
        ax.plot(x, y, color = SERIES[0], marker = "o", markersize = 4.5)
        best = int(np.argmin(y))
        ax.plot(x[best], y[best], marker = "o", markersize = 8, color = SERIES[0], markeredgecolor = SURFACE,
                markeredgewidth = 2)
        ax.annotate(f"{y[best]:.3f}", (x[best], y[best]), textcoords = "offset points", xytext = (0, 8),
                    ha = "center", fontsize = 8, color = INK)
        marker = default_x(name, results)
        if marker is not None:
            ax.axvline(marker, color = INK_2, linestyle = ":", linewidth = 1)
        if name in LOG_AXIS:
            log_x(ax)
        ax.set_title(SHORT[name], loc = "left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Held-out Brier (lower is better)")
    axes.flat[0].annotate("base fit", (axes.flat[0].get_xlim()[0], base), textcoords = "offset points",
                          xytext = (4, 4), fontsize = 8, color = INK_2)
    fig.suptitle("One constant at a time, k_s, k_g, u0 and sigma refitted: held-out Brier (leave one series out)",
                 x = 0.01, ha = "left", fontsize = 11, fontweight = "bold")
    fig.text(0.01, 0.005, "Dashed: base ODE3 fit. Dotted: the constant's default value. Large dot: best grid value.",
             fontsize = 8, color = INK_2)
    fig.tight_layout(rect = (0, 0.02, 1, 0.95))
    fig.savefig(out / "B_one_at_a_time_held_out.png", dpi = 160)
    plt.close(fig)


def loglik_figure(results: dict, out: Path) -> None:
    """
    Parts A and B: in-sample log-likelihood gain over the base fit, frozen (orange) and profiled (blue).
    """
    base = results["D_joint"]["D0"]["loglik"]
    fig, axes = plt.subplots(2, 4, figsize = (12, 5.6), sharey = True)
    for ax, name in zip(axes.flat, ORDER):
        frozen = sorted((r for r in results["A_frozen"] if r["parameter"] == name), key = lambda r: r["value"])
        profiled = sorted((r for r in results["B_profiled"] if r["parameter"] == name), key = lambda r: r["value"])
        ax.axhline(0.0, color = MUTED, linestyle = "--", linewidth = 1.2)
        ax.plot(x_values(name, [r["value"] for r in frozen]), np.maximum([r["loglik"] - base for r in frozen], -15),
                color = SERIES[1], marker = "s", markersize = 4, label = "Frozen (others held at base fit)")
        ax.plot(x_values(name, [r["value"] for r in profiled]), np.maximum([r["loglik"] - base for r in profiled], -15),
                color = SERIES[0], marker = "o", markersize = 4.5, label = "Profiled (k_s, k_g, u0, sigma refitted)")
        marker = default_x(name, results)
        if marker is not None:
            ax.axvline(marker, color = INK_2, linestyle = ":", linewidth = 1)
        if name in LOG_AXIS:
            log_x(ax)
        ax.set_title(SHORT[name], loc = "left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Log-likelihood gain over base")
        ax.set_ylim(-16, 5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = "upper right", ncol = 2, fontsize = 9, bbox_to_anchor = (0.995, 0.995))
    fig.suptitle("One constant at a time: in-sample fit", x = 0.01, ha = "left", fontsize = 11, fontweight = "bold")
    fig.text(0.01, 0.005, "Both curves are floored at -15 for readability (the worst points reach about -230). A gain of 2 per added parameter is what "
             "AIC needs before it prefers the extra parameter.", fontsize = 8, color = INK_2)
    fig.tight_layout(rect = (0, 0.02, 1, 0.93))
    fig.savefig(out / "A_B_one_at_a_time_loglik.png", dpi = 160)
    plt.close(fig)


def pairs_figure(results: dict, out: Path) -> None:
    """
    Part C: two-at-a-time profiled grids (log-likelihood gain over base) and the held-out Brier for (t_res0, a).
    """
    base_ll = results["D_joint"]["D0"]["loglik"]
    base_brier = results["D_joint"]["D0"]["brier_held"]
    rows = results["C_pairs"]
    panels = [("t_res0,a_res", "loglik", "t_res0 (s)", "a in t_res(U)"),
              ("t_res0,a_res", "brier_held", "t_res0 (s)", "a in t_res(U)"),
              ("k_d,t_res0", "loglik", "k_d (1/s)", "t_res0 (s)"),
              ("k_d,k_ad_mult", "loglik", "k_d (1/s)", "k_ad multiplier")]
    fig, axes = plt.subplots(1, 4, figsize = (15, 4.2))
    for ax, (pair, metric, xlabel, ylabel) in zip(axes, panels):
        part = [r for r in rows if r["pair"] == pair and metric in r]
        firsts = sorted({r["first"] for r in part})
        seconds = sorted({r["second"] for r in part})
        grid = np.full((len(seconds), len(firsts)), np.nan)
        for r in part:
            value = r[metric] - base_ll if metric == "loglik" else base_brier - r[metric]
            grid[seconds.index(r["second"]), firsts.index(r["first"])] = value
        limit = np.nanmax(np.abs(grid))
        limit = limit if limit > 0 else 1.0
        if metric == "loglik":       # scales floored so that a gain of 0.01 does not look like a strong blue
            norm_ = TwoSlopeNorm(vcenter = 0.0, vmin = -20.0, vmax = max(np.nanmax(grid), 2.0))
        else:
            norm_ = TwoSlopeNorm(vcenter = 0.0, vmin = -0.1, vmax = max(np.nanmax(grid), 0.02))
        image = ax.imshow(grid, origin = "lower", aspect = "auto", cmap = DIVERGING, norm = norm_)
        best = np.unravel_index(np.nanargmax(grid), grid.shape)
        ax.plot(best[1], best[0], marker = "*", markersize = 12, color = INK, markeredgecolor = SURFACE)
        ax.set_xticks(range(len(firsts)), [f"{v:.3g}" for v in firsts], rotation = 45, fontsize = 7)
        ax.set_yticks(range(len(seconds)), [f"{v:.3g}" for v in seconds], fontsize = 7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(False)
        title = "Log-likelihood gain over base" if metric == "loglik" else "Held-out Brier improvement over base"
        ax.set_title(title, loc = "left", fontsize = 9)
        bar = fig.colorbar(image, ax = ax, fraction = 0.05)
        bar.ax.tick_params(labelsize = 7)
        bar.set_label("log-likelihood gain" if metric == "loglik" else "Brier improvement", fontsize = 7.5)
    fig.suptitle("Two constants at a time (k_s, k_g, u0, sigma refitted at every cell). Blue: better than base, "
                 "red: worse, grey: no change. Star: best cell.", x = 0.01, ha = "left", fontsize = 11, fontweight = "bold")
    fig.tight_layout(rect = (0, 0, 1, 0.92))
    fig.savefig(out / "C_two_at_a_time.png", dpi = 160)
    plt.close(fig)


def joint_figure(results: dict, out: Path) -> None:
    """
    Part D: held-out Brier and change in AIC for the nested joint fits.
    """
    rows = list(results["D_joint"].values())
    labels = [f"{r['key']}  {r['name']}  (k = {r['k']})" for r in rows]
    check = load_optional(out, "check.json")
    if check:
        for key, row in check.items():
            rows.append(row)
            labels.append(f"{key}*  {row['name']}, gate-region starts  (k = {row['k']})")
    refine = load_optional(out, "refine.json")
    if refine:
        row = dict(refine["H4"]["D9"])
        rows.append(row)
        labels.append(f"D9\u2020  restarted from profile points, folds warm-started (optimistic)  (k = {row['k']})")
    floor = load_optional(out, "floor.json")
    if floor:
        for form, name, k in (("log", "Log t_g(U) + film floor", 6), ("hypot", "Base + film floor", 5)):
            block = floor[f"jp4|{form}"]
            held = block["held_out_floor_chosen_per_fold"]
            rows.append({"brier_held": held["brier"], "aic": block["aic_best"], "k": k})
            labels.append(f"I {form}  {name}, floor chosen in each training fold  (k = {k})")
    y = np.arange(len(rows))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize = (14, 0.42 * len(rows) + 1.2), sharey = True,
                                      gridspec_kw = {"width_ratios": [1.3, 1]})
    brier = [r["brier_held"] for r in rows]
    left.barh(y, brier, color = SERIES[0], height = 0.62)
    for yi, value in zip(y, brier):
        left.text(value + 0.003, yi, f"{value:.3f}", va = "center", fontsize = 8, color = INK)
    for (name, value), align in zip(REFERENCES.items(), ("right", "right", "left")):
        left.axvline(value, color = MUTED, linestyle = "--", linewidth = 1)
        shift = -0.002 if align == "right" else 0.002
        left.text(value + shift, len(rows) - 0.25, name, va = "center", ha = align, fontsize = 7.5, color = INK_2)
    left.set_yticks(y, labels, fontsize = 8.5)
    left.set_ylim(-0.6, len(rows) + 0.1)
    left.set_xlabel("Held-out Brier, leave one series out (lower is better)")
    left.set_xlim(0, max(max(brier), max(REFERENCES.values())) * 1.32)
    left.grid(axis = "y", visible = False)
    base_aic = results["D_joint"]["D0"]["aic"]
    delta = [r["aic"] - base_aic for r in rows]
    right.barh(y, delta, color = SERIES[0], height = 0.62)
    right.axvline(0, color = INK_2, linewidth = 1)
    for yi, value in zip(y, delta):
        right.text(value + (0.4 if value >= 0 else -0.4), yi, f"{value:+.1f}", va = "center",
                   ha = "left" if value >= 0 else "right", fontsize = 8, color = INK)
    right.set_ylim(-0.6, len(rows) + 0.1)
    right.set_xlabel("Change in AIC from base (negative is better)")
    right.grid(axis = "y", visible = False)
    span = max(abs(min(delta)), abs(max(delta)), 4.0) * 1.35
    right.set_xlim(-span, span)
    fig.suptitle("Every constant together: nested joint fits on JP-4 streams, location 5 (78 trials)", x = 0.01,
                 ha = "left", fontsize = 11, fontweight = "bold")
    note = (f"Naive fixed 200 \u00b0C rule: Brier {NAIVE_200C:.3f}, off this scale (it misses no fire but flags all "
            "51 no-fire trials).")
    if check:
        note += " * Refitted from a fixed grid of starts where the film gate binds, chosen without the data."
    if refine:
        note += "\n\u2020 Its folds started from the full-data fit, so its held-out score has seen the held-out series."
    fig.text(0.01, 0.005, note, fontsize = 8, color = INK_2)
    fig.tight_layout(rect = (0, 0.045, 1, 0.95))
    fig.savefig(out / "D_joint_fits.png", dpi = 160)
    plt.close(fig)


def load_optional(out: Path, name: str):
    """
    A JSON file from the follow-up scripts, or None if it has not been made.
    """
    path = out / name
    return json.loads(path.read_text()) if path.exists() else None


def threshold_curve(cfg: dict, x, velocities):
    """
    50% MHSIT (deg C) and sigma of a fit (configuration, optimiser vector x) at Table 9 conditions.
    """
    params, scenario, _ = study.decode(x, cfg)
    T_a = np.full_like(velocities, study.T_A_TABLE9)
    p = np.full_like(velocities, study.P_TABLE9)
    kin = ode3.kinetics("JP-4")
    return ode3.threshold(T_a, velocities, p, params, kin, dict(scenario, mode = "stream")) - ode3.ZERO_C_IN_K, params["sigma"]


def mhsit_figure(results: dict, out: Path) -> None:
    """
    MHSIT against velocity at Table 9 conditions for the base fit, the log t_g fit and the best gate fit, with the
    location-5 trials and Table 9.
    """
    rows = results["D_joint"]
    configs = study.joint_configs(results["meta"]["base_theta"])
    chosen = [(configs["D0"], "D0 base", rows["D0"]["x"], SERIES[0]),
              (configs["D8"], "D8 log1p t_g", rows["D8"]["x"], SERIES[1])]
    floor = load_optional(out, "floor.json")
    if floor:
        import parameter_study_floor as floor_study
        block = floor["jp4|log"]
        cfg = floor_study.config("log", "jp4", block["best_floor_C"], results["meta"]["base_theta"])
        chosen.append((cfg, f"D8 + {block['best_floor_C']} \u00b0C floor", block["x"], SERIES[2]))
    frame = pd.read_csv(ode3.TRIALS_DEFAULT)
    fig, ax = plt.subplots(figsize = (10.5, 5.4))
    fires = frame["ignition"] == 1
    ax.scatter(frame.loc[~fires, "air_velocity_m_s"], frame.loc[~fires, "duct_temperature_C"], s = 26,
               facecolors = "none", edgecolors = INK_2, linewidths = 1, label = "Trial, no fire", zorder = 3)
    ax.scatter(frame.loc[fires, "air_velocity_m_s"], frame.loc[fires, "duct_temperature_C"], s = 26, color = INK,
               edgecolors = SURFACE, linewidths = 1, label = "Trial, fire", zorder = 4)
    first = rows["D0"]["derived"]
    ax.scatter(first["velocity_m_s"], first["table9_C"], marker = "s", s = 34, color = MUTED, edgecolors = SURFACE,
               label = "Report Table 9 (summary)", zorder = 4)
    v = np.linspace(0.0, 3.5, 71)
    ends = []
    for cfg, label, x, colour in chosen:
        mhsit, sigma = threshold_curve(cfg, x, v)
        ax.plot(v, mhsit, color = colour, label = f"{label}, 50%")
        ax.plot(v, mhsit - study.Z_5 * sigma, color = colour, linestyle = "--", linewidth = 1.5, label = f"{label}, 5%")
        ends.append([mhsit[-1], label.split()[0] + (" + floor" if "floor" in label else "")])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 7.0)
    for y_end, name in ends:
        ax.annotate(name, (v[-1], y_end), textcoords = "offset points", xytext = (5, 0), va = "center", fontsize = 8.5,
                    color = INK)
    ax.set_xlim(-0.1, 3.8)
    ax.set_xlabel("Air velocity (m/s)")
    ax.set_ylabel("Duct temperature (deg C)")
    ax.set_title("MHSIT against air velocity, JP-4 streams at location 5", loc = "left")
    ax.legend(fontsize = 8, loc = "upper left", bbox_to_anchor = (1.01, 1.0))
    fig.text(0.01, 0.005, "Curves at the Table 9 conditions (120 deg F air, 14.4 psia). The trials span other air "
             "temperatures and pressures, so they are a guide, not an exact overlay.", fontsize = 7.5, color = INK_2)
    fig.tight_layout(rect = (0, 0.03, 1, 1))
    fig.savefig(out / "D_mhsit_vs_velocity.png", dpi = 160)
    plt.close(fig)


def joint_profiles_figure(results: dict, out: Path) -> None:
    """
    Part E: profile of the all-free fit (D6) for each tuned constant, every other parameter refitted.
    """
    rows = results["E_profiles"]
    names = [n for n in ["L_g", "t_res0", "a_res", "k_d", "k_ad_mult", "D_drop"] if any(r["parameter"] == n for r in rows)]
    optimum = results["D_joint"]["D6"]["extras"]
    fig, axes = plt.subplots(2, 3, figsize = (11, 5.6), sharey = True)
    for ax, name in zip(axes.flat, names):
        part = sorted((r for r in rows if r["parameter"] == name), key = lambda r: r["value"])
        x = x_values(name, [r["value"] for r in part] + [optimum[name]])
        y = [float(np.clip(r["delta_neg_log_posterior"], -4.0, 12.0)) for r in part] + [0.0]
        order = np.argsort(x)
        ax.axhline(1.92, color = MUTED, linestyle = "--", linewidth = 1.2)
        ax.plot(x[order], np.array(y)[order], color = SERIES[0], marker = "o", markersize = 4.5)
        ax.plot(x[-1], 0.0, marker = "o", markersize = 8, color = SERIES[0], markeredgecolor = SURFACE, markeredgewidth = 2)
        if name in LOG_AXIS:
            log_x(ax)
        ax.set_ylim(-4.5, 12)
        ax.set_title(SHORT[name], loc = "left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Rise in -log posterior")
    axes.flat[0].annotate("95% limit (1.92)", (axes.flat[0].get_xlim()[0], 1.92), textcoords = "offset points",
                          xytext = (4, 4), fontsize = 8, color = INK_2)
    fig.suptitle("Profile around part D's all-free fit D6 (points below 0 beat it: part D had missed a better fit)", x = 0.01,
                 ha = "left", fontsize = 11, fontweight = "bold")
    fig.text(0.01, 0.005, "A curve that stays under the dashed line across its range means the data cannot pin that "
             "constant down. Large dot: the D6 optimum. Clipped at -4 and 12.", fontsize = 8, color = INK_2)
    fig.tight_layout(rect = (0, 0.02, 1, 0.94))
    fig.savefig(out / "E_joint_profiles.png", dpi = 160)
    plt.close(fig)


def best_profiles_figure(out: Path, key: str = "D9") -> None:
    """
    Profiles around the best optimum of a joint fit (parameter_study_profiles.py): every free parameter fixed in turn.
    """
    block = load_optional(out, f"profiles_{key}.json")
    if not block:
        return
    names = block["free"]
    columns = 5
    fig, axes = plt.subplots(int(np.ceil(len(names) / columns)), columns, figsize = (15, 5.8), sharey = True)
    base_labels = {"log_k_s": "k_s (1/s)", "log_k_g": "k_g (1/s)", "log_u0": "u0 (m/s)", "log_sigma": "sigma (K)"}
    for ax, name in zip(axes.flat, names):
        part = sorted((r for r in block["rows"] if r["parameter"] == name), key = lambda r: r["value"])
        is_base = name in base_labels
        x = np.array([np.exp(r["value"]) if is_base else r["value"] for r in part]) * (1.0 if is_base else SCALE.get(name, 1.0))
        y = np.array([r["delta_neg_log_posterior"] for r in part])
        ax.axhline(1.92, color = MUTED, linestyle = "--", linewidth = 1.2)
        ax.plot(x, np.clip(y, -1.0, 12.0), color = SERIES[0], marker = "o", markersize = 4)
        i = int(np.argmin(np.abs(y)))
        ax.plot(x[i], y[i], marker = "o", markersize = 8, color = SERIES[0], markeredgecolor = SURFACE, markeredgewidth = 2)
        if is_base or name in LOG_AXIS:
            log_x(ax)
        ax.set_ylim(-1.0, 12)
        ax.set_title(base_labels.get(name, SHORT.get(name, name)), loc = "left")
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Rise in -log posterior")
    fig.suptitle(f"Profiles of the best {key} fit: each parameter fixed in turn, all others refitted", x = 0.01,
                 ha = "left", fontsize = 11, fontweight = "bold")
    fig.text(0.01, 0.005, "Dashed: 95% limit (1.92). A curve under the dashed line across its range means the data cannot "
             "pin that parameter down. Large dot: the optimum. Clipped at 12.", fontsize = 8, color = INK_2)
    fig.tight_layout(rect = (0, 0.02, 1, 0.94))
    fig.savefig(out / f"E_profiles_{key}.png", dpi = 160)
    plt.close(fig)


def floor_figure(out: Path) -> None:
    """
    Part I: the film floor scanned on a fixed grid, for JP-4 and JP-8, log1p and hypot gas times.
    """
    block = load_optional(out, "floor.json")
    if not block:
        return
    fig, axes = plt.subplots(2, 2, figsize = (11.5, 7.0))
    for row, (fuel, label) in enumerate((("jp4", "JP-4 streams, location 5"), ("jp8", "JP-8 streams, location 5"))):
        for form, colour, name in (("log", SERIES[0], "log1p t_g"), ("hypot", SERIES[1], "hypot t_g")):
            data = block.get(f"{fuel}|{form}")
            if not data:
                continue
            grid = [r for r in data["profile"] if r["floor_C"] is not None]
            none = next(r for r in data["profile"] if r["floor_C"] is None)
            x = [r["floor_C"] for r in grid]
            axes[row, 0].plot(x, [r["neg_log_posterior"] - none["neg_log_posterior"] for r in grid], color = colour,
                              marker = "o", markersize = 4, label = name)
            axes[row, 1].plot(x, [r["held_out_fixed_floor"]["brier"] for r in grid], color = colour, marker = "o",
                              markersize = 4, label = name)
            axes[row, 1].axhline(none["held_out_fixed_floor"]["brier"], color = colour, linestyle = "--", linewidth = 1.2)
        axes[row, 0].axhline(0.0, color = MUTED, linestyle = "--", linewidth = 1.2)
        axes[row, 0].axhline(-1.92, color = MUTED, linestyle = ":", linewidth = 1)
        axes[row, 0].set_ylim(-8, 8)
        axes[row, 0].set_ylabel("Change in -log posterior vs no floor")
        axes[row, 1].set_ylabel("Held-out Brier, floor fixed")
        for ax in axes[row]:
            ax.set_title(label, loc = "left")
            ax.set_xlabel("Film floor (deg C)")
    axes[0, 0].legend(fontsize = 8, loc = "upper left")
    fig.suptitle("Film floor: MHSIT = max(floor, chemistry threshold), floor scanned on a fixed grid", x = 0.01,
                 ha = "left", fontsize = 11, fontweight = "bold")
    fig.text(0.01, 0.005, "Left: below 0 the floor fits better than no floor (dotted: 1.92 better). Right: dashed lines "
             "are each form with no floor. Curves are clipped at plus or minus 8.", fontsize = 8, color = INK_2)
    fig.tight_layout(rect = (0, 0.02, 1, 0.95))
    fig.savefig(out / "I_film_floor.png", dpi = 160)
    plt.close(fig)


def strasser_figure(results: dict, out: Path) -> None:
    """
    Part F: Strasser smooth cylinders, RMSE against q (L_g = target length) and against the L_g scale (q fitted).
    """
    block = results["F_strasser"]
    fig, axes = plt.subplots(1, 2, figsize = (11, 4.2), sharey = True)
    for ax, prefix, label, log in [(axes[0], "Sq|", "Duct diameter exponent q (L_g = target length)", False),
                                   (axes[1], "SL|", "Scale on L_g (q fitted)", True)]:
        keys = sorted((k for k in block if k.startswith(prefix)), key = lambda k: float(k.split("|")[1]))
        x = np.array([float(k.split("|")[1]) for k in keys])
        ax.plot(x, [block[k]["in_sample"]["rmse_K"] for k in keys], color = SERIES[1], marker = "s", markersize = 4,
                label = "In-sample RMSE")
        ax.plot(x, [block[k]["held_out"]["rmse_K"] for k in keys], color = SERIES[0], marker = "o", markersize = 4.5,
                label = "Held-out RMSE (leave one condition out)")
        if log:
            log_x(ax)
            ax.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0], ["0.25", "0.5", "1", "2", "4"])
            ax.axvline(1.0, color = INK_2, linestyle = ":", linewidth = 1)
        else:
            ax.axvline(0.0, color = INK_2, linestyle = ":", linewidth = 1)
        ax.set_xlabel(label)
        ax.set_ylim(bottom = 0)
    axes[0].set_ylabel("RMSE of MHSIT (K)")
    axes[0].legend(fontsize = 8, loc = "upper right")
    fig.suptitle("ODE3 on Strasser et al. (1971) smooth cylinders (1, 2 and 4 in; JP-4 and JP-8)", x = 0.01,
                 ha = "left", fontsize = 11, fontweight = "bold")
    fig.tight_layout(rect = (0, 0, 1, 0.92))
    fig.savefig(out / "F_strasser_diameter_length.png", dpi = 160)
    plt.close(fig)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "parameter_study" / "results.json"
    results = json.loads(path.read_text())
    out = path.parent
    style()
    profiles_figure(results, out)
    loglik_figure(results, out)
    pairs_figure(results, out)
    joint_figure(results, out)
    mhsit_figure(results, out)
    joint_profiles_figure(results, out)
    strasser_figure(results, out)
    best_profiles_figure(out, "D9")
    floor_figure(out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
