"""Same model refitted per injection mode - one script for all five fluids.

Draws the five "P(Fire) vs duct temperature" graphs (JP-4, JP-8, 5606, 7808, 83282). For every
injection mode of a fluid, the model from the 3 Variables Air V p T zip (train.py) is refitted on
that mode's trials only:

    StandardScaler + LogisticRegression(C=1) on
    air pressure, air velocity, air temperature, duct temperature  ->  P(Fire)

Data: Appendix A of INSANEDOC only (the Appendix A Excel). JP-4 stream location 5 uses the 78
hand-picked trials in selected_trials.csv, exactly as in the original model.

Each panel shows:
    curve   P(Fire) across the mode's tested duct-temperature range, air held at
            99 kPa (14.4 psia), 0.61 m/s (2 ft/s), 49 °C (120 °F)
    dots    the real trials: filled at the top = fire, open at the bottom = no fire
    scores  held-out Brier (fit on all test days but one, predict the missing day, repeat),
            the same with duct temperature only, and no-skill (always guess the mode's fire rate)

Usage (run from this folder; selected_trials.csv must sit next to this file):
    python make_refit_graphs.py --excel "Appendix_A_Hot_Surface_Ignition_Data_4.xlsx"
    python make_refit_graphs.py --excel "<path>.xlsx" --out my_graphs --fluids JP-8 83282

Requirements: numpy, pandas, scikit-learn, matplotlib, openpyxl
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- model inputs
FULL = ["air_pressure_kPa_abs", "air_velocity_m_s", "air_temperature_C", "duct_temperature_C"]
TEMP_ONLY = ["duct_temperature_C"]
LABEL_DUCT = "Duct temperature (°C)"
# Reference air condition for the curves (the report's standard: 14.4 psia, 2 ft/s, 120 °F)
REF = {"air_pressure_kPa_abs": 14.4 * 6.894757, "air_velocity_m_s": 2 * 0.3048,
       "air_temperature_C": (120 - 32) / 1.8}

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, AMBER, PINK, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"

# ----------------------------------------------------------------------------- per-fluid settings
# modes: (key, panel title, colour) in panel order.
# style: how the graph was originally drawn - kept so the output matches the graphs already in use.
#   "jp4"    original zip script: hand-picked loc-5 trials, groups = test series, no no-skill score
#   "fitted" modes with >= 3 test dates only; inputs a mode never varied held at its own median
#   "all"    every mode; 1-2 test-date modes dashed; reference values outside a mode's range held
#            at its own median
FLUIDS = {
    "JP-4": dict(
        style="jp4",
        modes=[("stream_L5", "Stream, location 5 (baseline)", BLUE),
               ("stream_L1", "Stream, location 1", ORANGE),
               ("spray_down", "Spray from downstream", GREEN),
               ("spray_up", "Spray from upstream", AMBER),
               ("spray_simple", "Spray, simple duct rig", PINK),
               ("stream_L2_4_6", "Stream, locations 2/3/4/6", PURPLE)],
        never_fit=["stream_L2_4_6"],
        exclude=["baffle test", "variable flow"]),
    "JP-8": dict(
        style="fitted",
        modes=[("stream_L5", "Stream, location 5 (baseline)", BLUE),
               ("stream_L1", "Stream, location 1", ORANGE),
               ("spray_down", "Spray from downstream", GREEN),
               ("spray_up", "Spray from upstream", AMBER),
               ("stream_L2346", "Stream, locations 2/3/4/6", PURPLE)],
        articles=["high realism"],
        exclude=["baffle test", "variable flow"],
        caption_end="(e.g. stream locations 2/3/4/6: 0.3 m/s).\n"
                    "Spray from upstream (one test date) is not fitted - see figure 7."),
    "5606": dict(
        style="fitted",
        modes=[("stream_L3", "Stream, location 3 (baseline)", BLUE),
               ("stream_L4", "Stream, location 4", ORANGE),
               ("drip", "Drip, locations 1/2/3/6", PURPLE),
               ("spray_down", "Spray from downstream", GREEN),
               ("spray_up", "Spray from upstream", AMBER),
               ("spray_simple", "Spray, simple duct rig", PINK)],
        articles=["high realism", "simple duct"],
        # 300 psig nozzle-pressure sprays, low-injection-pressure sprays, and 3 "20 fps" rows whose
        # recorded velocity is 0 are excluded as well
        exclude=["baffle test", "variable flow", "300 PNZFUL", "20 fps, all no fire",
                 "ventilation air pressure test; low injection pressure"]),
    "7808": dict(
        style="all",
        modes=[("stream_L3", "Stream, location 3 (baseline)", BLUE),
               ("stream_other", "Stream, locations 1/2/4/5/6", PURPLE),
               ("spray_down", "Spray from downstream", GREEN),
               ("spray_up", "Spray from upstream", AMBER)],
        articles=["high realism"],
        exclude=["baffle test", "variable flow", "ventilation air temperature effect; no bleed air flow"]),
    "83282": dict(
        style="all",
        modes=[("stream_L3", "Stream, location 3 (baseline)", BLUE),
               ("stream_other", "Stream, locations 1/2/4/5/6", PURPLE),
               ("spray_down", "Spray from downstream", GREEN),
               ("spray_up", "Spray from upstream", AMBER)],
        articles=["high realism"],
        # 8 downstream sprays with no bleed air flow (only hot ventilation air heated the duct)
        exclude=["baffle test", "variable flow", "ventilation air temperature effect; no bleed air flow"]),
}
MIN_DATES = 3  # a mode needs >= 3 test dates for an honest held-out score


# ----------------------------------------------------------------------------- data
def add_si_units(d):
    d["air_pressure_kPa_abs"] = d.vent_air_press_psia * 6.894757
    d["air_velocity_m_s"] = d.vent_air_velocity_ftps * 0.3048
    d["air_temperature_C"] = (d.vent_air_temp_f - 32) / 1.8
    d["duct_temperature_C"] = (d.duct_temp_f - 32) / 1.8
    d["ignition"] = (d.fire_ignite == "F").astype(int)
    return d


def classify(d, fuel):
    """Injection mode of each Appendix A row (NA = not used)."""
    hr, simple = d.test_article == "high realism", d.test_article == "simple duct"
    st, sp, dr = d.release_method == "stream", d.release_method == "spray", d.release_method == "drip"
    down, up = d.spray_direction == "downstream", d.spray_direction == "upstream"
    m = pd.Series(pd.NA, index=d.index, dtype="object")
    if fuel == "JP-4":  # stream location 5 comes from selected_trials.csv instead
        m[hr & st & (d.location == 1)] = "stream_L1"
        m[hr & st & d.location.isin([2, 3, 4, 6])] = "stream_L2_4_6"
        m[hr & sp & down] = "spray_down"; m[hr & sp & up] = "spray_up"
        m[simple & sp] = "spray_simple"
    elif fuel == "JP-8":
        m[st & (d.location == 5)] = "stream_L5"; m[st & (d.location == 1)] = "stream_L1"
        m[st & d.location.isin([2, 3, 4, 6])] = "stream_L2346"
        m[sp & down] = "spray_down"; m[sp & up] = "spray_up"
    elif fuel == "5606":
        m[hr & st & (d.location == 3)] = "stream_L3"; m[hr & st & (d.location == 4)] = "stream_L4"
        m[hr & dr] = "drip"
        m[hr & sp & down] = "spray_down"; m[hr & sp & up] = "spray_up"
        m[simple & sp] = "spray_simple"
    else:  # 7808, 83282
        m[st & (d.location == 3)] = "stream_L3"; m[st & d.location.isin([1, 2, 4, 5, 6])] = "stream_other"
        m[sp & down] = "spray_down"; m[sp & up] = "spray_up"
    return m


def load(excel, fuel, cfg):
    """Trials for one fluid: mode, group (test date / series), ignition and the four inputs."""
    d = add_si_units(pd.read_excel(excel, sheet_name="data"))
    d = d[d.fuel == fuel].copy()
    keep = ~d.special_condition.isin(cfg["exclude"]) & d.impingement.isna()  # no clamp impingement
    if fuel == "JP-4":
        d["group"] = d.test_date.dt.strftime("%Y-%m-%d")
        d["mode"] = classify(d, fuel)
        d = d[keep & d["mode"].notna()]
        base = pd.read_csv(HERE / "selected_trials.csv")  # the 78 hand-picked stream-location-5 trials
        base = base.assign(mode="stream_L5", group=base.series_id)
        cols = ["mode", "group", "ignition"] + FULL
        return pd.concat([base[cols], d[cols]], ignore_index=True)
    d = d[d.test_article.isin(cfg["articles"]) & keep]
    d = d[d.test_date.notna() | d.release_method.ne("drip")]  # undated drips are clamp drips
    d["group"] = d.test_date.dt.strftime("%Y-%m-%d")
    if d.test_date.isna().any():  # 7808 upstream sprays have no date: one undated test day
        pages = "/".join(sorted(p.replace("A-", "") for p in d.loc[d.test_date.isna(), "appendix_page"].unique()))
        d.loc[d.test_date.isna(), "group"] = f"undated (A-{pages})"
    d["mode"] = classify(d, fuel)
    return d[d["mode"].notna()][["mode", "group", "ignition"] + FULL].reset_index(drop=True)


# ----------------------------------------------------------------------------- model + scores
def fit(x, y, max_iter=5000):
    """The train.py recipe."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=max_iter)).fit(x, y)


def held_out(df, feats, max_iter=5000):
    """Leave one test date (group) out: predict each day from a model fitted on the other days."""
    x, y = df[feats].to_numpy(float), df.ignition.to_numpy(int)
    p = np.empty(len(df))
    for tr, te in LeaveOneGroupOut().split(x, y, groups=df.group):
        p[te] = y[tr].mean() if len(set(y[tr])) < 2 else fit(x[tr], y[tr], max_iter).predict_proba(x[te])[:, 1]
    return p


def brier(y, p):
    return brier_score_loss(y, p)


def curve_air(m, rule):
    """Air condition for a mode's curve: REF, except inputs the mode can't speak to -> its own median."""
    if rule == "not_varied":  # input never varied within the mode
        held = [f for f in FULL[:3] if m[f].max() - m[f].min() < (3 if "pressure" in f else 0.05)]
    elif rule == "outside_range":  # reference value lies outside the mode's tested range
        held = [f for f in FULL[:3] if not (m[f].min() - (1 if "pressure" in f else 0.02) <= REF[f]
                                            <= m[f].max() + (1 if "pressure" in f else 0.02))]
    else:
        held = []
    return {f: (float(m[f].median()) if f in held else REF[f]) for f in FULL[:3]}, held


def air_grid(t, air):
    return np.column_stack([np.full_like(t, air[f]) for f in FULL[:3]] + [t])


# ----------------------------------------------------------------------------- drawing
def style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                         "figure.facecolor": "white", "axes.titleweight": "bold",
                         "axes.titlesize": 11, "axes.titlelocation": "left"})


def panel_title(name):
    return name.replace(" (baseline)", "\n(baseline)") if "baseline" in name else name + "\n"


def draw(fuel, data, cfg, out):
    s = cfg["style"]
    modes = [(k, n, c) for k, n, c in cfg["modes"] if (data["mode"] == k).any()]
    n_groups = {k: data[data["mode"] == k].group.nunique() for k, _, _ in modes}
    if s == "all":
        panels = modes
    else:
        panels = [(k, n, c) for k, n, c in modes if n_groups[k] >= MIN_DATES and k not in cfg.get("never_fit", [])]
    not_fitted = [n for k, n, _ in modes if (k, n, _) not in panels]

    width, height = (3.6, 4.5) if s == "all" else (3.3, 4.3)
    fig, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), height), sharey=True,
                             constrained_layout=True)
    max_iter = 2000 if s == "jp4" else 5000
    for ax, (k, name, colour) in zip(axes, panels):
        m = data[data["mode"] == k].reset_index(drop=True)
        y = m.ignition.to_numpy(int); nd = n_groups[k]
        air, held = curve_air(m, {"jp4": None, "fitted": "not_varied", "all": "outside_range"}[s])

        # curve: model refitted on this mode, duct temperature varied, air held fixed
        model = fit(m[FULL].to_numpy(float), y, max_iter)
        t = np.linspace(m.duct_temperature_C.min(), m.duct_temperature_C.max(), 200)
        ax.plot(t, model.predict_proba(air_grid(t, air))[:, 1], color=colour, lw=2.2,
                ls="--" if (s == "all" and nd < MIN_DATES) else "-")

        # dots: real trials at 0 (no fire) / 1 (fire), jittered so overlaps stay visible
        if s == "jp4":
            jit = np.random.default_rng(1).uniform(-0.025, 0.025, len(m))
            ydots = m.ignition + jit * np.where(m.ignition, -1, 1)
        else:
            jit = np.random.default_rng(1).uniform(0.01, 0.04, len(m))
            ydots = np.where(m.ignition, 1 - jit, jit)
        ax.scatter(m.duct_temperature_C, ydots, s=16, facecolor=np.where(m.ignition, colour, "white"),
                   edgecolor=colour, linewidth=1, alpha=0.8, zorder=3)

        # scores
        no_skill = brier(y, np.full(len(y), y.mean()))
        head = f"n = {len(m)}, {int(y.sum())} fires, "
        if s == "jp4":
            txt = (f"{head}{nd} series\nheld-out Brier {brier(y, held_out(m, FULL, max_iter)):.3f}\n"
                   f"(temp-only {brier(y, held_out(m, TEMP_ONLY, max_iter)):.3f})")
        elif s == "fitted" or nd >= 2:
            label = "held-out Brier" if nd >= MIN_DATES else "2-fold Brier"
            dates = f"{nd} date{'s' if nd > 1 else ''}" if s == "all" else f"{nd} dates"
            txt = (f"{head}{dates}\n{label} {brier(y, held_out(m, FULL)):.3f}\n"
                   f"(temp-only {brier(y, held_out(m, TEMP_ONLY)):.3f},\n no-skill {no_skill:.3f})")
        else:
            txt = f"{head}{nd} date\nin-sample fit only:\ncannot be checked\n(no-skill {no_skill:.3f})"
        if s == "all" and held:
            txt += "\nheld at own " + ", ".join({"air_pressure_kPa_abs": f"{air[FULL[0]]:.0f} kPa",
                                                 "air_velocity_m_s": f"{air[FULL[1]]:.2f} m/s",
                                                 "air_temperature_C": f"{air[FULL[2]]:.0f} °C air"}[f] for f in held)
        box = dict(bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5)) if s == "all" else {}
        ax.text(0.03, {"jp4": 0.80, "fitted": 0.83, "all": 0.85}[s], txt, transform=ax.transAxes,
                fontsize={"jp4": 8.3, "fitted": 8.2, "all": 8.2}[s], color=MUTED, va="top", **box)

        ax.set_title(panel_title(name), fontsize=10)
        ax.set_xlabel(LABEL_DUCT)
        ax.set_ylim(*((-0.06, 1.06) if s == "jp4" else (-0.03, 1.03)))
    axes[0].set_ylabel("Predicted P(Fire)")

    if s == "jp4":
        fig.suptitle("Same model refitted per injection mode - P(Fire) vs duct temperature at "
                     "14.4 psia (99 kPa), 0.61 m/s, 49 °C air", fontsize=12, x=0.01, ha="left")
        fig.text(0.01, -0.05, "Dots: observed trials (filled = fire at top, open = no fire at bottom), at their own "
                 "air conditions. Curves drawn only over each mode's tested duct-temperature range.\n"
                 "Spray from upstream (13 trials, 1 test date) and stream locations 2/3/4/6 (17 trials, 1 date) are "
                 "too small to fit and check this model on.", fontsize=8.5, color=MUTED)
        name = f"{fuel}_refit_curves_by_mode.png"
    else:
        fig.suptitle(f"{fuel}: same model refitted per injection mode - P(Fire) vs duct temperature at "
                     "99 kPa, 0.61 m/s, 49 °C air", fontsize=12, x=0.01, ha="left")
    if s == "fitted":
        end = cfg.get("caption_end") or ("(e.g. a mode only run at 0.3 m/s).\n"
                                         f"Not fitted (fewer than {MIN_DATES} test dates): "
                                         f"{', '.join(n.replace(' (baseline)', '') for n in not_fitted)} - see figure 7.")
        fig.text(0.01, -0.06, "Dots: observed trials at their own air conditions (filled = fire). Curves span each "
                 "mode's tested duct-temperature range. Inputs a mode never varied are held at that mode's own value "
                 + end, fontsize=8.5, color=MUTED)
        name = f"{fuel}_refit_curves_by_mode.png"
    if s == "all":
        fig.text(0.01, -0.075, "Dots: observed trials at their own air conditions (filled = fire at top, open = no fire "
                 "at bottom). Curves span each mode's tested duct-temperature range; an air input whose 99 kPa / "
                 "0.61 m/s / 49 °C reference lies outside the mode's tested range is held at the mode's own value. \n"
                 "Solid = 3+ test dates, scored leave-one-test-date-out. Dashed = 1-2 test dates: with 2 dates the "
                 "score comes from fitting on one day and predicting the other; with 1 date the curve is an unchecked "
                 "in-sample fit.", fontsize=8.5, color=MUTED)
        name = f"{fuel}_refit_curves_all_modes.png"
    fig.savefig(out / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out / name


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--excel", required=True, help="Appendix A Hot Surface Ignition Data .xlsx")
    ap.add_argument("--out", default="refit_graphs", help="output folder (default: refit_graphs)")
    ap.add_argument("--fluids", nargs="+", default=list(FLUIDS), choices=list(FLUIDS))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    style()
    for fuel in a.fluids:
        print("saved", draw(fuel, load(a.excel, fuel, FLUIDS[fuel]), FLUIDS[fuel], out))


if __name__ == "__main__":
    main()
