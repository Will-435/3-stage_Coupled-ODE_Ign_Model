"""
Location transfer test: does ODE3, fitted to JP-8 streams at location 5, predict the other release locations?

Everything except the location is held fixed: JP-8, stream release, the high-realism article, and the same model and
scenario. Every score counts only clean rows (28 Nov 2026, Will): a row is left out if its special_condition column
holds any note at all (ventilation air pressure tests, baffle tests), and the row_ids in LEFT_OUT_ROW_IDS are left out.
None of the rows at locations 1, 2, 4 and 6 has a note, so only location 5 changes. Location 3 is not scored: it has
8 trials from a single test date, too few to say anything.

The same rule is applied to the training data, so ODE3 is refitted here (maximum a posteriori, ode3.fit, the default
model and priors) on the clean location-5 rows. Under the rule these differ from the saved fit's 77 trials
(fit_results/ode3_fit_jp8.json): the saved fit kept the noted fires 1559, 1584 and 1585 and left out 1617-1619
(11-12 ft/s, no note, not listed). The saved weights are scored on the other locations too, as a check.

The fair comparison on location 5 is its own held-out score: each test date is left out in turn, ODE3 is refitted on
the other dates and scored on the date left out. The other locations were never seen by any fit.

Scores, per location:
    * Brier score with a 95% bootstrap interval, and the Brier skill score against the location-5 fire rate
      (1 - Brier / Brier of always predicting the training fire rate). Above 0 means better than the constant rate.
    * log loss, accuracy at the 50% cutoff, area under the ROC curve (ranking only, ignores calibration)
    * missed fires at 5% (P(fire) < 0.05 on a trial that fired), the safety check used in README.md
    * the threshold offset: the shift Delta (K) in P = Phi((T_s - MHSIT - Delta) / sigma) that best fits the location,
      with sigma held at the fitted value and a 95% profile-likelihood interval. Delta < 0 means the location ignites
      at lower surface temperatures than ODE3 predicts (unsafe). Delta > 0 means ODE3 is conservative there.
Reference models, trained on the same clean location-5 trials: the four-input logistic regression used for the
dashboard's screening comparison, the constant location-5 fire rate and the fixed 200 deg C rule.

Outputs (location_transfer/):
    results.json                  every score, per location and pooled, and the refitted parameters
    trials.csv                    one row per trial with its MHSIT and predicted probabilities
    brier_by_location.png         Brier score by location, with the number of trials (fires and no fires) below
    margin_by_location.png        outcomes against T_s - MHSIT, with the model curve and the best-fit offset

Run from this folder with the project venv (under a minute, most of it the location-5 refits):
    ../../venv/bin/python location_transfer.py
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "integrated-dashboard"))
import ode3_model as ode3  # noqa: E402
import bayes_uncertainty_ode3 as bayes  # noqa: E402

FUEL = "JP-8"
TRAIN_LOCATION = 5
LOCATIONS = (1, 2, 4, 5, 6)
NOT_SCORED = {3: "8 trials on a single test date"}
# Rows left out by row_id (Will, 28 Nov 2026): the 25 Apr 1988 ventilation-air-pressure tests and the 28 Apr 1988
# baffle tests. Every row with a special_condition note is left out as well, which covers these and 1559, 1584, 1585,
# 1782-1784.
LEFT_OUT_ROW_IDS = (1556, 1557, 1558, 1560, 1561, 1562, 1586, 1587, 1588, 1785, 1786, 1787)
OUT_DIR = HERE / "location_transfer"
MISS_PROBABILITY = 0.05            # a fire with P(fire) below this counts as missed (README.md safety check)
CUTOFF = 0.5
SCREEN_TEMPERATURE_C = 200.0
BOOTSTRAP_SAMPLES = 4000
BOOTSTRAP_SEED = 0
OFFSET_RANGE_K = (-600.0, 600.0)
OFFSET_GRID_STEP_K = 0.5
CHI2_95_HALF = 1.920729            # half the 95% point of chi-squared with 1 degree of freedom
PROBABILITY_CLIP = 1e-12
FT_PER_M = 1.0 / 0.3048


# ---------------------------------------------------------------- data

def load_location(location: int):
    """
    Clean JP-8 streams at one release location from the Appendix A workbook: no special_condition note and not in
    LEFT_OUT_ROW_IDS.

    INPUTS:
        * location: release location number, 1 to 6

    OUTPUTS:
        * (data, groups, rows): ODE3 arrays, test date of each trial, and the workbook rows
    """
    sheet = pd.read_excel(bayes.WORKBOOK, sheet_name = "data")
    noted = sheet.special_condition.fillna("").astype(str).str.strip() != ""
    rows = sheet[(sheet.fuel == FUEL) & (sheet.release_method == "stream") & (sheet.location == location)
                 & ~noted & ~sheet.row_id.isin(LEFT_OUT_ROW_IDS)].reset_index(drop = True)

    def to_K(column):
        return (rows[column].to_numpy(dtype = float) - 32.0) * 5.0 / 9.0 + ode3.ZERO_C_IN_K

    data = {"T_s": to_K("duct_temp_f"), "T_a": to_K("vent_air_temp_f"),
            "v": rows.vent_air_velocity_ftps.to_numpy(dtype = float) * 0.3048,
            "p": rows.vent_air_press_psia.to_numpy(dtype = float) * 6.894757,
            "y": (rows.fire_ignite == "F").to_numpy(dtype = int), "mode": np.full(len(rows), "stream")}
    groups = pd.to_datetime(rows.test_date).dt.strftime("%Y-%m-%d").to_numpy()
    return data, groups, rows


def features(data: dict) -> np.ndarray:
    """
    Logistic inputs in SI units, as export_dashboard_data.features: pressure (Pa), velocity, air and surface temperature.
    """
    return np.column_stack([data["p"] * 1e3, data["v"], data["T_a"], data["T_s"]])


def logistic_model(data: dict):
    """
    The dashboard's four-input logistic regression (standardised inputs, C = 1), fitted to the given trials.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(C = 1, max_iter = 3000))
    return model.fit(features(data), data["y"])


# ---------------------------------------------------------------- location 5 held out by test date

def fold_job(job: dict) -> dict:
    """
    One fold of the location-5 cross-validation: fit ODE3 on every test date but one, score the date left out.
    job["date"] None fits all the dates (the full refit).
    """
    data, groups, _ = load_location(TRAIN_LOCATION)
    test = groups == job["date"]
    kin = ode3.kinetics(FUEL)
    result = ode3.fit(ode3.subset(data, ~test), kin)
    if job["date"] is None:
        return {"date": None, "theta": result.x.tolist(), "neg_log_posterior": float(result.fun),
                "converged": bool(result.success)}
    params = ode3.unpack(result.x)
    held = ode3.subset(data, test)
    mhsit = ode3.threshold_rows(held, params, kin)
    return {"date": job["date"], "mhsit": mhsit.tolist(), "sigma": params["sigma"],
            "p": norm.cdf((held["T_s"] - mhsit) / params["sigma"]).tolist()}


def location5_fits(data: dict, groups):
    """
    The full refit on every clean location-5 trial, and held-out MHSIT, sigma and P(fire) for every location-5 trial
    (ODE3, logistic and constant rate), each test date left out in turn.
    """
    dates = sorted(set(groups))
    with ProcessPoolExecutor(max_workers = len(dates) + 1) as pool:
        folds = list(pool.map(fold_job, [{"date": None}] + [{"date": date} for date in dates]))
    full, folds = folds[0], folds[1:]
    out = {key: np.empty(len(groups)) for key in ("mhsit", "sigma", "p_ode", "p_logistic", "p_constant")}
    for fold in folds:
        test = groups == fold["date"]
        out["mhsit"][test] = fold["mhsit"]
        out["sigma"][test] = fold["sigma"]
        out["p_ode"][test] = fold["p"]
        train = ode3.subset(data, ~test)
        out["p_logistic"][test] = logistic_model(train).predict_proba(features(ode3.subset(data, test)))[:, 1]
        out["p_constant"][test] = train["y"].mean()
    return full, out


# ---------------------------------------------------------------- scores

def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - y) ** 2))


def log_loss(p, y) -> float:
    p = np.clip(p, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def bootstrap_brier(p, y, seed: int = BOOTSTRAP_SEED) -> list:
    """
    95% percentile interval of the Brier score, resampling the trials with replacement.
    """
    rng = np.random.default_rng(seed)
    squared = (np.asarray(p) - y) ** 2
    draws = rng.integers(0, len(y), size = (BOOTSTRAP_SAMPLES, len(y)))
    return np.percentile(squared[draws].mean(axis = 1), [2.5, 97.5]).tolist()


def offset_fit(T_s, mhsit, y, sigma) -> dict:
    """
    Best shift Delta (K) of the threshold, P = Phi((T_s - MHSIT - Delta) / sigma), with sigma held fixed, and its 95%
    profile-likelihood interval. Delta is None when the trials are all fires or all no fires (no finite best shift),
    and an end of the interval at the edge of the search range is None (open).
    """
    def nll(delta):
        z = np.clip((T_s - mhsit - delta) / sigma, -30.0, 30.0)
        return float(-np.sum(y * norm.logcdf(z) + (1 - y) * norm.logcdf(-z)))

    best = minimize_scalar(nll, bounds = OFFSET_RANGE_K, method = "bounded", options = {"xatol": 1e-3})
    grid = np.arange(OFFSET_RANGE_K[0], OFFSET_RANGE_K[1] + OFFSET_GRID_STEP_K, OFFSET_GRID_STEP_K)
    inside = grid[np.array([nll(d) for d in grid]) - best.fun <= CHI2_95_HALF]
    low = None if inside.min() <= OFFSET_RANGE_K[0] else float(inside.min())
    high = None if inside.max() >= OFFSET_RANGE_K[1] else float(inside.max())
    shifted = norm.cdf((T_s - mhsit - best.x) / sigma)
    unbounded = min(best.x - OFFSET_RANGE_K[0], OFFSET_RANGE_K[1] - best.x) < 1.0
    return {"delta_K": None if unbounded else float(best.x), "ci95_K": [low, high],
            "nll_at_zero": nll(0.0), "nll_at_best": float(best.fun),
            "likelihood_ratio_p": float(1 - chi2.cdf(2 * (nll(0.0) - best.fun), 1)),
            "brier_after_offset_in_sample": brier(shifted, y)}


def score_block(y, p_ode, p_logistic, p_constant, T_s, mhsit, sigma) -> dict:
    """
    Every score for one set of trials.
    """
    y = np.asarray(y)
    fires = y == 1
    flagged_200 = (T_s - ode3.ZERO_C_IN_K >= SCREEN_TEMPERATURE_C).astype(float)
    both = 0 < fires.sum() < len(y)
    reference = brier(p_constant, y)
    return {
        "trials": int(len(y)), "fires": int(fires.sum()), "fire_rate": float(y.mean()),
        "mean_predicted_ode": float(np.mean(p_ode)),
        "brier_ode": brier(p_ode, y), "brier_ode_ci95": bootstrap_brier(p_ode, y),
        "brier_skill_vs_constant": float(1 - brier(p_ode, y) / reference),
        "log_loss_ode": log_loss(p_ode, y),
        "accuracy_ode_50": float(np.mean((p_ode >= CUTOFF) == fires)),
        "auc_ode": float(roc_auc_score(y, p_ode)) if both else None,
        "missed_fires_ode_5pct": int(np.sum(fires & (p_ode < MISS_PROBABILITY))),
        "missed_fires_ode_50pct": int(np.sum(fires & (p_ode < CUTOFF))),
        "false_alarms_ode_50pct": int(np.sum(~fires & (p_ode >= CUTOFF))),
        "brier_logistic": brier(p_logistic, y),
        "auc_logistic": float(roc_auc_score(y, p_logistic)) if both else None,
        "missed_fires_logistic_5pct": int(np.sum(fires & (p_logistic < MISS_PROBABILITY))),
        "brier_constant": reference, "brier_fixed_200c": brier(flagged_200, y),
        "brier_fixed_200c_ci95": bootstrap_brier(flagged_200, y),
        "lowest_fire_T_s_C": float(T_s[fires].min() - ode3.ZERO_C_IN_K) if fires.any() else None,
        "highest_no_fire_T_s_C": float(T_s[~fires].max() - ode3.ZERO_C_IN_K) if (~fires).any() else None,
        "median_mhsit_C": float(np.median(mhsit) - ode3.ZERO_C_IN_K),
        "offset": offset_fit(T_s, mhsit, y, sigma),
    }


# ---------------------------------------------------------------- figures

def location_label(loc: int) -> str:
    return f"Location {loc}\n(held out by date)" if loc == TRAIN_LOCATION else f"Location {loc}"


def figures(table: pd.DataFrame, results: dict, sigma: float) -> None:
    """
    brier_by_location.png and margin_by_location.png, in the report style of integrated-dashboard/make_figures.py.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import make_figures as mf

    mf.apply_report_style()
    blocks = [results["by_location"][str(loc)] for loc in LOCATIONS]
    x = np.arange(len(LOCATIONS))
    reference = results["by_location"][str(TRAIN_LOCATION)]["brier_ode"]

    # Brier by location (top) and the number of trials behind each score (bottom)
    fig, (top, bottom) = plt.subplots(2, 1, figsize = (17.0, 13.0), sharex = True,
                                      gridspec_kw = {"height_ratios": [2.1, 1.0]})
    top.axhline(reference, color = mf.BLACK, lw = mf.LINE_REFERENCE, ls = mf.DASHED, zorder = 1,
                label = f"ODE3 on location 5, held out by date ({reference:.3f})")
    # Each model is one spot per location, with its 95% bootstrap interval and its value above: ODE3 red, the
    # fixed 200 deg C rule green, side by side.
    models = [("brier_ode", -0.17, mf.RED, "ODE3"),
              ("brier_fixed_200c", 0.17, mf.GREEN, f"Fixed {SCREEN_TEMPERATURE_C:.0f} °C rule")]
    for key, shift, colour, name in models:
        for i, block in enumerate(blocks):
            value = block[key]
            low, high = block[f"{key}_ci95"]
            top.errorbar(i + shift, value, yerr = [[value - low], [high - value]], fmt = "o", color = colour,
                         ms = mf.MARKER_SIZE + 3, mec = mf.BLACK, mew = mf.EDGE_WIDTH, elinewidth = mf.LINE_SECOND,
                         capsize = mf.CAP_SIZE, zorder = 3,
                         label = f"{name}, with 95% bootstrap interval" if i == 0 else None)
            top.annotate(f"{value:.3f}", (i + shift, high), xytext = (0, 8), textcoords = "offset points",
                         ha = "center", va = "bottom", fontsize = mf.FONTSIZE, color = mf.BLACK, zorder = 4)
    top.set_ylabel("Brier score (lower is better)")
    top.set_ylim(0.0, 1.0)
    top.legend(loc = "lower center", bbox_to_anchor = (0.5, 1.02), ncol = 2, frameon = False)
    fig.suptitle("ODE3 fitted on JP-8 stream location 5, scored at each release location")

    fires = np.array([b["fires"] for b in blocks])
    trials = np.array([b["trials"] for b in blocks])
    bottom.bar(x, fires, width = mf.BAR_WIDTH, color = mf.RED, edgecolor = mf.BLACK, lw = mf.EDGE_WIDTH,
               label = "Fire")
    bottom.bar(x, trials - fires, bottom = fires, width = mf.BAR_WIDTH, color = mf.LIGHT_GREY, edgecolor = mf.BLACK,
               lw = mf.EDGE_WIDTH, label = "No fire")
    for i, (n, f) in enumerate(zip(trials, fires)):
        bottom.annotate(f"n = {n}", (i, n), xytext = (0, mf.BAR_LABEL_PADDING), textcoords = "offset points",
                        ha = "center", va = "bottom", fontsize = mf.FONTSIZE, color = mf.BLACK)
    bottom.set_ylabel("Trials")
    bottom.set_ylim(0, trials.max() * 1.3)
    bottom.legend(loc = "upper left", ncol = 2)
    bottom.set_xticks(x, [location_label(loc) for loc in LOCATIONS])
    bottom.set_xlim(-0.6, len(LOCATIONS) - 0.4)
    fig.text(0.5, 0.005, "Rows with any special_condition note left out. Location 3 not scored (8 trials, one test date).",
             ha = "center", va = "bottom", fontsize = mf.FONTSIZE, color = mf.DARK_GREY)
    fig.tight_layout(rect = (0, 0.035, 1, 1))
    fig.savefig(OUT_DIR / "brier_by_location.png", dpi = mf.DPI)
    plt.close(fig)

    # Outcomes against the model margin T_s - MHSIT
    fig, axes = plt.subplots(2, 3, figsize = mf.SIZE_SIX, sharex = True, sharey = True)
    rng = np.random.default_rng(1)
    margin_grid = np.linspace(-450.0, 450.0, 400)
    for axis, loc in zip(axes.ravel(), LOCATIONS):
        rows = table[table.location == loc]
        block = results["by_location"][str(loc)]
        margin = rows.T_s_C - rows.mhsit_C
        jitter = rng.uniform(-0.04, 0.04, len(rows))
        fire = rows.ignition == 1
        axis.plot(margin_grid, norm.cdf(margin_grid / sigma), color = mf.BLACK, lw = mf.LINE_MAIN,
                  label = "ODE3 as fitted")
        delta = block["offset"]["delta_K"]
        axis.plot(margin_grid, norm.cdf((margin_grid - delta) / sigma), color = mf.BLUE, lw = mf.LINE_SECOND,
                  ls = mf.DASHED, label = "Best location offset")
        axis.axvline(0.0, color = mf.MID_GREY, lw = mf.LINE_REFERENCE, ls = mf.DOTTED)
        screen = (rows.T_s_C >= SCREEN_TEMPERATURE_C).mean()      # 1: every trial here is above 200 deg C
        axis.axhline(screen, color = mf.GREEN, lw = mf.LINE_SECOND, ls = mf.DASH_DOT, zorder = 2,
                     label = f"Fixed {SCREEN_TEMPERATURE_C:.0f} °C rule")
        axis.scatter(margin[~fire], 0.0 + jitter[~fire], marker = "o", s = mf.MARKER_AREA, color = mf.WHITE,
                     edgecolors = mf.BLACK, linewidths = mf.EDGE_WIDTH, zorder = 3, label = "No fire")
        axis.scatter(margin[fire], 1.0 + jitter[fire], marker = "^", s = mf.MARKER_AREA, color = mf.RED,
                     edgecolors = mf.BLACK, linewidths = mf.EDGE_WIDTH, zorder = 3, label = "Fire")
        axis.set_title(f"Location {loc}" + (" (held out)" if loc == TRAIN_LOCATION else "") + f", n = {len(rows)}")
        axis.text(0.97, 0.47, f"Brier: ODE3 {block['brier_ode']:.3f}\n{SCREEN_TEMPERATURE_C:.0f} °C rule "
                  f"{block['brier_fixed_200c']:.3f}\nOffset {delta:+.0f} K", transform = axis.transAxes,
                  fontsize = mf.FONTSIZE, va = "top", ha = "right", bbox = mf.LABEL_BOX)
        axis.tick_params(labelbottom = True)
        axis.set_xlabel(r"$T_s - $MHSIT (K)")
    for axis in axes[:, 0]:
        axis.set_ylabel("P(fire)")
    axes[0, 0].set_xlim(margin_grid[0], margin_grid[-1])
    axes[0, 0].set_ylim(-0.1, 1.1)
    spare = axes.ravel()[len(LOCATIONS)]
    spare.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    spare.legend(handles, labels, loc = "center", frameon = False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "margin_by_location.png", dpi = mf.DPI)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    OUT_DIR.mkdir(exist_ok = True)
    kin = ode3.kinetics(FUEL)
    saved_params, _, record = ode3.load_saved_fit()

    data5, groups5, rows5 = load_location(TRAIN_LOCATION)
    print(f"Clean location-5 trials: {len(data5['y'])} ({int(data5['y'].sum())} fires). Refitting ODE3, and once per "
          f"test date held out...", flush = True)
    full, held = location5_fits(data5, groups5)
    params = ode3.unpack(full["theta"])
    sigma = params["sigma"]
    logistic = logistic_model(data5)
    constant_rate = float(data5["y"].mean())

    frames, results = [], {"by_location": {}}
    for loc in LOCATIONS:
        if loc == TRAIN_LOCATION:
            data, groups, rows = data5, groups5, rows5
            mhsit, sig = held["mhsit"], held["sigma"]
            p_ode, p_log, p_const = held["p_ode"], held["p_logistic"], held["p_constant"]
            p_saved = np.full(len(mhsit), np.nan)
        else:
            data, groups, rows = load_location(loc)
            mhsit = ode3.threshold_rows(data, params, kin)
            sig = np.full(len(mhsit), sigma)
            p_ode = norm.cdf((data["T_s"] - mhsit) / sigma)
            p_log = logistic.predict_proba(features(data))[:, 1]
            p_const = np.full(len(mhsit), constant_rate)
            p_saved = ode3.probability_rows(data, saved_params, kin)
        block = score_block(data["y"], p_ode, p_log, p_const, data["T_s"], mhsit, sig)
        if loc != TRAIN_LOCATION:
            block["brier_ode_saved_fit"] = brier(p_saved, data["y"])
            block["missed_fires_ode_5pct_saved_fit"] = int(np.sum((data["y"] == 1) & (p_saved < MISS_PROBABILITY)))
        block["test_dates"] = sorted(set(groups))
        block["conditions"] = {"v_m_s": [float(data["v"].min()), float(data["v"].max())],
                               "T_a_C": [float(data["T_a"].min() - ode3.ZERO_C_IN_K),
                                         float(data["T_a"].max() - ode3.ZERO_C_IN_K)],
                               "p_kPa": [float(data["p"].min()), float(data["p"].max())],
                               "T_s_C": [float(data["T_s"].min() - ode3.ZERO_C_IN_K),
                                         float(data["T_s"].max() - ode3.ZERO_C_IN_K)]}
        results["by_location"][str(loc)] = block
        frames.append(pd.DataFrame({
            "row_id": rows.row_id.to_numpy(), "location": loc, "test_date": groups,
            "held_out_by_date": loc == TRAIN_LOCATION,
            "T_s_C": data["T_s"] - ode3.ZERO_C_IN_K, "T_a_C": data["T_a"] - ode3.ZERO_C_IN_K, "v_m_s": data["v"],
            "p_kPa": data["p"], "ignition": data["y"], "mhsit_C": mhsit - ode3.ZERO_C_IN_K, "sigma_K": sig,
            "p_ode": p_ode, "p_ode_saved_fit": p_saved, "p_logistic": p_log, "p_constant": p_const}))

    table = pd.concat(frames, ignore_index = True)
    others = table[table.location != TRAIN_LOCATION]
    pooled = score_block(others.ignition.to_numpy(), others.p_ode.to_numpy(), others.p_logistic.to_numpy(),
                         others.p_constant.to_numpy(), others.T_s_C.to_numpy() + ode3.ZERO_C_IN_K,
                         others.mhsit_C.to_numpy() + ode3.ZERO_C_IN_K, others.sigma_K.to_numpy())
    pooled["locations"] = [loc for loc in LOCATIONS if loc != TRAIN_LOCATION]
    pooled["brier_ode_saved_fit"] = brier(others.p_ode_saved_fit.to_numpy(), others.ignition.to_numpy())
    results["pooled_other_locations"] = pooled
    # Threshold offset for each (location, test date). On location 5 the spread of these held-out offsets is the
    # day-to-day scatter the model already lives with, so a location offset well outside it is a location effect.
    results["offsets_by_location_and_date"] = [
        {"location": int(loc), "test_date": date, "trials": int(len(rows)), "fires": int(rows.ignition.sum()),
         **{key: value for key, value in offset_fit(rows.T_s_C.to_numpy() + ode3.ZERO_C_IN_K,
                                                     rows.mhsit_C.to_numpy() + ode3.ZERO_C_IN_K,
                                                     rows.ignition.to_numpy(), rows.sigma_K.to_numpy()).items()
            if key in ("delta_K", "ci95_K")}}
        for (loc, date), rows in table.groupby(["location", "test_date"])]
    location1 = table[table.location == 1].assign(speed_ft_s = lambda d: (d.v_m_s * FT_PER_M).round())
    results["location1_by_speed"] = [
        {"speed_ft_s": int(speed), "trials": int(len(rows)), "fires": int(rows.ignition.sum()),
         "median_mhsit_C": float(rows.mhsit_C.median()),
         "lowest_fire_T_s_C": float(rows[rows.ignition == 1].T_s_C.min()) if rows.ignition.any() else None,
         "missed_fires_ode_5pct": int(((rows.ignition == 1) & (rows.p_ode < MISS_PROBABILITY)).sum()),
         "brier_ode": brier(rows.p_ode.to_numpy(), rows.ignition.to_numpy()), "test_dates": sorted(set(rows.test_date))}
        for speed, rows in location1.groupby("speed_ft_s")]
    in_sample = ode3.probability_rows(data5, params, kin)
    results["location5_in_sample"] = {"brier_ode": brier(in_sample, data5["y"]), "log_loss_ode": log_loss(in_sample, data5["y"])}
    results["data_rule"] = {"special_condition": "rows with any note left out", "left_out_row_ids": list(LEFT_OUT_ROW_IDS),
                            "not_scored": {str(k): v for k, v in NOT_SCORED.items()},
                            "location5_row_ids": rows5.row_id.astype(int).tolist()}
    results["model"] = {"fit": "refitted here (MAP, default ODE3 model and priors) on the clean location-5 trials",
                        "theta": full["theta"], "neg_log_posterior": full["neg_log_posterior"],
                        "converged": full["converged"],
                        "params": {k: params[k] for k in ("k_s", "k_g", "k_a", "t_g0", "b_g", "sigma")},
                        "saved_fit_params": {k: saved_params[k] for k in ("k_s", "k_g", "k_a", "t_g0", "b_g", "sigma")},
                        "constant_rate": constant_rate, "scenario": ode3.scenario_with_defaults(None)}

    table.to_csv(OUT_DIR / "trials.csv", index = False)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent = 1))
    figures(table, results, sigma)

    print("Refitted:", {k: round(v, 3) for k, v in results["model"]["params"].items()})
    print("Saved:   ", {k: round(v, 3) for k, v in results["model"]["saved_fit_params"].items()})
    header = (f"{'location':>9} {'n':>4} {'fires':>5} {'Brier':>6} {'95% CI':>15} {'skill':>6} {'logloss':>7} "
              f"{'acc50':>5} {'AUC':>5} {'miss5%':>6} {'saved':>6} {'logit':>6} {'const':>6} {'offset K':>9} "
              f"{'offset 95% CI':>17}")
    print(header)
    for name, block in list(results["by_location"].items()) + [("others", pooled)]:
        ci = block["offset"]["ci95_K"]
        ci_text = f"[{'open' if ci[0] is None else f'{ci[0]:.0f}'}, {'open' if ci[1] is None else f'{ci[1]:.0f}'}]"
        label = f"{name}{'*' if name == str(TRAIN_LOCATION) else ''}"
        auc = "  -  " if block["auc_ode"] is None else f"{block['auc_ode']:.2f}"
        saved = block.get("brier_ode_saved_fit")
        saved_text = "   -  " if saved is None else f"{saved:>6.3f}"
        print(f"{label:>9} {block['trials']:>4} {block['fires']:>5} {block['brier_ode']:>6.3f} "
              f"[{block['brier_ode_ci95'][0]:.3f}, {block['brier_ode_ci95'][1]:.3f}] "
              f"{block['brier_skill_vs_constant']:>6.2f} {block['log_loss_ode']:>7.3f} {block['accuracy_ode_50']:>5.2f} "
              f"{auc:>5} {block['missed_fires_ode_5pct']:>3}/{block['fires']:<2} {saved_text} {block['brier_logistic']:>6.3f} "
              f"{block['brier_constant']:>6.3f} {block['offset']['delta_K']:>9.0f} {ci_text:>17}")
    print("* location 5 is scored held out by test date (refitted without each date in turn). "
          "'saved' is the saved fit's weights on the same rows.")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
