"""Shared data split, design matrices, diagnostics and matplotlib outputs.

The three separate model scripts own their statistical computation. This module
keeps their validation and plotted operating conditions identical.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mdm-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
TRANSCRIPTION = DATA / "input/numerical/models_transcription"
RESULTS = DATA / "output/numerical/models"
FIGURES = DATA / "output/visual/models"
ENV = ["air_velocity_m_s", "air_temp_C", "log_air_pressure"]
CATEGORIES = ["fluid_type", "scenario"]
SEED = 2026


def arguments(description, method):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=TRANSCRIPTION / "cleaned/all_fluids.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / method)
    parser.add_argument("--figures", type=Path, default=FIGURES / method, help="Folder for the PNG figures")
    parser.add_argument("--fluid", help="Optional fluid, e.g. JP-8 or MIL-H-5606")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", type=int, default=100, help="Whole-day bootstrap replicates (frequentist scripts)")
    return parser


def load_and_split(args):
    if not args.data.exists():
        raise FileNotFoundError(f"Run clean_data.py first: {args.data}")
    data = pd.read_csv(args.data).sort_values("trial_id").reset_index(drop=True)
    if args.fluid:
        data = data[data.fluid_type == args.fluid].reset_index(drop=True)
    if len(data) < 30 or data.ignition.nunique() < 2 or data.test_group.nunique() < 4:
        raise ValueError("Need both outcomes, at least 30 trials and four independent day groups.")
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.2, random_state=args.seed)
    for train_index, test_index in splitter.split(data, data.ignition, data.test_group):
        train, test = data.iloc[train_index].copy(), data.iloc[test_index].copy()
        if (train.ignition.nunique() == test.ignition.nunique() == 2
                and set(test.fluid_type) <= set(train.fluid_type)
                and set(test.scenario) <= set(train.scenario)):
            break
    else:
        raise ValueError("Cannot construct a grouped holdout with both outcomes and represented fluids.")
    assert set(train.test_group).isdisjoint(test.test_group)
    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    metadata = {"data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                "seed": args.seed, "fluid_filter": args.fluid, "training_rows": len(train),
                "test_rows": len(test), "training_days": sorted(train.test_group.unique().tolist()),
                "test_days": sorted(test.test_group.unique().tolist()),
                "input_status": "Provisional transcription; exploratory model comparison.",
                "validation": "One held-out split by experimental day; tuning uses training days only."}
    return data, train, test, metadata


class Design:
    """Standardised linear terms or small, centred cubic B-spline bases."""
    def __init__(self, gam=False):
        self.gam = gam

    def fit(self, data):
        self.scaler = StandardScaler().fit(data[["surface_temp_C", *ENV]])
        self.encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        self.encoder.fit(data[CATEGORIES])
        self.parts = []
        self.names = ["intercept", "surface_temp_C (standardised)"]
        self.penalty_blocks = []
        cursor = 2
        for col in ENV:
            if self.gam and data[col].nunique() >= 4:
                transform = SplineTransformer(n_knots=4, degree=3, include_bias=False,
                                              knots="quantile", extrapolation="linear")
                values = transform.fit_transform(data[[col]])
                mean = values.mean(axis=0)
                self.parts.append((col, transform, mean))
                self.names.extend(f"{col} spline {j}" for j in range(values.shape[1]))
                self.penalty_blocks.append((cursor, cursor + values.shape[1]))
                cursor += values.shape[1]
            else:
                self.parts.append((col, None, None))
                self.names.append(f"{col} (standardised)")
                cursor += 1
        self.names += self.encoder.get_feature_names_out(CATEGORIES).tolist()
        self.dimension = len(self.names)
        return self

    def transform(self, data):
        scaled = self.scaler.transform(data[["surface_temp_C", *ENV]])
        pieces = [np.ones((len(data), 1)), scaled[:, :1]]
        for j, (col, transform, mean) in enumerate(self.parts):
            pieces.append(transform.transform(data[[col]]) - mean if transform else scaled[:, j+1:j+2])
        pieces.append(self.encoder.transform(data[CATEGORIES]))
        return np.column_stack(pieces)

    def penalty(self, strength):
        matrix = np.eye(self.dimension) * strength
        matrix[0, 0] = 0  # Never penalise the intercept.
        if self.gam:
            for start, stop in self.penalty_blocks:
                difference = np.diff(np.eye(stop-start), n=2, axis=0)
                matrix[start:stop, start:stop] = strength * (difference.T @ difference + .01*np.eye(stop-start))
        return matrix


def penalised_objective(beta, X, y, penalty):
    eta = X @ beta
    value = np.logaddexp(0, eta).sum() - y @ eta + .5 * beta @ penalty @ beta
    gradient = X.T @ (expit(eta) - y) + penalty @ beta
    return float(value), gradient


def fit_penalised(data, strength, gam=False, design=None):
    design = design or Design(gam).fit(data)
    X, y = design.transform(data), data.ignition.to_numpy()
    bounds = [(None, None)] * X.shape[1]
    bounds[1] = (1e-6, None)  # An explicitly monotone surface-temperature transition.
    result = minimize(penalised_objective, np.zeros(X.shape[1]),
                      args=(X, y, design.penalty(strength)), jac=True,
                      method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6})
    if not result.success:
        raise RuntimeError(f"Optimisation failed: {result.message}")
    return design, result.x


def choose_penalty(train, gam=False):
    folds = min(3, train.test_group.nunique())
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    rows = []
    for strength in [.1, 1., 10., 100.]:
        losses = []
        for a, b in splitter.split(train, train.ignition, train.test_group):
            if train.iloc[a].ignition.nunique() < 2:
                continue
            design, beta = fit_penalised(train.iloc[a], strength, gam)
            pred = expit(design.transform(train.iloc[b]) @ beta)
            losses.append(log_loss(train.iloc[b].ignition, pred, labels=[0, 1]))
        if not losses:
            raise ValueError("Grouped tuning has no valid folds.")
        rows.append({"penalty": strength, "grouped_cv_log_loss": float(np.mean(losses))})
    results = pd.DataFrame(rows)
    return float(results.loc[results.grouped_cv_log_loss.idxmin(), "penalty"]), results


def curve_grid(train):
    """Use an actual observed operating point for each fluid's most common scenario."""
    grids, neighbours = [], {}
    for fluid, group in train.groupby("fluid_type", sort=True):
        scenario = group.scenario.value_counts().index[0]
        same = group[group.scenario == scenario].copy()
        # Choose one observed combination near the scenario medians, not synthetic marginal medians.
        values = same[ENV].to_numpy()
        distance = (((values - np.median(values, axis=0)) / np.maximum(values.std(axis=0), .1))**2).sum(axis=1)
        reference = same.iloc[np.argmin(distance)].copy()
        grid = pd.DataFrame([reference.to_dict()] * 180)
        grid["surface_temp_C"] = np.linspace(same.surface_temp_C.min(), same.surface_temp_C.max(), 180)
        grid["curve_id"] = fluid
        grid["plot_row"] = np.arange(len(grid))
        grid["reference_trial_id"] = reference.trial_id
        grid["test_group"] = "NEW_DAY_FOR_PREDICTION"
        grids.append(grid)
        neighbours[fluid] = same.iloc[np.argsort(distance)[:min(30, len(same))]]
    return pd.concat(grids, ignore_index=True), neighbours


def day_bootstrap(train, grid, strength, gam, count, seed, design):
    if count < 1:
        return None
    generator = np.random.default_rng(seed)
    days = train.test_group.unique()
    draws = []
    for k in range(count):
        sampled = generator.choice(days, size=len(days), replace=True)
        sample = pd.concat([train[train.test_group == day] for day in sampled], ignore_index=True)
        # Freeze the feature map from training, including category names.
        _, beta = fit_penalised(sample, strength, gam, design=design)
        draws.append(expit(design.transform(grid) @ beta))
    return np.asarray(draws)


def calibration(y, p):
    frame = pd.DataFrame({"observed": np.asarray(y), "predicted": np.asarray(p)})
    frame["bin"] = pd.cut(frame.predicted, np.linspace(0, 1, 9), include_lowest=True)
    result = frame.groupby("bin", observed=True).agg(predicted=("predicted", "mean"),
                    observed=("observed", "mean"), count=("observed", "size")).reset_index(drop=True)
    return result


def save_outputs(args, method, train, test, metadata, predictions, grid, curve_predictions,
                 neighbours, curve_draws=None, interval_label=None):
    metrics = {**metadata, "method": method,
               "log_loss": float(log_loss(test.ignition, predictions, labels=[0, 1])),
               "brier_score": float(brier_score_loss(test.ignition, predictions)),
               "roc_auc": float(roc_auc_score(test.ignition, predictions)),
               "uncertainty": interval_label or "No interval requested"}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    test_output = test[["trial_id", "fluid_type", "test_group", "ignition"]].copy()
    test_output["predicted_probability"] = predictions
    test_output.to_csv(args.output / "heldout_predictions.csv", index=False)
    result = grid[["curve_id", "plot_row", "fluid_type", "scenario", "reference_trial_id",
                   "surface_temp_C", "air_velocity_m_s", "air_temp_C", "air_pressure_kPa"]].copy()
    result["probability"] = curve_predictions
    if curve_draws is not None:
        result["lower_95"] = np.quantile(curve_draws, .025, axis=0)
        result["upper_95"] = np.quantile(curve_draws, .975, axis=0)
    result.to_csv(args.output / "probability_curves.csv", index=False)
    thresholds = []
    for fluid, subset in result.groupby("curve_id", sort=True):
        for target in [.1, .5, .9]:
            inside = subset.probability.min() <= target <= subset.probability.max()
            value = float(np.interp(target, subset.probability, subset.surface_temp_C)) if inside else None
            thresholds.append({"fluid_type": fluid, "ignition_probability": target,
                               "temperature_C": value,
                               "status": "crossing_within_plotted_temperature_span" if inside else "outside_span_not_reported",
                               "interpretation": "Model quantile; not historical MHSIT or an established safety limit."})
    pd.DataFrame(thresholds).to_csv(args.output / "thresholds.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.subplots_adjust(top=.82, bottom=.09, hspace=.55, wspace=.32)
    for ax, (fluid, subset) in zip(axes.flat, result.groupby("curve_id", sort=True)):
        ax.plot(subset.surface_temp_C, subset.probability, color="#175b8e", linewidth=2)
        if "lower_95" in subset:
            ax.fill_between(subset.surface_temp_C, subset.lower_95, subset.upper_95, color="#175b8e", alpha=.18)
        nearby = neighbours[fluid]
        ax.scatter(nearby.surface_temp_C, nearby.ignition, s=12, c="#c65d32", alpha=.45, label="Nearby trials")
        ref = subset.iloc[0]
        ax.set(title=f"{fluid}\nV={ref.air_velocity_m_s:.2f} m/s, air={ref.air_temp_C:.0f} C, P={ref.air_pressure_kPa:.0f} kPa",
               xlabel="Initial surface temperature (C)", ylabel="Ignition probability", ylim=(-.04, 1.04))
        ax.grid(alpha=.15)
    for ax in list(axes.flat)[result.curve_id.nunique():]:
        ax.axis("off")
    fig.suptitle(f"{method}: conditional probability curves\n{interval_label or 'Point estimates'}\nNearby trial markers have varying environmental conditions", fontsize=13, y=.98)
    fig.savefig(args.figures / "probability_curves.png", dpi=180)
    plt.close(fig)
    cal = calibration(test.ignition, predictions)
    cal.to_csv(args.output / "calibration.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].plot(cal.predicted, cal.observed, "o-", color="#175b8e")
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed ignition fraction",
                xlim=(0, 1), ylim=(0, 1), title="Held-out day calibration")
    for value, name in [(0, "No fire"), (1, "Fire")]:
        axes[1].hist(np.asarray(predictions)[test.ignition.to_numpy() == value], bins=np.linspace(0, 1, 16), alpha=.5, label=name)
    axes[1].set(xlabel="Predicted ignition probability", ylabel="Held-out trials", title=f"Brier={metrics['brier_score']:.3f}; log loss={metrics['log_loss']:.3f}")
    axes[1].legend()
    fig.savefig(args.figures / "validation.png", dpi=180)
    plt.close(fig)
    print(f"{method}: held-out log loss={metrics['log_loss']:.4f}, Brier={metrics['brier_score']:.4f}")
    return metrics
