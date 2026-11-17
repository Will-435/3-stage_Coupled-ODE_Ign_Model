"""
Finds the nominal (set-point) value of every independently varied ventilation variable in the INSANEDOC Appendix A
data, using a k-nearest-neighbours classifier.

The report (Johnson, Roth and Moussa, AFWAL-TR-88-2101, 1988) says which variables the testers set. Table 5, the
High Realism Test Matrix (PDF page 80), and Table 3, the Simple Duct Test Matrix (PDF page 68), give their levels:
    air velocity     0 to 8 ft/s sweeps (0, 1, 2, 4, 6, 8), 11 ft/s for ram simulation and baffle tests
    air pressure     5, 10 and 14.4 psia (altitude simulation), 14.4 and 20 psia (ram simulation)
    air temperature  120, 300 and 600 F (the one no-bleed-air-flow run, listed at "480/600 F", drifted from
                     593 to 482 F and is treated as 600 F, as the transcription does)
A run is one step-down search at fixed set points, so groups are found per run, from the run's mean measured value,
and every injection in the run inherits its run's group. Measured values scatter around the set points (air
temperature drifts by up to 50 F within a run), so each run is assigned in three steps:
    1. Seeds: runs whose mean lies within a small tolerance of a documented level are labelled with that level.
    2. KNN: a k-nearest-neighbours classifier trained on the seeds labels every run from its nearest seeded runs.
    3. Runs further than a maximum distance from every documented level are "unlisted" and grouped by their own
       rounded value (for example the few runs at 19 to 26 ft/s).
Each group is then given one nominal value: the most common np.round() integer of its measured injection values.

Usage, from this folder:  python nominal_values.py [--input path/to/appendixA_clean.csv]
Writes output/numerical/appendixA_nominal.csv and output/numerical/nominal_groups.csv.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier


HERE = Path(__file__).resolve().parent
INPUT_CANDIDATES = [HERE.parent / "GAM method 1" / "data" / "input" / "numerical" / "appendixA_clean.csv",
                    HERE.parent / "data" / "input" / "numerical" / "appendixA_clean.csv"]
OUTPUT_FOLDER = HERE / "output" / "numerical"
ROWS_FILE = "appendixA_nominal.csv"
GROUPS_FILE = "nominal_groups.csv"

# Set points from the report's test matrices (Table 5, PDF page 80; Table 3, PDF page 68).
DOCUMENTED_LEVELS = {
    "vel_fts": [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 11.0],
    "air_press_psia": [5.0, 10.0, 14.4, 20.0],
    "air_temp_F": [120.0, 300.0, 600.0],
}
VARIABLE_NAMES = {"vel_fts": "Air velocity (ft/s)", "air_press_psia": "Air pressure (psia)", "air_temp_F": "Air temperature (F)"}
# The nominal columns the transcription already carries, used only to check the KNN groups.
TRANSCRIPTION_NOMINALS = {"vel_fts": "vel_nominal_fts", "air_press_psia": "press_nominal_psia", "air_temp_F": "air_temp_nominal_F"}

# A run seeds a level when its mean lies within max(absolute, relative x level) of it. Measured scatter grows with the
# set point (about 0.1 ft/s at 1 ft/s but 0.9 ft/s at 11 ft/s), hence the relative part.
SEED_ABSOLUTE = {"vel_fts": 0.2, "air_press_psia": 0.3, "air_temp_F": 25.0}
SEED_RELATIVE = 0.05
# Runs further than this from every documented level are not forced onto one.
MAX_DISTANCE = {"vel_fts": 4.5, "air_press_psia": 3.0, "air_temp_F": 150.0}
NEIGHBOURS = 5
UNLISTED = "unlisted"


def find_input(path: str | None) -> Path:
    """
    The Appendix A CSV: the path given, or the first default location that exists.

    INPUTS:
        * path: path from the command line, or None

    OUTPUTS:
        * Path to the CSV
    """
    if path is not None:
        return Path(path)
    for candidate in INPUT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise SystemExit(f"appendixA_clean.csv not found in {[str(candidate) for candidate in INPUT_CANDIDATES]}. Use --input.")


def seed_tolerance(variable: str, level: float) -> float:
    """
    Distance within which a measured value seeds a documented level.

    INPUTS:
        * variable: column name
        * level: documented set point

    OUTPUTS:
        * tolerance in the variable's units
    """
    return max(SEED_ABSOLUTE[variable], SEED_RELATIVE * abs(level))


def knn_groups(values: pd.Series, variable: str) -> pd.Series:
    """
    Documented set point of every run (or "unlisted"), from a KNN classifier trained on the seeded runs.

    INPUTS:
        * values: mean measured value of each run for one variable, indexed by run_id
        * variable: column name

    OUTPUTS:
        * Series of set points as strings, aligned with values
    """
    levels = np.array(DOCUMENTED_LEVELS[variable])
    measured = values.to_numpy(dtype = float)
    nearest_level = levels[np.abs(measured[:, None] - levels[None, :]).argmin(axis = 1)]
    seeded = np.abs(measured - nearest_level) <= np.array([seed_tolerance(variable, level) for level in nearest_level])

    classifier = KNeighborsClassifier(n_neighbors = NEIGHBOURS)
    classifier.fit(measured[seeded, None], nearest_level[seeded].astype(str))
    groups = pd.Series(classifier.predict(measured[:, None]), index = values.index)

    unlisted = np.abs(measured - nearest_level) > MAX_DISTANCE[variable]
    groups[unlisted] = UNLISTED
    return groups


def most_common_integer(values: pd.Series) -> int:
    """
    The most common np.round() integer of a group's values. Ties go to the one nearest the group median.

    INPUTS:
        * values: measured values of one group

    OUTPUTS:
        * integer
    """
    counts = pd.Series(np.round(values.to_numpy(dtype = float)).astype(int)).value_counts()
    tied = counts[counts == counts.max()].index.to_numpy()
    return int(tied[np.abs(tied - values.median()).argmin()])


def assign_nominals(frame: pd.DataFrame, variable: str) -> tuple[pd.Series, pd.Series]:
    """
    KNN group and nominal integer of every row for one variable. Groups are found per run and copied to the run's
    injections. Unlisted runs are grouped by their own rounded mean value.

    INPUTS:
        * frame: Appendix A rows
        * variable: column name

    OUTPUTS:
        * group label per row
        * nominal integer per row
    """
    run_means = frame.groupby("run_id")[variable].mean()
    run_groups = knn_groups(run_means, variable)
    unlisted = run_groups == UNLISTED
    run_groups[unlisted] = UNLISTED + " " + np.round(run_means[unlisted]).astype(int).astype(str)
    groups = frame["run_id"].map(run_groups)
    nominal_of_group = {group: most_common_integer(frame.loc[groups == group, variable]) for group in groups.unique()}
    return groups, groups.map(nominal_of_group)


def summarise(frame: pd.DataFrame, variable: str) -> pd.DataFrame:
    """
    One row per group: documented level, nominal integer, counts, spread of the measured values and agreement with
    the nominal value the transcription already records.

    INPUTS:
        * frame: rows with the group and nominal columns added
        * variable: column name

    OUTPUTS:
        * DataFrame
    """
    group_column, nominal_column = f"{variable}_group", f"{variable}_nominal"
    transcription = frame[TRANSCRIPTION_NOMINALS[variable]]
    rows = []
    for group, block in frame.groupby(group_column, sort = False):
        documented = None if group.startswith(UNLISTED) else float(group)
        agrees = (np.abs(transcription.loc[block.index] - documented) < 1e-9).mean() if documented is not None else np.nan
        rows.append({"variable": variable, "group": group, "documented_level": documented,
                     "nominal_integer": int(block[nominal_column].iloc[0]), "n_injections": len(block),
                     "n_runs": block["run_id"].nunique(), "measured_min": block[variable].min(),
                     "measured_max": block[variable].max(), "measured_mean": block[variable].mean(),
                     "measured_sd": block[variable].std(), "share_matching_transcription_nominal": agrees})
    table = pd.DataFrame(rows)
    return table.sort_values("measured_mean").reset_index(drop = True)


def main() -> None:
    """
    Command line entry point.
    """
    parser = argparse.ArgumentParser(description = "Find nominal values of the varied ventilation variables with KNN.")
    parser.add_argument("--input", help = "path to appendixA_clean.csv")
    arguments = parser.parse_args()

    input_path = find_input(arguments.input)
    frame = pd.read_csv(input_path)
    summaries = []
    for variable in DOCUMENTED_LEVELS:
        frame[f"{variable}_group"], frame[f"{variable}_nominal"] = assign_nominals(frame, variable)
        summaries.append(summarise(frame, variable))
    groups = pd.concat(summaries, ignore_index = True)

    OUTPUT_FOLDER.mkdir(parents = True, exist_ok = True)
    frame.to_csv(OUTPUT_FOLDER / ROWS_FILE, index = False)
    groups.to_csv(OUTPUT_FOLDER / GROUPS_FILE, index = False)

    print(f"Read {len(frame)} injections in {frame['run_id'].nunique()} runs from {input_path}")
    for variable, block in groups.groupby("variable", sort = False):
        print(f"\n{VARIABLE_NAMES[variable]}")
        print(block[["group", "nominal_integer", "n_injections", "n_runs", "measured_min", "measured_max",
                     "share_matching_transcription_nominal"]].round(2).to_string(index = False))
    print(f"\nWrote {OUTPUT_FOLDER / ROWS_FILE} and {OUTPUT_FOLDER / GROUPS_FILE}")


if __name__ == "__main__":
    main()
