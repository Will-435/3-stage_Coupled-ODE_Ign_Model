"""Export the full annotated DataFrame and assignment provenance as JSON."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data/plot_corr_cov_files"))
from plot_common import INPUT_WORKBOOK, JSON_OUTPUT, clean_trials, save_json


def main():
    df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
    df, excluded = clean_trials(df)
    folder = JSON_OUTPUT / "nominal_settings"
    save_json(folder / "annotated_trials.json", {"trials": df.to_dict("records"),
                                               "invalid_row_ids": excluded["row_id"].tolist()})
    save_json(folder / "assignment_summary.json", {
        "retained_trials": len(df), "invalid_trials": len(excluded),
        "assignment_status_counts": df["nominal_assignment_status"].value_counts().to_dict(),
        "velocity_status_counts": df["nominal_velocity_status"].value_counts().to_dict(),
        "air_temperature_status_counts": df["nominal_air_temp_status"].value_counts().to_dict(),
        "pressure_status_counts": df["nominal_pressure_status"].value_counts().to_dict(),
        "review_flag_row_ids": df.loc[df["nominal_review_flag"], "row_id"].tolist(),
        "source_workbook_edited": False,
    })
    save_json(folder / "assignment_rules.json", {
        "simple_duct": {"velocity_targets_ftps": [1, 2, 4, 6, 8], "air_temperature_f": 120,
                        "pressure_psia": 14.4, "flow_rate_ml_s": 8, "injection_duration_s": 5,
                        "source": "INSANEDOC Section 4.1 / Table 4; PDF pages 67 and 73",
                        "velocity_assignment": "Unique nearest target within 0.5 ft/s; ties and far values unassigned",
                        "air_temperature_review_offset_f": 25,
                        "review_limit_meaning": "Analyst flag, not measurement uncertainty; documented nominal target retained despite drift"},
        "high_realism": {"source": "Tables 7--9, PDF pages 87--89",
                         "status": "Candidate nearest levels only; requires experimental-series verification before nominal grouping",
                         "special_cases": ["Explicit 20 fps heading overrides candidate target but measurement conflict remains flagged",
                                           "No-bleed-air temperature sweep is not snapped to 120/300/600 F"]},
        "unknowns": {"nominal_surface_temp_f": "Unavailable: 50 F step size does not define absolute commanded temperatures",
                     "nominal_fluid_temp_f": "Unavailable in source workbook",
                     "fire_ignite_and_ignition_delay": "Measured outcomes, not nominal input settings"},
        "graph_coordinates": "Measured minimum surface temperature versus nominal velocity; actual readings retained separately",
        "curves": "Connected observed minima; descriptive piecewise-linear T_min(V), not a calibrated ignition probability or safety threshold",
    })
    print(f"Nominal columns added to {len(df)} trials; {int(df.nominal_group_eligible.sum())} simple-duct trials eligible for nominal grouping.")


if __name__ == "__main__":
    main()
