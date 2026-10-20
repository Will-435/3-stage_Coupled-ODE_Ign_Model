"""Clean the source-unit input table with pandas and export one CSV per fluid.

Run: python clean_data.py
The source CSV is never overwritten. Real repeated injections are retained.
Unresolved transcription conflicts are excluded, with reasons, not imputed.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TRANSCRIPTION = HERE.parent / "data/input/numerical/models_transcription"
FLUIDS = {
    "5606": "MIL-H-5606", "83282": "MIL-H-83282", "7808": "MIL-L-7808",
    "MIL-H-5606": "MIL-H-5606", "MIL-H-83282": "MIL-H-83282",
    "MIL-L-7808": "MIL-L-7808", "JP-4": "JP-4", "JP-8": "JP-8",
}
NUMERIC = ["air_velocity_ft_s", "air_temp_F", "air_pressure_psia",
           "surface_temp_F", "ignition", "ignition_delay_s"]


def clean_table(raw):
    data = raw.copy()
    required = ["trial_id", "fluid_type", "test_day", *NUMERIC[:-1]]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if data.trial_id.duplicated().any():
        raise ValueError("Repeated trial_id: source identities must be resolved first.")
    data["fluid_type"] = data.fluid_type.astype(str).str.strip().str.upper().map(FLUIDS)
    for col in NUMERIC:
        if col not in data:
            data[col] = np.nan
        data[col] = pd.to_numeric(data[col], errors="coerce")
    reasons = pd.Series("", index=data.index, dtype=str)

    def flag(mask, reason):
        reasons.loc[mask] = reasons.loc[mask] + reason + ";"

    flag(data.fluid_type.isna(), "unknown_fluid")
    for col in NUMERIC[:-1]:
        flag(data[col].isna(), f"missing_{col}")
    flag(~data.ignition.isin([0, 1]), "invalid_ignition")
    for col, low, high in [("air_velocity_ft_s", 0, 40), ("air_temp_F", 60, 900),
                           ("air_pressure_psia", 3, 25), ("surface_temp_F", 250, 1800)]:
        flag(data[col].notna() & ~data[col].between(low, high), f"check_{col}")
    notes = data.get("transcription_notes", pd.Series("", index=data.index)).fillna("")
    # A source-date typo is informational. Uncertain numerical/outcome readings are not.
    flag(notes.str.contains("uncertain_numeric|uncertain_fire_symbol|delay_on_nonfire", regex=True),
         "unresolved_transcription")
    flag((data.ignition == 0) & data.ignition_delay_s.notna(), "delay_recorded_for_nonfire")
    if "outcome_reading_method" in data:
        flag(data.outcome_reading_method == "glyph_ocr", "fire_symbol_requires_visual_review")
    flag(pd.to_datetime(data.test_day, errors="coerce").isna(), "missing_test_day")
    data["exclusion_reason"] = reasons.str.rstrip(";")
    # Source F is absolute temperature; subtract 32 before multiplying by 5/9.
    data["surface_temp_C"] = (data.surface_temp_F - 32) * 5 / 9
    data["air_temp_C"] = (data.air_temp_F - 32) * 5 / 9
    data["air_velocity_m_s"] = data.air_velocity_ft_s * 0.3048
    data["air_pressure_kPa"] = data.air_pressure_psia * 6.894757293
    data["log_air_pressure"] = np.log(data.air_pressure_kPa)
    for col in ["apparatus", "injection_mode", "injection_location", "heating_method", "bleed_air_flow", "duct_configuration", "orientation"]:
        if col not in data:
            data[col] = "unknown"
        data[col] = data[col].fillna("unknown").astype(str)
    if "baffle_present" not in data:
        data["baffle_present"] = 0
    data["baffle_present"] = pd.to_numeric(data.baffle_present, errors="raise").astype(int)
    # Date groups span page breaks, so continuation pages never leak across the split.
    data["test_group"] = data.test_day.astype(str)
    data["scenario"] = data[["apparatus", "injection_mode", "injection_location",
                             "heating_method", "bleed_air_flow", "duct_configuration", "orientation", "baffle_present"]].astype(str).agg("__".join, axis=1)
    good = data[data.exclusion_reason == ""].copy()
    good["ignition"] = good.ignition.astype(int)
    return good, data[data.exclusion_reason != ""].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TRANSCRIPTION / "insanedoc_input.csv")
    parser.add_argument("--output", type=Path, default=TRANSCRIPTION / "cleaned")
    args = parser.parse_args()
    raw = pd.read_csv(args.input, dtype={"fluid_type": str})
    clean, excluded = clean_table(raw)
    args.output.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output / "all_fluids.csv", index=False)
    excluded.to_csv(args.output / "excluded_rows.csv", index=False)
    counts = []
    for fluid in sorted(set(FLUIDS.values())):
        subset = clean[clean.fluid_type == fluid]
        subset.to_csv(args.output / f"{fluid}.csv", index=False)
        counts.append({"fluid_type": fluid, "trials": len(subset),
                       "fires": int(subset.ignition.sum()), "test_days": subset.test_group.nunique()})
    summary = {"input_rows": len(raw), "clean_rows": len(clean), "excluded_rows": len(excluded),
               "by_fluid": counts,
               "extraction": "Provisional transcription of historical scanned tables; flags are not full visual certification."}
    (args.output / "cleaning_summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(counts).to_string(index=False))
    print(f"Cleaned {len(clean)} / {len(raw)} rows; {len(excluded)} retained separately for review.")


if __name__ == "__main__":
    main()
