
#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(
    "/home/ddimopoulos/Paper_06_RDW_New/"
    "runs/no_los_cap/data/05b_clinical_mortality_windows"
)

INPUT_FILENAME = "mortality_windows_aligned.csv.gz"

DATASETS = ["mimic", "eicu"]

race_categories = {}

# ============================================================
# Race analysis
# ============================================================

for dataset in DATASETS:

    path = BASE_DIR / dataset / INPUT_FILENAME

    df = pd.read_csv(
        path,
        compression="gzip",
        usecols=["patient_id", "race"],
        dtype=str,
        keep_default_na=False
    )

    total_rows = len(df)
    total_patients = df["patient_id"].nunique()

    summary = (
        df.groupby("race", dropna=False)
        .agg(
            Patients=("patient_id", "nunique"),
            Rows=("patient_id", "size")
        )
        .reset_index()
    )

    summary["Patients_%"] = (
        100 * summary["Patients"] / total_patients
    ).round(2)

    summary["Rows_%"] = (
        100 * summary["Rows"] / total_rows
    ).round(2)

    summary = summary.sort_values(
        "Patients",
        ascending=False
    )

    race_categories[dataset] = set(df["race"].unique())

    print("\n" + "=" * 90)
    print(f"{dataset.upper()} - RACE CATEGORIES")
    print("=" * 90)

    print(f"Total patients    : {total_patients:,}")
    print(f"Total rows        : {total_rows:,}")
    print(f"Unique race values: {len(race_categories[dataset])}")

    print("\nCATEGORY DISTRIBUTION\n")

    # Display empty strings and whitespace explicitly.
    summary["race"] = summary["race"].map(repr)

    print(summary.to_string(index=False))

    # Check patient-level consistency.
    inconsistent = (
        df.groupby("patient_id")["race"]
        .nunique()
        .gt(1)
        .sum()
    )

    print(f"\nPatients with multiple race values: {inconsistent:,}")


# ============================================================
# Compare MIMIC and eICU categories
# ============================================================

mimic_race = race_categories["mimic"]
eicu_race = race_categories["eicu"]

print("\n" + "=" * 90)
print("RACE CATEGORY COMPARISON")
print("=" * 90)

print("\nCOMMON CATEGORIES:")

for value in sorted(mimic_race & eicu_race):
    print(f"  {value!r}")

print("\nMIMIC-ONLY CATEGORIES:")

for value in sorted(mimic_race - eicu_race):
    print(f"  {value!r}")

print("\nEICU-ONLY CATEGORIES:")

for value in sorted(eicu_race - mimic_race):
    print(f"  {value!r}")

print("\n" + "=" * 90)
print("RACE ANALYSIS COMPLETED")
print("No data modifications performed.")
print("=" * 90)
