
#!/usr/bin/env python3

from pathlib import Path
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(
    "/home/ddimopoulos/Paper_06_RDW_New/"
    "runs/no_los_cap/data/05b_clinical_mortality_windows"
)

INPUT_FILENAME = "mortality_windows_aligned.csv.gz"

DATASETS = ["mimic", "eicu"]

gender_categories = {}


# ============================================================
# 2. Gender analysis
# ============================================================

for dataset in DATASETS:

    path = BASE_DIR / dataset / INPUT_FILENAME

    df = pd.read_csv(
        path,
        compression="gzip",
        usecols=["patient_id", "gender"],
        dtype=str,
        keep_default_na=False
    )

    total_rows = len(df)
    total_patients = df["patient_id"].nunique()

    summary = (
        df.groupby("gender", dropna=False)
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

    gender_categories[dataset] = set(
        df["gender"].unique()
    )

    print("\n" + "=" * 90)
    print(f"{dataset.upper()} - GENDER CATEGORIES")
    print("=" * 90)

    print(f"Total patients      : {total_patients:,}")
    print(f"Total rows          : {total_rows:,}")
    print(
        f"Unique gender values: "
        f"{len(gender_categories[dataset])}"
    )

    print("\nCATEGORY DISTRIBUTION\n")

    # Display empty strings and whitespace explicitly.
    summary["gender"] = summary["gender"].map(repr)

    print(summary.to_string(index=False))

    # Check missing values.
    missing_mask = (
        df["gender"]
        .str.strip()
        .str.lower()
        .isin(["", "nan", "null", "none", "na", "n/a", "<na>"])
    )

    print(f"\nMissing gender rows: {missing_mask.sum():,}")

    print(
        "Patients with missing gender: "
        f"{df.loc[missing_mask, 'patient_id'].nunique():,}"
    )

    # Check patient-level consistency.
    inconsistent = (
        df.groupby("patient_id")["gender"]
        .nunique()
        .gt(1)
        .sum()
    )

    print(
        f"Patients with multiple gender values: "
        f"{inconsistent:,}"
    )


# ============================================================
# 3. Compare MIMIC and eICU categories
# ============================================================

mimic_gender = gender_categories["mimic"]
eicu_gender = gender_categories["eicu"]

print("\n" + "=" * 90)
print("GENDER CATEGORY COMPARISON")
print("=" * 90)

print("\nCOMMON CATEGORIES:")

for value in sorted(mimic_gender & eicu_gender):
    print(f"  {value!r}")

print("\nMIMIC-ONLY CATEGORIES:")

for value in sorted(mimic_gender - eicu_gender):
    print(f"  {value!r}")

print("\neICU-ONLY CATEGORIES:")

for value in sorted(eicu_gender - mimic_gender):
    print(f"  {value!r}")

print("\n" + "=" * 90)
print("GENDER ANALYSIS COMPLETED")
print("No data modifications performed.")
print("=" * 90)
