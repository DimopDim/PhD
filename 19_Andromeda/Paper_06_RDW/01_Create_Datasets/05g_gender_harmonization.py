#!/usr/bin/env python3

from pathlib import Path
import json
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(
    "/home/ddimopoulos/Paper_06_RDW_New/"
    "runs/no_los_cap/data/05b_clinical_mortality_windows"
)

INPUT_FILENAME = "mortality_windows_harmonized.csv.gz"

DICTIONARY_PATH = BASE_DIR / "gender_dictionary.json"

DATASETS = ["mimic", "eicu"]

GENDER_CATEGORIES = ["M", "F"]

MAPPINGS = {
    "mimic": {
        "M": "M",
        "F": "F"
    },
    "eicu": {
        "M": "M",
        "F": "F",
        "": None
    }
}


# ============================================================
# 2. Validate gender values
# ============================================================

def validate_gender(dataset):

    input_path = BASE_DIR / dataset / INPUT_FILENAME

    df = pd.read_csv(
        input_path,
        compression="gzip",
        usecols=["patient_id", "gender"],
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )

    mapping = MAPPINGS[dataset]

    observed_categories = set(df["gender"].unique())

    unmapped_categories = (
        observed_categories - set(mapping.keys())
    )

    if unmapped_categories:

        raise ValueError(
            f"{dataset}: Unmapped gender categories: "
            f"{sorted(unmapped_categories)}"
        )

    harmonized_gender = df["gender"].map(mapping)

    missing_mask = harmonized_gender.isna()

    inconsistent_patients = (
        df.groupby("patient_id")["gender"]
        .nunique()
        .gt(1)
        .sum()
    )

    if inconsistent_patients > 0:

        raise ValueError(
            f"{dataset}: Inconsistent gender values."
        )

    print("\n" + "=" * 75)
    print(f"{dataset.upper()} - GENDER VALIDATION")
    print("=" * 75)

    print(f"Rows                 : {len(df):,}")
    print(f"Patients             : {df['patient_id'].nunique():,}")
    print(f"Original categories  : {sorted(observed_categories)}")
    print(f"Unmapped categories  : {len(unmapped_categories)}")
    print(f"Missing gender rows  : {missing_mask.sum():,}")

    print(
        "Patients with missing gender: "
        f"{df.loc[missing_mask, 'patient_id'].nunique():,}"
    )

    print(f"Inconsistent patients: {inconsistent_patients}")

    print("\nGender distribution:")

    summary = (
        df.assign(
            gender=harmonized_gender.fillna("MISSING")
        )
        .groupby("gender")
        .agg(
            Patients=("patient_id", "nunique"),
            Rows=("patient_id", "size")
        )
    )

    print(summary.to_string())


# ============================================================
# 3. Save gender dictionary
# ============================================================

def save_dictionary():

    dictionary = {

        "variable": "gender",

        "reference_dataset": "MIMIC-IV",

        "external_dataset": "eICU-CRD",

        "categories": GENDER_CATEGORIES,

        "mimic_mapping": MAPPINGS["mimic"],

        "eicu_mapping": MAPPINGS["eicu"],

        "missing_value_policy": "preserve",

        "unknown_category_policy": "raise_error",

        "one_hot_columns": [
            "gender_M",
            "gender_F"
        ],

        "one_hot_mapping": {
            "M": [1, 0],
            "F": [0, 1],
            "MISSING": [0, 0]
        },

        "one_hot_encoded": False
    }

    with open(
        DICTIONARY_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            dictionary,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nDictionary saved: {DICTIONARY_PATH}")


# ============================================================
# 4. Main
# ============================================================

def main():

    for dataset in DATASETS:

        validate_gender(dataset)

    save_dictionary()

    print("\n" + "=" * 75)
    print("GENDER VALIDATION COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("Common gender vocabulary : OK")
    print("Missing values           : Preserved")
    print("Original datasets        : Unchanged")
    print("One-hot encoding         : Not applied")


if __name__ == "__main__":
    main()