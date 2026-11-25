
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

INPUT_FILENAME = "mortality_windows_aligned.csv.gz"
OUTPUT_FILENAME = "mortality_windows_harmonized.csv.gz"

DICTIONARY_PATH = BASE_DIR / "race_dictionary.json"

DATASETS = ["mimic", "eicu"]


# ============================================================
# 2. Common race vocabulary
# ============================================================

RACE_CATEGORIES = [
    "WHITE",
    "BLACK",
    "ASIAN",
    "HISPANIC_LATINO",
    "NATIVE_AMERICAN",
    "OTHER_UNKNOWN"
]


# ============================================================
# 3. MIMIC race groups
# ============================================================

MIMIC_GROUPS = {

    "WHITE": [
        "WHITE",
        "WHITE - BRAZILIAN",
        "WHITE - EASTERN EUROPEAN",
        "WHITE - OTHER EUROPEAN",
        "WHITE - RUSSIAN"
    ],

    "BLACK": [
        "BLACK/AFRICAN",
        "BLACK/AFRICAN AMERICAN",
        "BLACK/CAPE VERDEAN",
        "BLACK/CARIBBEAN ISLAND"
    ],

    "ASIAN": [
        "ASIAN",
        "ASIAN - ASIAN INDIAN",
        "ASIAN - CHINESE",
        "ASIAN - KOREAN",
        "ASIAN - SOUTH EAST ASIAN"
    ],

    "HISPANIC_LATINO": [
        "HISPANIC OR LATINO",
        "HISPANIC/LATINO - CENTRAL AMERICAN",
        "HISPANIC/LATINO - COLUMBIAN",
        "HISPANIC/LATINO - CUBAN",
        "HISPANIC/LATINO - DOMINICAN",
        "HISPANIC/LATINO - GUATEMALAN",
        "HISPANIC/LATINO - HONDURAN",
        "HISPANIC/LATINO - MEXICAN",
        "HISPANIC/LATINO - PUERTO RICAN",
        "HISPANIC/LATINO - SALVADORAN"
    ],

    "NATIVE_AMERICAN": [
        "AMERICAN INDIAN/ALASKA NATIVE"
    ],

    "OTHER_UNKNOWN": [
        "MULTIPLE RACE/ETHNICITY",
        "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER",
        "OTHER",
        "PATIENT DECLINED TO ANSWER",
        "PORTUGUESE",
        "SOUTH AMERICAN",
        "UNABLE TO OBTAIN",
        "UNKNOWN"
    ]
}


# ============================================================
# 4. Generate MIMIC mapping
# ============================================================

MIMIC_MAPPING = {
    original_value: common_category
    for common_category, original_values
    in MIMIC_GROUPS.items()
    for original_value in original_values
}


# ============================================================
# 5. eICU mapping
# ============================================================

EICU_MAPPING = {

    "Caucasian": "WHITE",

    "African American": "BLACK",

    "Asian": "ASIAN",

    "Hispanic": "HISPANIC_LATINO",

    "Native American": "NATIVE_AMERICAN",

    "Other/Unknown": "OTHER_UNKNOWN",

    "": "OTHER_UNKNOWN"
}


MAPPINGS = {
    "mimic": MIMIC_MAPPING,
    "eicu": EICU_MAPPING
}


# ============================================================
# 6. Save common dictionary
# ============================================================

def save_dictionary():

    dictionary = {

        "variable": "race",

        "reference_dataset": "MIMIC-IV",

        "external_dataset": "eICU-CRD",

        "categories": RACE_CATEGORIES,

        "category_ids": {
            category: idx
            for idx, category in enumerate(RACE_CATEGORIES)
        },

        "mimic_mapping": MIMIC_MAPPING,

        "eicu_mapping": EICU_MAPPING,

        "unknown_category_policy": "raise_error",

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
# 7. Race distribution
# ============================================================

def race_distribution(df):

    summary = (
        df.groupby("race", dropna=False)
        .agg(
            Patients=("patient_id", "nunique"),
            Rows=("patient_id", "size")
        )
        .reindex(RACE_CATEGORIES, fill_value=0)
    )

    summary["Patients_%"] = (
        100 * summary["Patients"]
        / df["patient_id"].nunique()
    ).round(2)

    summary["Rows_%"] = (
        100 * summary["Rows"] / len(df)
    ).round(2)

    return summary


# ============================================================
# 8. Harmonize dataset
# ============================================================

def harmonize_dataset(dataset):

    input_path = BASE_DIR / dataset / INPUT_FILENAME

    print("\n" + "=" * 80)
    print(f"{dataset.upper()} - RACE HARMONIZATION")
    print("=" * 80)

    df = pd.read_csv(
        input_path,
        compression="gzip",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )

    original_shape = df.shape
    original_columns = df.columns.tolist()

    original_race = df["race"].copy()

    mapping = MAPPINGS[dataset]

    # --------------------------------------------------------
    # Check that all original categories have a mapping.
    # --------------------------------------------------------

    original_categories = set(original_race.unique())

    unmapped_categories = (
        original_categories - set(mapping.keys())
    )

    if unmapped_categories:

        raise ValueError(
            f"{dataset}: Unmapped race categories: "
            f"{sorted(unmapped_categories)}"
        )

    # --------------------------------------------------------
    # Apply common vocabulary.
    # --------------------------------------------------------

    df["race"] = original_race.map(mapping)

    # --------------------------------------------------------
    # Integrity checks.
    # --------------------------------------------------------

    if df["race"].isna().any():
        raise ValueError(
            f"{dataset}: Missing values after mapping."
        )

    if not set(df["race"].unique()).issubset(
        RACE_CATEGORIES
    ):
        raise ValueError(
            f"{dataset}: Invalid harmonized categories."
        )

    if df.shape != original_shape:
        raise ValueError(
            f"{dataset}: Dataset dimensions changed."
        )

    if df.columns.tolist() != original_columns:
        raise ValueError(
            f"{dataset}: Column order changed."
        )

    inconsistent_patients = (
        df.groupby("patient_id")["race"]
        .nunique()
        .gt(1)
        .sum()
    )

    if inconsistent_patients > 0:
        raise ValueError(
            f"{dataset}: Inconsistent race values "
            f"for {inconsistent_patients} patients."
        )

    # --------------------------------------------------------
    # Report mapping results.
    # --------------------------------------------------------

    print(f"Rows                : {len(df):,}")
    print(f"Columns             : {len(df.columns):,}")
    print(f"Patients            : {df['patient_id'].nunique():,}")
    print(f"Original categories : {len(original_categories)}")
    print(f"Final categories    : {df['race'].nunique()}")
    print(f"Unmapped categories : {len(unmapped_categories)}")
    print(f"Inconsistent patients: {inconsistent_patients}")

    print("\nHARMONIZED RACE DISTRIBUTION\n")

    print(race_distribution(df).to_string())

    return df


# ============================================================
# 9. Main
# ============================================================

def main():

    # Verify dictionary completeness.

    if len(MIMIC_MAPPING) != 33:
        raise ValueError(
            "Expected 33 MIMIC source categories."
        )

    if len(EICU_MAPPING) != 7:
        raise ValueError(
            "Expected 7 eICU source categories."
        )

    # Process both datasets before saving outputs.

    harmonized = {
        dataset: harmonize_dataset(dataset)
        for dataset in DATASETS
    }

    # Verify identical column order.

    if (
        harmonized["mimic"].columns.tolist()
        != harmonized["eicu"].columns.tolist()
    ):
        raise ValueError(
            "MIMIC and eICU column order differs."
        )

    # Save harmonized datasets.

    for dataset, df in harmonized.items():

        output_path = (
            BASE_DIR / dataset / OUTPUT_FILENAME
        )

        df.to_csv(
            output_path,
            index=False,
            compression="gzip"
        )

        print(f"\nSaved: {output_path}")

    # Save common vocabulary.

    save_dictionary()

    print("\n" + "=" * 80)
    print("RACE HARMONIZATION COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print("Common race vocabulary      : OK")
    print("Original row counts         : Preserved")
    print("Original column counts      : Preserved")
    print("Original column order       : Preserved")
    print("Unmapped race categories    : 0")
    print("Original datasets           : Preserved")
    print("One-hot encoding            : Not applied")


if __name__ == "__main__":
    main()
