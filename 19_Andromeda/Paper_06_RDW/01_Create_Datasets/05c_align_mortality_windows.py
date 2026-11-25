
#!/usr/bin/env python3

from pathlib import Path
import gzip
import csv
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(
    "/home/ddimopoulos/Paper_06_RDW_New/"
    "runs/no_los_cap/data/05b_clinical_mortality_windows"
)

DATASETS = ["mimic", "eicu"]

INPUT_FILENAME = "mortality_windows.csv.gz"
OUTPUT_FILENAME = "mortality_windows_aligned.csv.gz"

SORT_KEYS = [
    "patient_id",
    "stay_id",
    "landmark_hours"
]

FIRST_COLUMNS = [
    "patient_id",
    "stay_id",
    "hospital_stay_id",
    "landmark_hours",
    "age",
    "gender",
    "race"
]

LAST_COLUMNS = [
    "los",
    "in_hospital_mortality"
]


# ============================================================
# 2. Load and validate datasets
# ============================================================

def load_dataset(dataset_name):

    input_path = BASE_DIR / dataset_name / INPUT_FILENAME

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    print(f"\n{'=' * 65}")
    print(f"Loading {dataset_name.upper()}")
    print(f"{'=' * 65}")

    # Check original CSV header for duplicate columns.
    with gzip.open(input_path, "rt", encoding="utf-8-sig") as f:
        header = next(csv.reader(f))

    if len(header) != len(set(header)):
        raise ValueError(
            f"{dataset_name}: Duplicate column names detected."
        )

    # Preserve original cell values and identifier formats.
    df = pd.read_csv(
        input_path,
        compression="gzip",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )

    required_columns = FIRST_COLUMNS + LAST_COLUMNS

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: Missing columns: {missing_columns}"
        )

    # Check for missing sorting keys.
    for col in SORT_KEYS:
        missing = (
            df[col].str.strip().eq("")
            | df[col].str.strip().str.lower().isin(
                ["nan", "null", "none", "na", "<na>"]
            )
        )

        if missing.any():
            raise ValueError(
                f"{dataset_name}: "
                f"{missing.sum()} missing values in {col}"
            )

    # Check uniqueness of the composite key.
    duplicate_rows = df.duplicated(
        subset=SORT_KEYS,
        keep=False
    ).sum()

    print(f"Rows             : {len(df):,}")
    print(f"Columns          : {len(df.columns):,}")
    print(f"Unique patients  : {df['patient_id'].nunique():,}")
    print(f"Unique ICU stays : {df['stay_id'].nunique():,}")
    print(f"Duplicate keys   : {duplicate_rows:,}")

    if duplicate_rows > 0:
        raise ValueError(
            f"{dataset_name}: Duplicate composite keys detected."
        )

    return df


# ============================================================
# 3. Sort rows
# ============================================================

def sort_dataset(df):

    sort_values = pd.DataFrame(index=df.index)

    for col in SORT_KEYS:

        numeric_values = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        if numeric_values.notna().all():
            sort_values[col] = numeric_values

        elif col == "landmark_hours":
            raise ValueError(
                "landmark_hours contains non-numeric values."
            )

        else:
            # Support alphanumeric patient/stay identifiers.
            sort_values[col] = df[col]

    sorted_index = sort_values.sort_values(
        by=SORT_KEYS,
        ascending=True
    ).index

    return df.loc[sorted_index].reset_index(drop=True)


# ============================================================
# 4. Main process
# ============================================================

def main():

    datasets = {
        name: load_dataset(name)
        for name in DATASETS
    }

    mimic = datasets["mimic"]
    eicu = datasets["eicu"]

    # --------------------------------------------------------
    # Verify identical feature sets
    # --------------------------------------------------------

    mimic_only = sorted(
        set(mimic.columns) - set(eicu.columns)
    )

    eicu_only = sorted(
        set(eicu.columns) - set(mimic.columns)
    )

    print(f"\n{'=' * 65}")
    print("SCHEMA COMPARISON")
    print(f"{'=' * 65}")

    print(f"MIMIC-only columns : {mimic_only}")
    print(f"eICU-only columns  : {eicu_only}")

    if mimic_only or eicu_only:
        raise ValueError(
            "MIMIC and eICU do not have identical column sets."
        )

    # --------------------------------------------------------
    # Define common column order using MIMIC as reference
    # --------------------------------------------------------

    middle_columns = [
        col for col in mimic.columns
        if col not in FIRST_COLUMNS + LAST_COLUMNS
    ]

    final_columns = (
        FIRST_COLUMNS
        + middle_columns
        + LAST_COLUMNS
    )

    print(f"Initial columns  : {len(FIRST_COLUMNS)}")
    print(f"Middle columns   : {len(middle_columns)}")
    print(f"Outcome columns  : {len(LAST_COLUMNS)}")
    print(f"Total columns    : {len(final_columns)}")

    # --------------------------------------------------------
    # Align both datasets
    # --------------------------------------------------------

    aligned_datasets = {}

    for name, df in datasets.items():

        aligned = sort_dataset(df)

        aligned = aligned[final_columns]

        # Verify that no rows or columns were removed.
        assert aligned.shape == df.shape

        assert aligned.columns.tolist() == final_columns

        aligned_datasets[name] = aligned

    # --------------------------------------------------------
    # Verify identical column order
    # --------------------------------------------------------

    assert (
        aligned_datasets["mimic"].columns.tolist()
        == aligned_datasets["eicu"].columns.tolist()
    )

    # --------------------------------------------------------
    # Save compressed CSV files
    # --------------------------------------------------------

    for name, aligned in aligned_datasets.items():

        output_path = BASE_DIR / name / OUTPUT_FILENAME

        aligned.to_csv(
            output_path,
            index=False,
            compression="gzip"
        )

        print(f"\n{'=' * 65}")
        print(f"{name.upper()} ALIGNMENT COMPLETED")
        print(f"{'=' * 65}")

        print(f"Rows            : {len(aligned):,}")
        print(f"Columns         : {len(aligned.columns):,}")
        print(f"First columns   : {aligned.columns[:7].tolist()}")
        print(f"Last columns    : {aligned.columns[-2:].tolist()}")
        print(f"Output          : {output_path}")

    print(f"\n{'=' * 65}")
    print("ALIGNMENT COMPLETED SUCCESSFULLY")
    print("Identical column names and column order: OK")
    print("Original row counts preserved: OK")
    print("Original column counts preserved: OK")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
