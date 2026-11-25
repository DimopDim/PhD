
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

DATASETS = ["mimic", "eicu"]

INPUT_FILENAME = "mortality_windows_harmonized.csv.gz"

OUTPUT_FILENAME = "mortality_windows_encoded.csv.gz"

RACE_DICTIONARY_PATH = (
    BASE_DIR / "race_dictionary.json"
)

GENDER_DICTIONARY_PATH = (
    BASE_DIR / "gender_dictionary.json"
)

FIRST_COLUMNS = [
    "patient_id",
    "stay_id",
    "hospital_stay_id",
    "landmark_hours",
    "age"
]

LAST_COLUMNS = [
    "los",
    "in_hospital_mortality"
]

KEY_COLUMNS = [
    "patient_id",
    "stay_id",
    "landmark_hours"
]


# ============================================================
# 2. Load categorical dictionaries
# ============================================================

def load_dictionary(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        dictionary = json.load(f)

    categories = dictionary["categories"]

    if not categories:
        raise ValueError(
            f"Empty category list in {path}"
        )

    if len(categories) != len(set(categories)):
        raise ValueError(
            f"Duplicate categories in {path}"
        )

    return dictionary


# ============================================================
# 3. One-hot encoding using fixed vocabulary
# ============================================================

def encode_categorical(
    series,
    categories,
    prefix,
    allow_missing=False
):

    observed_categories = set(
        series.dropna().unique()
    )

    unknown_categories = (
        observed_categories - set(categories)
    )

    if unknown_categories:
        raise ValueError(
            f"{prefix}: Unknown categories: "
            f"{sorted(unknown_categories)}"
        )

    if not allow_missing and series.isna().any():
        raise ValueError(
            f"{prefix}: Missing values detected."
        )

    encoded = pd.DataFrame(
        {
            f"{prefix}_{category}":
                series.eq(category)
                .fillna(False)
                .astype("uint8")

            for category in categories
        },
        index=series.index
    )

    # Validate one-hot representation.
    row_sums = encoded.sum(axis=1)

    expected_sums = (
        series.notna().astype("uint8")
    )

    if not row_sums.eq(expected_sums).all():
        raise ValueError(
            f"{prefix}: Invalid one-hot encoding."
        )

    return encoded


# ============================================================
# 4. Load and encode dataset
# ============================================================

def encode_dataset(
    dataset,
    race_dictionary,
    gender_dictionary
):

    input_path = (
        BASE_DIR / dataset / INPUT_FILENAME
    )

    print("\n" + "=" * 80)
    print(f"{dataset.upper()} - ONE-HOT ENCODING")
    print("=" * 80)

    df = pd.read_csv(
        input_path,
        compression="gzip",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )

    original_shape = df.shape

    # --------------------------------------------------------
    # Validate required columns and keys
    # --------------------------------------------------------

    required_columns = (
        FIRST_COLUMNS
        + ["gender", "race"]
        + LAST_COLUMNS
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset}: Missing columns: "
            f"{missing_columns}"
        )

    if df.duplicated(subset=KEY_COLUMNS).any():
        raise ValueError(
            f"{dataset}: Duplicate composite keys."
        )

    original_keys = df[KEY_COLUMNS].copy()

    print(f"Original rows    : {len(df):,}")
    print(f"Original columns : {len(df.columns):,}")
    print(
        f"Unique patients  : "
        f"{df['patient_id'].nunique():,}"
    )

    # --------------------------------------------------------
    # 4.1 Gender mapping
    # --------------------------------------------------------

    gender_categories = (
        gender_dictionary["categories"]
    )

    gender_mapping = gender_dictionary[
        f"{dataset}_mapping"
    ]

    unknown_gender = (
        set(df["gender"].unique())
        - set(gender_mapping.keys())
    )

    if unknown_gender:
        raise ValueError(
            f"{dataset}: Unmapped gender values: "
            f"{sorted(unknown_gender)}"
        )

    gender_values = df["gender"].map(
        gender_mapping
    )

    # --------------------------------------------------------
    # 4.2 Gender one-hot encoding
    # --------------------------------------------------------

    gender_encoded = encode_categorical(
        series=gender_values,
        categories=gender_categories,
        prefix="gender",
        allow_missing=True
    )

    # --------------------------------------------------------
    # 4.3 Race one-hot encoding
    # --------------------------------------------------------

    # Race is already harmonized by the previous script.
    # Do not apply the original race mapping again.

    race_categories = race_dictionary[
        "categories"
    ]

    race_encoded = encode_categorical(
        series=df["race"],
        categories=race_categories,
        prefix="race",
        allow_missing=False
    )

    # --------------------------------------------------------
    # 4.4 Identify remaining clinical features
    # --------------------------------------------------------

    excluded_columns = (
        FIRST_COLUMNS
        + ["gender", "race"]
        + LAST_COLUMNS
    )

    clinical_columns = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    # --------------------------------------------------------
    # 4.5 Construct final dataset
    # --------------------------------------------------------

    encoded_df = pd.concat(
        [
            df[FIRST_COLUMNS],
            gender_encoded,
            race_encoded,
            df[clinical_columns],
            df[LAST_COLUMNS]
        ],
        axis=1
    )

    # --------------------------------------------------------
    # 4.6 Integrity checks
    # --------------------------------------------------------

    expected_columns = (
        original_shape[1]
        - 2
        + len(gender_categories)
        + len(race_categories)
    )

    if len(encoded_df) != original_shape[0]:
        raise ValueError(
            f"{dataset}: Row count changed."
        )

    if len(encoded_df.columns) != expected_columns:
        raise ValueError(
            f"{dataset}: Unexpected column count."
        )

    if encoded_df.columns.duplicated().any():
        raise ValueError(
            f"{dataset}: Duplicate output columns."
        )

    if not encoded_df[KEY_COLUMNS].equals(
        original_keys
    ):
        raise ValueError(
            f"{dataset}: Composite keys changed."
        )

    if "gender" in encoded_df.columns:
        raise ValueError(
            f"{dataset}: Original gender column retained."
        )

    if "race" in encoded_df.columns:
        raise ValueError(
            f"{dataset}: Original race column retained."
        )

    # Verify that every non-categorical column is unchanged.
    unchanged_columns = [
        col for col in df.columns
        if col not in ["gender", "race"]
    ]

    if not encoded_df[unchanged_columns].equals(
        df[unchanged_columns]
    ):
        raise ValueError(
            f"{dataset}: Non-categorical values changed."
        )

    # Verify outcome column positions.
    if encoded_df.columns[-2:].tolist() != LAST_COLUMNS:
        raise ValueError(
            f"{dataset}: Incorrect outcome column order."
        )

    # --------------------------------------------------------
    # 4.7 Encoding statistics
    # --------------------------------------------------------

    missing_gender_rows = (
        gender_values.isna().sum()
    )

    missing_gender_patients = df.loc[
        gender_values.isna(),
        "patient_id"
    ].nunique()

    print("\nGENDER ONE-HOT DISTRIBUTION")
    print("-" * 80)

    for col in gender_encoded.columns:

        mask = gender_encoded[col].eq(1)

        print(
            f"{col:35s}"
            f" Rows: {mask.sum():>8,}"
            f" | Patients: "
            f"{df.loc[mask, 'patient_id'].nunique():>6,}"
        )

    print(
        f"\nMissing gender rows     : "
        f"{missing_gender_rows:,}"
    )

    print(
        f"Missing gender patients : "
        f"{missing_gender_patients:,}"
    )

    print("\nRACE ONE-HOT DISTRIBUTION")
    print("-" * 80)

    for col in race_encoded.columns:

        mask = race_encoded[col].eq(1)

        print(
            f"{col:35s}"
            f" Rows: {mask.sum():>8,}"
            f" | Patients: "
            f"{df.loc[mask, 'patient_id'].nunique():>6,}"
        )

    print("\nDATASET DIMENSIONS")
    print("-" * 80)

    print(f"Original shape : {original_shape}")
    print(f"Encoded shape  : {encoded_df.shape}")

    print("\nFirst 13 columns:")

    for idx, col in enumerate(
        encoded_df.columns[:13],
        start=1
    ):
        print(f"  {idx:3d}. {col}")

    print("\nLast two columns:")

    for col in encoded_df.columns[-2:]:
        print(f"  {col}")

    return encoded_df


# ============================================================
# 5. Main
# ============================================================

def main():

    race_dictionary = load_dictionary(
        RACE_DICTIONARY_PATH
    )

    gender_dictionary = load_dictionary(
        GENDER_DICTIONARY_PATH
    )

    print("\n" + "=" * 80)
    print("FIXED CATEGORICAL VOCABULARY")
    print("=" * 80)

    print(
        "Gender categories:",
        gender_dictionary["categories"]
    )

    print(
        "Race categories  :",
        race_dictionary["categories"]
    )

    # --------------------------------------------------------
    # Encode both datasets before saving
    # --------------------------------------------------------

    encoded_datasets = {}

    for dataset in DATASETS:

        encoded_datasets[dataset] = encode_dataset(
            dataset,
            race_dictionary,
            gender_dictionary
        )

    # --------------------------------------------------------
    # Verify identical feature space
    # --------------------------------------------------------

    mimic_columns = (
        encoded_datasets["mimic"].columns.tolist()
    )

    eicu_columns = (
        encoded_datasets["eicu"].columns.tolist()
    )

    if mimic_columns != eicu_columns:
        raise ValueError(
            "MIMIC and eICU output schemas differ."
        )

    # --------------------------------------------------------
    # Save encoded datasets
    # --------------------------------------------------------

    for dataset, df in encoded_datasets.items():

        output_path = (
            BASE_DIR / dataset / OUTPUT_FILENAME
        )

        df.to_csv(
            output_path,
            index=False,
            compression="gzip"
        )

        print(f"\nSaved: {output_path}")

    # --------------------------------------------------------
    # Save final feature order
    # --------------------------------------------------------

    feature_order_path = (
        BASE_DIR / "encoded_column_order.json"
    )

    with open(
        feature_order_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            mimic_columns,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"\nColumn order saved: {feature_order_path}"
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("ONE-HOT ENCODING COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print(
        "MIMIC final shape :",
        encoded_datasets["mimic"].shape
    )

    print(
        "eICU final shape  :",
        encoded_datasets["eicu"].shape
    )

    print("Identical column names       : OK")
    print("Identical column order       : OK")
    print("Original row counts          : Preserved")
    print("Original composite keys      : Preserved")
    print("Original non-categorical data: Preserved")
    print("Original files               : Preserved")
    print("Gender missing values        : All-zero encoding")
    print("New categories from eICU     : None")
    print("Imputation                   : Not applied")


if __name__ == "__main__":
    main()
