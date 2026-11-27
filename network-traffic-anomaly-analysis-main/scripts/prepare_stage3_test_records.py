
"""
Prepare official test records for the improved
Stage 3 record-level classification pipeline.

Uses the frozen training feature schema.
Preserves existing Stage 1 and Stage 2 predictions.
Does not modify production models.
"""

import json
import numpy as np
import pandas as pd

from config import RAW_DIR, PROCESSED_DIR


PRIMARY_CATEGORIES = [
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic"
]


def dominant_category(categories):

    return categories.value_counts(
        sort=False
    ).idxmax()


def main():

    output_path = (
        PROCESSED_DIR /
        "stage3_record_test_dataset.csv"
    )

    if output_path.exists():

        raise FileExistsError(
            f"Output already exists: {output_path}"
        )

    # Load frozen training feature schema.

    with open(
        PROCESSED_DIR /
        "stage3_record_features.json"
    ) as f:

        schema = json.load(f)

    feature_cols = schema["feature_columns"]

    numeric_features = schema[
        "numeric_features"
    ]

    categorical_features = schema[
        "categorical_features"
    ]

    log_features = schema[
        "log_features"
    ]

    vocabulary = schema[
        "categorical_vocabulary"
    ]

    window_size = schema[
        "parent_window_size"
    ]

    # Load original official testing dataset.

    df = pd.read_csv(
        RAW_DIR /
        "UNSW_NB15_testing-set.csv"
    ).reset_index(drop=True)

    required = (
        numeric_features +
        categorical_features +
        ["attack_cat", "label"]
    )

    missing = set(required) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    if len(df) != 82332:

        raise ValueError(
            "Unexpected official test record count."
        )

    df["raw_record_id"] = df.index

    df["parent_window_id"] = (
        df.index // window_size
    )

    # Numerical preprocessing.

    features = df[
        numeric_features
    ].copy()

    for col in log_features:

        if (features[col] < 0).any():

            raise ValueError(
                f"Negative values in {col}"
            )

        features[col] = np.log1p(
            features[col]
        )

    # Use training vocabulary only.

    encoded_parts = [features]

    print("\nCATEGORICAL FEATURE ALIGNMENT")
    print("=" * 65)

    for col in categorical_features:

        values = df[col].astype(str)

        known_categories = vocabulary[col]

        encoded = pd.DataFrame({

            f"{col}_{category}":
                (values == category)
                .astype(np.int8)

            for category in known_categories
        })

        unknown_mask = (
            ~values.isin(known_categories)
        )

        encoded[f"{col}__unknown"] = (
            unknown_mask.astype(np.int8)
        )

        encoded_parts.append(encoded)

        print(
            f"{col:10} | "
            f"Known categories: "
            f"{len(known_categories):3} | "
            f"Unknown records: "
            f"{unknown_mask.sum()}"
        )

    features = pd.concat(
        encoded_parts,
        axis=1
    )

    if not features.columns.is_unique:

        raise ValueError(
            "Duplicate feature names."
        )

    if set(features.columns) != set(feature_cols):

        raise ValueError(
            "Training-test feature schema mismatch."
        )

    features = features[feature_cols]

    if not np.isfinite(
        features.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite test features."
        )

    # Reconstruct parent-window labels.

    parent_labels = df.groupby(
        "parent_window_id"
    ).agg(

        parent_dominant_cat=(
            "attack_cat",
            dominant_category
        ),

        original_window_attack=(
            "label",
            "max"
        ),

        record_count=(
            "raw_record_id",
            "size"
        )
    ).reset_index()

    # Load previously verified cascade results.

    cascade = pd.read_csv(
        PROCESSED_DIR /
        "test_windowed_results.csv"
    )

    required_cascade = [

        "window_id",
        "window_attack",
        "anomaly_score",
        "stage1_pred",
        "final_pred"
    ]

    missing = (
        set(required_cascade) -
        set(cascade.columns)
    )

    if missing:

        raise ValueError(
            f"Missing cascade columns: {missing}"
        )

    cascade = cascade[
        required_cascade
    ].rename(columns={

        "window_id": "parent_window_id"
    })

    if not cascade[
        "parent_window_id"
    ].is_unique:

        raise ValueError(
            "Duplicate cascade parent IDs."
        )

    if set(parent_labels["parent_window_id"]) != set(
        cascade["parent_window_id"]
    ):

        raise ValueError(
            "Parent-window ID mismatch."
        )

    parents = parent_labels.merge(

        cascade,

        on="parent_window_id",

        how="inner",

        validate="one_to_one"
    )

    if len(parents) != 824:

        raise ValueError(
            "Expected 824 parent windows."
        )

    for col in [
        "window_attack",
        "stage1_pred",
        "final_pred"
    ]:

        if not parents[col].isin([0, 1]).all():

            raise ValueError(
                f"Invalid binary values in {col}"
            )

    mismatches = (

        parents["original_window_attack"] !=
        parents["window_attack"]

    ).sum()

    if mismatches:

        raise ValueError(
            "Original binary labels do not match."
        )

    violations = (

        (parents["stage1_pred"] == 0) &
        (parents["final_pred"] == 1)

    ).sum()

    if violations:

        raise ValueError(
            "Cascade consistency violation."
        )

    # Compare recovered parent categories
    # against the previously verified dataset.

    reference = pd.read_csv(
        PROCESSED_DIR /
        "stage3_test_windowed.csv"
    )

    reference = reference[[
        "window_id",
        "dominant_cat"
    ]].rename(columns={

        "window_id": "parent_window_id",

        "dominant_cat": "reference_category"
    })

    if set(reference["parent_window_id"]) != set(
        parents["parent_window_id"]
    ):

        raise ValueError(
            "Reference parent ID mismatch."
        )

    checked = parents.merge(

        reference,

        on="parent_window_id",

        validate="one_to_one"
    )

    category_mismatches = (

        checked["parent_dominant_cat"] !=
        checked["reference_category"]

    ).sum()

    if category_mismatches:

        raise ValueError(
            "Parent category reconstruction mismatch."
        )

    # Attach metadata without using it as ML input.

    metadata = df[[
        "raw_record_id",
        "parent_window_id",
        "attack_cat",
        "label"
    ]].copy()

    metadata = metadata.merge(

        parents,

        on="parent_window_id",

        how="left",

        validate="many_to_one",

        sort=False
    )

    if not np.array_equal(

        metadata["raw_record_id"].to_numpy(),

        df["raw_record_id"].to_numpy()
    ):

        raise ValueError(
            "Record ordering changed."
        )

    metadata["is_primary_category"] = (

        metadata["attack_cat"]
        .isin(PRIMARY_CATEGORIES)
        .astype(int)
    )

    output = pd.concat(

        [
            features.reset_index(drop=True),

            metadata.reset_index(drop=True)
        ],

        axis=1
    )

    if len(output) != len(df):

        raise ValueError(
            "Output record count mismatch."
        )

    primary = parents[
        parents["parent_dominant_cat"]
        .isin(PRIMARY_CATEGORIES)
    ]

    stage1_primary = primary[
        primary["stage1_pred"] == 1
    ]

    stage2_primary = primary[
        primary["final_pred"] == 1
    ]

    print("\nOFFICIAL TEST DATASET")
    print("=" * 65)

    print("Dataset shape:", output.shape)
    print("Total records:", len(output))
    print("ML features:", len(feature_cols))
    print("Parent windows:", len(parents))

    print(
        "Final parent record count:",
        parents["record_count"].iloc[-1]
    )

    print(
        "Binary label mismatches:",
        mismatches
    )

    print(
        "Category mismatches:",
        category_mismatches
    )

    print(
        "Cascade violations:",
        violations
    )

    print("\nRECORD CATEGORY DISTRIBUTION")

    print(
        output["attack_cat"]
        .value_counts()
        .to_string()
    )

    print("\nPARENT CATEGORY DISTRIBUTION")

    print(
        parents["parent_dominant_cat"]
        .value_counts()
        .to_string()
    )

    print("\nCASCADE DISTRIBUTION")

    print(
        "Stage 1 flagged:",
        parents["stage1_pred"].sum()
    )

    print(
        "Stage 2 confirmed:",
        parents["final_pred"].sum()
    )

    print("\nPRIMARY EVALUATION SCENARIOS")

    print(
        "All primary parents:",
        len(primary)
    )

    print(
        "Without Stage 2:",
        len(stage1_primary)
    )

    print(
        "With Stage 2:",
        len(stage2_primary)
    )

    print("\nCONFIRMED PRIMARY CATEGORIES")

    print(
        stage2_primary["parent_dominant_cat"]
        .value_counts()
        .to_string()
    )

    output.to_csv(
        output_path,
        index=False
    )

    print("\nSaved:", output_path)

    print("\nTEST RECORD PREPARATION COMPLETED")
    print("Training feature schema preserved.")
    print("Existing production models unchanged.")
    print("No model trained or evaluated.")


if __name__ == "__main__":
    main()
