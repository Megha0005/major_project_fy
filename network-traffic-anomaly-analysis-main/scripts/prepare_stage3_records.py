
"""
Experimental Stage 3 Record-level Dataset Preparation.

Preserves original attack categories.
Uses the existing training-validation block split.
Does not access the official test dataset.
"""

import json
import numpy as np
import pandas as pd

from config import RAW_DIR, PROCESSED_DIR


PARENT_WINDOW_SIZE = 100
BLOCK_SIZE = 10000

VALIDATION_BLOCKS = [2, 7, 11, 14]

PRIMARY_CATEGORIES = [
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic"
]

NUMERIC_FEATURES = [
    "dur",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sinpkt",
    "dinpkt",
    "smean",
    "dmean"
]

CATEGORICAL_FEATURES = [
    "proto",
    "service",
    "state"
]

LOG_FEATURES = [
    "dur",
    "sbytes",
    "dbytes",
    "rate",
    "smean",
    "dmean"
]


def dominant_category(categories):

    return categories.value_counts(
        sort=False
    ).idxmax()


def main():

    output_path = (
        PROCESSED_DIR /
        "stage3_record_dataset.csv"
    )

    schema_path = (
        PROCESSED_DIR /
        "stage3_record_features.json"
    )

    for path in [output_path, schema_path]:

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    df = pd.read_csv(
        RAW_DIR /
        "UNSW_NB15_training-set.csv"
    ).reset_index(drop=True)

    required = (
        NUMERIC_FEATURES +
        CATEGORICAL_FEATURES +
        ["attack_cat", "label"]
    )

    missing = set(required) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["raw_record_id"] = df.index

    df["parent_window_id"] = (
        df.index // PARENT_WINDOW_SIZE
    )

    df["block_id"] = (
        df.index // BLOCK_SIZE
    )

    df["partition"] = np.where(

        df["block_id"].isin(
            VALIDATION_BLOCKS
        ),

        "validation",
        "train"
    )

    train_mask = (
        df["partition"] == "train"
    )

    # Numerical record features.

    features = df[
        NUMERIC_FEATURES
    ].copy()

    for col in LOG_FEATURES:

        if (features[col] < 0).any():

            raise ValueError(
                f"Negative values in {col}"
            )

        features[col] = np.log1p(
            features[col]
        )

    # Learn categorical vocabulary from
    # the training partition only.

    vocabulary = {}

    encoded_parts = [features]

    for col in CATEGORICAL_FEATURES:

        values = df[col].astype(str)

        known_categories = sorted(

            values[train_mask]
            .unique()
            .tolist()
        )

        vocabulary[col] = known_categories

        encoded = pd.DataFrame({

            f"{col}_{category}":
                (values == category)
                .astype(np.int8)

            for category in known_categories
        })

        # Handle unseen categories explicitly.

        encoded[f"{col}__unknown"] = (

            ~values.isin(known_categories)

        ).astype(np.int8)

        encoded_parts.append(encoded)

        print(
            f"{col}: "
            f"{len(known_categories)} "
            f"training categories"
        )

    features = pd.concat(
        encoded_parts,
        axis=1
    )

    feature_cols = features.columns.tolist()

    if not features.columns.is_unique:

        raise ValueError(
            "Duplicate feature names."
        )

    if not np.isfinite(
        features.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite feature values."
        )

    # Metadata must never be used
    # as model input.

    metadata = df[[
        "raw_record_id",
        "parent_window_id",
        "block_id",
        "partition",
        "attack_cat",
        "label"
    ]].copy()

    parent_labels = df.groupby(
        "parent_window_id"
    )["attack_cat"].agg(
        dominant_category
    )

    metadata["parent_dominant_cat"] = (

        metadata["parent_window_id"]
        .map(parent_labels)
    )

    metadata["is_primary_category"] = (

        metadata["attack_cat"]
        .isin(PRIMARY_CATEGORIES)
        .astype(int)
    )

    output = pd.concat(
        [features, metadata],
        axis=1
    )

    train = output[
        output["partition"] == "train"
    ]

    validation = output[
        output["partition"] == "validation"
    ]

    shared_parents = set(

        train["parent_window_id"]

    ) & set(

        validation["parent_window_id"]
    )

    if shared_parents:

        raise ValueError(
            "Parent-window leakage detected."
        )

    if len(output) != len(df):

        raise ValueError(
            "Raw record count mismatch."
        )

    if not output["raw_record_id"].is_unique:

        raise ValueError(
            "Duplicate record IDs."
        )

    # Verify exact reconstruction of
    # original parent labels.

    reconstructed = output.groupby(
        "parent_window_id"
    )["attack_cat"].agg(
        dominant_category
    )

    mismatches = (

        reconstructed != parent_labels

    ).sum()

    if mismatches:

        raise ValueError(
            "Parent reconstruction mismatch."
        )

    print("\nRECORD-LEVEL DATASET")
    print("=" * 65)

    print("Dataset shape:", output.shape)
    print("ML features:", len(feature_cols))
    print("Total records:", len(output))
    print("Training records:", len(train))

    print(
        "Validation records:",
        len(validation)
    )

    print(
        "Shared parent windows:",
        len(shared_parents)
    )

    print(
        "Parent reconstruction mismatches:",
        mismatches
    )

    print("\nCATEGORY DISTRIBUTION")

    distribution = pd.crosstab(

        output["attack_cat"],

        output["partition"]
    )

    print(distribution.to_string())

    print("\nPRIMARY CATEGORY COVERAGE")

    for category in PRIMARY_CATEGORIES:

        train_count = (

            train["attack_cat"] == category

        ).sum()

        val_count = (

            validation["attack_cat"] == category

        ).sum()

        print(
            f"{category:10} | "
            f"Train: {train_count:6} | "
            f"Validation: {val_count:6}"
        )

        if train_count == 0 or val_count == 0:

            raise ValueError(
                f"Missing category: {category}"
            )

    schema = {

        "feature_columns": feature_cols,

        "numeric_features": NUMERIC_FEATURES,

        "categorical_features":
            CATEGORICAL_FEATURES,

        "log_features": LOG_FEATURES,

        "categorical_vocabulary":
            vocabulary,

        "parent_window_size":
            PARENT_WINDOW_SIZE,

        "block_size": BLOCK_SIZE,

        "validation_blocks":
            VALIDATION_BLOCKS
    }

    output.to_csv(
        output_path,
        index=False
    )

    with open(schema_path, "w") as f:

        json.dump(
            schema,
            f,
            indent=4
        )

    print("\nSaved:", output_path)
    print("Saved:", schema_path)

    print("\nRECORD PREPARATION COMPLETED")
    print("Existing datasets unchanged.")
    print("Existing models unchanged.")
    print("Official test dataset not accessed.")


if __name__ == "__main__":
    main()
