
"""
Experimental Stage 3 Sub-window Dataset Preparation

Creates 10-record and 20-record sub-windows
from the original UNSW-NB15 training dataset.

Existing Stage 1, Stage 2 and baseline Stage 3
datasets remain unchanged.
"""

import json
import numpy as np
import pandas as pd

from config import RAW_DIR, PROCESSED_DIR


PARENT_WINDOW_SIZE = 100
BLOCK_SIZE = 10000

SUBWINDOW_SIZES = [10, 20]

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


def load_feature_columns():

    with open(
        PROCESSED_DIR / "windowed_columns.json"
    ) as f:

        columns = json.load(f)

    feature_cols = [
        col for col in columns
        if col not in [
            "window_id",
            "window_attack"
        ]
    ]

    if len(feature_cols) != 40:

        raise ValueError(
            f"Expected 40 features, "
            f"found {len(feature_cols)}"
        )

    return feature_cols


def load_raw_data():

    df = pd.read_csv(
        RAW_DIR / "UNSW_NB15_training-set.csv"
    )

    df = df.reset_index(drop=True)

    required = (
        NUMERIC_FEATURES +
        ["proto", "service", "state",
         "attack_cat", "label"]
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
        df["block_id"].isin(VALIDATION_BLOCKS),
        "validation",
        "train"
    )

    return df


def prepare_record_features(df, feature_cols):

    features = df[NUMERIC_FEATURES].copy()

    # Apply log transformation once.
    # This is a separate experimental pipeline.

    for col in LOG_FEATURES:

        if (features[col] < 0).any():

            raise ValueError(
                f"Negative values in {col}"
            )

        features[col] = np.log1p(
            features[col]
        )

    # Match existing one-hot feature names.

    for col in feature_cols:

        if col.startswith("service_"):

            category = col[
                len("service_"):-len("_mean")
            ]

            features[col[:-len("_mean")]] = (
                df["service"] == category
            ).astype(float)

        elif col.startswith("state_"):

            category = col[
                len("state_"):-len("_mean")
            ]

            features[col[:-len("_mean")]] = (
                df["state"] == category
            ).astype(float)

    features["proto"] = df["proto"]

    return features


def create_subwindows(
    df,
    record_features,
    feature_cols,
    size
):

    if PARENT_WINDOW_SIZE % size != 0:

        raise ValueError(
            "Sub-window size must divide "
            "parent window size."
        )

    group_ids = df["raw_record_id"] // size

    grouped = record_features.groupby(
        group_ids
    )

    output = pd.DataFrame()

    for col in NUMERIC_FEATURES:

        output[f"{col}_mean"] = (
            grouped[col].mean()
        )

        output[f"{col}_std"] = (
            grouped[col].std().fillna(0)
        )

    for col in feature_cols:

        if col.startswith(
            ("service_", "state_")
        ):

            source = col[:-len("_mean")]

            output[col] = (
                grouped[source].mean()
            )

    output["proto_nunique"] = (
        grouped["proto"].nunique()
    )

    output = output[feature_cols]

    metadata = df.groupby(group_ids).agg(

        parent_window_id=(
            "parent_window_id", "first"
        ),

        block_id=("block_id", "first"),

        partition=("partition", "first"),

        start_record=("raw_record_id", "min"),

        end_record=("raw_record_id", "max"),

        record_count=("raw_record_id", "size"),

        dominant_cat=(
            "attack_cat",
            dominant_category
        ),

        window_attack=("label", "max")
    )

    output = output.join(metadata)

    output.index.name = "subwindow_id"

    output = output.reset_index()

    output["subwindow_size"] = size

    output["is_primary_category"] = (
        output["dominant_cat"]
        .isin(PRIMARY_CATEGORIES)
        .astype(int)
    )

    # Retain original parent-window labels
    # for later aggregation evaluation.

    parent_labels = df.groupby(
        "parent_window_id"
    )["attack_cat"].agg(
        dominant_category
    )

    output["parent_dominant_cat"] = (
        output["parent_window_id"]
        .map(parent_labels)
    )

    # Validate feature values.

    if not np.isfinite(
        output[feature_cols].to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "Non-finite feature values found."
        )

    # Ensure no sub-window crosses
    # parent-window or partition boundaries.

    start_parent = (
        output["start_record"] //
        PARENT_WINDOW_SIZE
    )

    end_parent = (
        output["end_record"] //
        PARENT_WINDOW_SIZE
    )

    if not start_parent.eq(end_parent).all():

        raise ValueError(
            "Sub-window crosses parent boundary."
        )

    start_block = (
        output["start_record"] // BLOCK_SIZE
    )

    end_block = (
        output["end_record"] // BLOCK_SIZE
    )

    if not start_block.eq(end_block).all():

        raise ValueError(
            "Sub-window crosses block boundary."
        )

    return output


def validate_partitions(output):

    train = output[
        output["partition"] == "train"
    ]

    validation = output[
        output["partition"] == "validation"
    ]

    train_parents = set(
        train["parent_window_id"]
    )

    validation_parents = set(
        validation["parent_window_id"]
    )

    overlap = (
        train_parents & validation_parents
    )

    if overlap:

        raise ValueError(
            "Parent-window leakage detected."
        )

    print("\nPARTITION VERIFICATION")
    print("-" * 60)

    print("Training sub-windows:", len(train))

    print(
        "Validation sub-windows:",
        len(validation)
    )

    print("Shared parent windows:", len(overlap))

    print(
        "Training raw records:",
        train["record_count"].sum()
    )

    print(
        "Validation raw records:",
        validation["record_count"].sum()
    )

    print("\nCATEGORY DISTRIBUTION")

    distribution = pd.crosstab(
        output["dominant_cat"],
        output["partition"]
    )

    print(distribution.to_string())

    print("\nPRIMARY CATEGORY COVERAGE")

    for category in PRIMARY_CATEGORIES:

        train_count = (
            train["dominant_cat"] == category
        ).sum()

        validation_count = (
            validation["dominant_cat"] == category
        ).sum()

        print(
            f"{category:10} | "
            f"Train: {train_count:5} | "
            f"Validation: {validation_count:5}"
        )

        if train_count == 0 or validation_count == 0:

            raise ValueError(
                f"Missing primary category: "
                f"{category}"
            )


def main():

    output_paths = {

        size: PROCESSED_DIR /
        f"stage3_subwindows_{size}.csv"

        for size in SUBWINDOW_SIZES
    }

    # Prevent accidental overwriting.

    for path in output_paths.values():

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    feature_cols = load_feature_columns()

    df = load_raw_data()

    print("\nSTAGE 3 SUB-WINDOW PREPARATION")
    print("=" * 60)

    print("Raw records:", len(df))
    print("Feature count:", len(feature_cols))

    print(
        "Validation blocks:",
        VALIDATION_BLOCKS
    )

    record_features = prepare_record_features(
        df,
        feature_cols
    )

    prepared = {}

    for size in SUBWINDOW_SIZES:

        print("\n" + "=" * 60)
        print("SUB-WINDOW SIZE:", size)
        print("=" * 60)

        output = create_subwindows(
            df,
            record_features,
            feature_cols,
            size
        )

        print(
            "Dataset shape:",
            output.shape
        )

        validate_partitions(output)

        prepared[size] = output

    # Save only after both datasets pass checks.

    for size, output in prepared.items():

        output.to_csv(
            output_paths[size],
            index=False
        )

        print(
            "\nSaved:",
            output_paths[size]
        )

    print("\nSUB-WINDOW PREPARATION COMPLETED")

    print(
        "Existing datasets and models "
        "remain unchanged."
    )

    print(
        "Official test dataset was not accessed."
    )


if __name__ == "__main__":
    main()
