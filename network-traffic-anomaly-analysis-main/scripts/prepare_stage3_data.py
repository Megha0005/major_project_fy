import json
import numpy as np
import pandas as pd

from config import RAW_DIR, PROCESSED_DIR, WINDOW_SIZE


# Primary attack categories
PRIMARY_CATEGORIES = [
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic"
]


def dominant_category(categories):
    """
    Select the most frequent category.
    Resolve ties using first occurrence.
    """
    return categories.value_counts(sort=False).idxmax()


def prepare_dataset(raw_filename, windowed_filename):

    raw = pd.read_csv(RAW_DIR / raw_filename)
    windows = pd.read_csv(PROCESSED_DIR / windowed_filename)

    print("\n" + "=" * 60)
    print("Processing:", raw_filename)
    print("=" * 60)

    # Generate original window IDs
    raw["window_id"] = raw.index // WINDOW_SIZE

    grouped = raw.groupby("window_id")

    # Recover original window labels
    labels = grouped.agg(
        dominant_cat=("attack_cat", dominant_category),
        original_binary_label=("label", "max"),
        record_count=("label", "size")
    ).reset_index()

    # Verify existing feature schema
    with open(PROCESSED_DIR / "windowed_columns.json") as f:
        expected_columns = json.load(f)

    if windows.columns.tolist() != expected_columns:
        raise ValueError("Window feature schema mismatch.")

    # Verify window IDs
    if windows["window_id"].duplicated().any():
        raise ValueError("Duplicate window IDs detected.")

    if set(windows["window_id"]) != set(labels["window_id"]):
        raise ValueError("Window IDs do not match.")

    # Verify numerical feature alignment
    indexed = windows.set_index("window_id").sort_index()

    checks = {
        "sttl_mean": grouped["sttl"].mean(),
        "sttl_std": grouped["sttl"].std().fillna(0),
        "dttl_mean": grouped["dttl"].mean(),
        "dttl_std": grouped["dttl"].std().fillna(0),
        "proto_nunique": grouped["proto"].nunique(),
        "sbytes_mean": np.log1p(raw["sbytes"]).groupby(
            raw["window_id"]
        ).mean(),
        "rate_mean": np.log1p(raw["rate"]).groupby(
            raw["window_id"]
        ).mean()
    }

    for feature, expected in checks.items():

        if not np.allclose(
            indexed[feature].to_numpy(),
            expected.reindex(indexed.index).to_numpy(),
            rtol=1e-6,
            atol=1e-8
        ):
            raise ValueError(
                f"Feature alignment failed: {feature}"
            )

    # Attach original category labels
    result = windows.merge(
        labels,
        on="window_id",
        how="inner",
        validate="one_to_one"
    )

    # Verify binary labels
    if not (
        result["window_attack"] ==
        result["original_binary_label"]
    ).all():
        raise ValueError("Binary label mismatch detected.")

    result.drop(
        columns=["original_binary_label"],
        inplace=True
    )

    # Identify primary categories without deleting others
    result["is_primary_category"] = (
        result["dominant_cat"].isin(PRIMARY_CATEGORIES)
    ).astype(int)

    print("Raw records:", len(raw))
    print("Total windows:", len(result))
    print("Alignment checks: PASSED")

    print("\nDominant category distribution:")
    print(result["dominant_cat"].value_counts())

    return result


def main():

    # Prepare training dataset
    train = prepare_dataset(
        "UNSW_NB15_training-set.csv",
        "full_windowed.csv"
    )

    # Prepare testing dataset
    test = prepare_dataset(
        "UNSW_NB15_testing-set.csv",
        "test_windowed.csv"
    )

    # Load existing Stage 1 and Stage 2 predictions
    predictions = pd.read_csv(
        PROCESSED_DIR / "test_windowed_results.csv"
    )

    # Verify prediction dataset alignment
    original_test = pd.read_csv(
        PROCESSED_DIR / "test_windowed.csv"
    )

    original_test = original_test.sort_values(
        "window_id"
    ).reset_index(drop=True)

    predictions = predictions.sort_values(
        "window_id"
    ).reset_index(drop=True)

    if not original_test.equals(
        predictions[original_test.columns]
    ):
        raise ValueError("Prediction dataset mismatch.")

    prediction_columns = [
        "window_id",
        "anomaly_score",
        "stage1_pred",
        "final_pred"
    ]

    # Attach predictions to testing windows
    test = test.merge(
        predictions[prediction_columns],
        on="window_id",
        how="inner",
        validate="one_to_one"
    )

    # Verify cascade consistency
    violations = (
        (test["stage1_pred"] == 0) &
        (test["final_pred"] == 1)
    ).sum()

    if violations != 0:
        raise ValueError("Cascade violations detected.")

    # New output paths
    train_path = (
        PROCESSED_DIR / "stage3_train_windowed.csv"
    )

    test_path = (
        PROCESSED_DIR / "stage3_test_windowed.csv"
    )

    # Protect existing files
    if train_path.exists() or test_path.exists():
        raise FileExistsError(
            "Stage 3 output files already exist. "
            "No files overwritten."
        )

    # Save new datasets
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    print("\n" + "=" * 60)
    print("STAGE 3 DATA PREPARATION COMPLETED")
    print("=" * 60)

    print("\nTraining dataset:", train.shape)
    print("Testing dataset:", test.shape)

    print("\nTraining primary categories:")
    print(
        train.loc[
            train["is_primary_category"] == 1,
            "dominant_cat"
        ].value_counts()
    )

    print("\nTesting primary categories:")
    print(
        test.loc[
            test["is_primary_category"] == 1,
            "dominant_cat"
        ].value_counts()
    )

    confirmed = test[
        (test["final_pred"] == 1) &
        (test["is_primary_category"] == 1)
    ]

    print("\nStage 2 confirmed primary attack windows:",
          len(confirmed))

    print("\nConfirmed category distribution:")
    print(confirmed["dominant_cat"].value_counts())

    print("\nSaved:", train_path)
    print("Saved:", test_path)

    print("\nExisting datasets and models remain unchanged.")


if __name__ == "__main__":
    main()
