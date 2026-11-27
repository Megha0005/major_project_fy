
"""
Final Stage 3 Official Test Evaluation.

Frozen configuration:
    XGBoost
    Alpha = 0.50
    Soft probability aggregation
    Random seed = 42

Existing production models are not modified.
"""

import json
import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder

from sklearn.utils.class_weight import (
    compute_sample_weight
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from config import PROCESSED_DIR
from stage3_models import create_model


MODEL_NAME = "xgboost"
ALPHA = 0.50
SEED = 42

PRIMARY_CATEGORIES = [
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic"
]


def evaluate(y_true, y_pred, labels):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0:
        raise ValueError("Empty evaluation dataset.")

    metrics = {

        "support": len(y_true),

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )
    }

    for category in PRIMARY_CATEGORIES:

        mask = y_true == category

        metrics[f"{category}_support"] = (
            int(mask.sum())
        )

        metrics[f"{category}_recall"] = (

            float(
                (y_pred[mask] == category).mean()
            )

            if mask.any()

            else np.nan
        )

    return metrics


def print_evaluation(
    name,
    y_true,
    y_pred,
    labels
):

    metrics = evaluate(
        y_true,
        y_pred,
        labels
    )

    print("\n" + "=" * 75)
    print(name.upper())
    print("=" * 75)

    print("Support:", metrics["support"])

    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]:

        print(
            f"{metric:20}: "
            f"{metrics[metric]:.4f}"
        )

    print("\nPER-CATEGORY PERFORMANCE")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            digits=4,
            zero_division=0
        )
    )

    # Include every observed prediction,
    # including Normal and other categories.

    matrix_labels = list(dict.fromkeys(

        list(labels) +

        sorted(
            set(y_true) | set(y_pred)
        )
    ))

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=matrix_labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=matrix_labels,
        columns=matrix_labels
    )

    matrix_df.index.name = "Actual"
    matrix_df.columns.name = "Predicted"

    print("\nCONFUSION MATRIX")

    print(matrix_df.to_string())

    return {

        "scenario": name,

        **metrics
    }


def main():

    metrics_path = (
        PROCESSED_DIR /
        "stage3_final_test_metrics.csv"
    )

    records_path = (
        PROCESSED_DIR /
        "stage3_final_record_predictions.csv"
    )

    parents_path = (
        PROCESSED_DIR /
        "stage3_final_parent_predictions.csv"
    )

    for path in [
        metrics_path,
        records_path,
        parents_path
    ]:

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    # Load frozen feature schema.

    with open(
        PROCESSED_DIR /
        "stage3_record_features.json"
    ) as f:

        schema = json.load(f)

    feature_cols = schema["feature_columns"]

    if len(feature_cols) != 165:

        raise ValueError(
            "Expected 165 ML features."
        )

    # Use complete official training dataset,
    # including the previous validation partition.

    train = pd.read_csv(
        PROCESSED_DIR /
        "stage3_record_dataset.csv"
    )

    test = pd.read_csv(
        PROCESSED_DIR /
        "stage3_record_test_dataset.csv"
    )

    if len(train) != 175341:
        raise ValueError("Training count mismatch.")

    if len(test) != 82332:
        raise ValueError("Test count mismatch.")

    for name, df in [
        ("train", train),
        ("test", test)
    ]:

        missing = (
            set(feature_cols) -
            set(df.columns)
        )

        if missing:

            raise ValueError(
                f"{name} missing features: {missing}"
            )

        if not df["raw_record_id"].is_unique:

            raise ValueError(
                f"{name}: duplicate record IDs."
            )

    X_train = train[feature_cols].to_numpy(
        dtype=np.float32
    )

    X_test = test[feature_cols].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X_train).all():
        raise ValueError("Invalid training features.")

    if not np.isfinite(X_test).all():
        raise ValueError("Invalid test features.")

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(
        train["attack_cat"]
    )

    y_test = test["attack_cat"].to_numpy()

    classes = encoder.classes_

    if len(classes) != 10:
        raise ValueError("Expected ten classes.")

    if not set(y_test).issubset(set(classes)):
        raise ValueError("Unknown test labels.")

    print("\nFINAL TRAINING CONFIGURATION")
    print("=" * 75)

    print("Model:", MODEL_NAME)
    print("Alpha:", ALPHA)
    print("Seed:", SEED)
    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Features:", len(feature_cols))
    print("Classes:", classes)

    # Partial class balancing.

    full_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    weights = full_weights ** ALPHA

    weights = weights / weights.mean()

    print("\nCLASS WEIGHTS")

    for index, category in enumerate(classes):

        category_weight = weights[
            y_train == index
        ].mean()

        print(
            f"{category:16}: "
            f"{category_weight:.4f}"
        )

    # Train the frozen configuration.

    model = create_model(
        MODEL_NAME,
        random_state=SEED
    )

    print("\nTraining final evaluation model...")

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    training_time = (
        time.perf_counter() - start
    )

    print(
        f"Training time: "
        f"{training_time:.2f} seconds"
    )

    # Predict official test records.

    start = time.perf_counter()

    probabilities = model.predict_proba(
        X_test
    )

    inference_time = (
        time.perf_counter() - start
    )

    if not np.array_equal(
        np.asarray(model.classes_),
        np.arange(len(classes))
    ):

        raise ValueError(
            "Model class ordering mismatch."
        )

    if probabilities.shape != (
        len(test),
        len(classes)
    ):

        raise ValueError(
            "Probability shape mismatch."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5
    ):

        raise ValueError(
            "Probability sum mismatch."
        )

    record_predictions = encoder.inverse_transform(

        np.argmax(
            probabilities,
            axis=1
        )
    )

    results = []

    # Scenario 1: all ten record categories.

    results.append(

        print_evaluation(
            "record_all_categories",
            y_test,
            record_predictions,
            list(classes)
        )
    )

    # Scenario 2: four primary record categories.

    primary_mask = np.isin(
        y_test,
        PRIMARY_CATEGORIES
    )

    results.append(

        print_evaluation(
            "record_primary_categories",
            y_test[primary_mask],
            record_predictions[primary_mask],
            PRIMARY_CATEGORIES
        )
    )

    # Preserve record predictions.

    records = test[[

        "raw_record_id",
        "parent_window_id",
        "attack_cat",
        "parent_dominant_cat",
        "stage1_pred",
        "final_pred"

    ]].copy()

    records = records.rename(columns={

        "attack_cat": "actual_category"
    })

    records["predicted_category"] = (
        record_predictions
    )

    records["confidence"] = (
        probabilities.max(axis=1)
    )

    records["correct"] = (

        records["actual_category"] ==
        records["predicted_category"]
    ).astype(int)

    # Soft probability aggregation.

    probability_cols = [

        f"prob_{category}"

        for category in classes
    ]

    probability_df = pd.DataFrame(
        probabilities,
        columns=probability_cols
    )

    probability_df["parent_window_id"] = (
        test["parent_window_id"].to_numpy()
    )

    parent_probabilities = (
        probability_df
        .groupby("parent_window_id")
        [probability_cols]
        .mean()
        .reset_index()
    )

    parent_metadata_cols = [

        "parent_dominant_cat",
        "window_attack",
        "record_count",
        "anomaly_score",
        "stage1_pred",
        "final_pred"
    ]

    # Ensure metadata is consistent within
    # every parent window.

    consistency = (

        test.groupby("parent_window_id")
        [parent_metadata_cols]
        .nunique(dropna=False)
    )

    if (consistency > 1).any().any():

        raise ValueError(
            "Inconsistent parent metadata."
        )

    parents = test.groupby(
        "parent_window_id"
    )[parent_metadata_cols].first().reset_index()

    parents = parents.merge(

        parent_probabilities,

        on="parent_window_id",

        validate="one_to_one"
    )

    if len(parents) != 824:

        raise ValueError(
            "Expected 824 parent windows."
        )

    actual_counts = test.groupby(
        "parent_window_id"
    ).size()

    if not np.array_equal(

        parents["record_count"].to_numpy(),

        actual_counts.reindex(
            parents["parent_window_id"]
        ).to_numpy()
    ):

        raise ValueError(
            "Parent record count mismatch."
        )

    parent_probs = parents[
        probability_cols
    ].to_numpy()

    parents["predicted_category"] = (

        encoder.inverse_transform(

            np.argmax(
                parent_probs,
                axis=1
            )
        )
    )

    parents["confidence"] = (
        parent_probs.max(axis=1)
    )

    parents = parents.rename(columns={

        "parent_dominant_cat": "actual_category"
    })

    parents["correct"] = (

        parents["actual_category"] ==
        parents["predicted_category"]
    ).astype(int)

    # Preserve the Stage 1 and Stage 2 decisions.
    # A Stage 3 Normal prediction does not
    # cancel a confirmed attack.

    parents["cascade_category"] = np.where(

        parents["final_pred"] == 0,

        "Not flagged",

        np.where(

            parents["predicted_category"] == "Normal",

            "Unclassified attack",

            parents["predicted_category"]
        )
    )

    # Standalone parent-level evaluation.

    primary = parents[

        parents["actual_category"]
        .isin(PRIMARY_CATEGORIES)

    ].copy()

    without_stage2 = primary[
        primary["stage1_pred"] == 1
    ]

    with_stage2 = primary[
        primary["final_pred"] == 1
    ]

    if len(primary) != 452:
        raise ValueError("Expected 452 primary parents.")

    if len(without_stage2) != 444:
        raise ValueError("Expected 444 Stage 1 parents.")

    if len(with_stage2) != 443:
        raise ValueError("Expected 443 Stage 2 parents.")

    scenarios = [

        (
            "parent_all_primary",
            primary
        ),

        (
            "parent_without_stage2",
            without_stage2
        ),

        (
            "parent_with_stage2",
            with_stage2
        )
    ]

    for name, selected in scenarios:

        results.append(

            print_evaluation(
                name,
                selected["actual_category"],
                selected["predicted_category"],
                PRIMARY_CATEGORIES
            )
        )

    # End-to-end evaluation:
    # include primary attacks missed by
    # Stage 1 or Stage 2.

    results.append(

        print_evaluation(

            "end_to_end_primary",

            primary["actual_category"],

            primary["cascade_category"],

            PRIMARY_CATEGORIES
        )
    )

    # Evaluate primary-category precision
    # across all 824 parent windows.

    results.append(

        print_evaluation(

            "end_to_end_all_parents",

            parents["actual_category"],

            parents["cascade_category"],

            PRIMARY_CATEGORIES
        )
    )

    # Binary cascade performance is unchanged.

    actual_binary = parents["window_attack"]

    stage1_binary = parents["stage1_pred"]

    stage2_binary = parents["final_pred"]

    print("\n" + "=" * 75)
    print("BINARY CASCADE VERIFICATION")
    print("=" * 75)

    for name, predictions in [

        ("Stage 1", stage1_binary),

        ("Stage 1 + Stage 2", stage2_binary)
    ]:

        tn, fp, fn, tp = confusion_matrix(

            actual_binary,

            predictions,

            labels=[0, 1]

        ).ravel()

        print(f"\n{name}")

        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("TP:", tp)

        print(
            "Detection recall:",
            round(tp / (tp + fn), 4)
        )

        print(
            "False positive rate:",
            round(fp / (fp + tn), 4)
        )

    print("\nCONFIRMED WINDOW OUTPUTS")

    print(

        parents.loc[
            parents["final_pred"] == 1,
            "cascade_category"
        ].value_counts().to_string()
    )

    # Compare directly with original baseline.

    final_metrics = evaluate(

        with_stage2["actual_category"],

        with_stage2["predicted_category"],

        PRIMARY_CATEGORIES
    )

    baseline = {

        "accuracy": 0.8781,

        "macro_f1": 0.4692,

        "DoS_recall": 0.0,

        "Exploits_recall": 0.9514,

        "Fuzzers_recall": 0.0278,

        "Generic_recall": 1.0
    }

    comparison = []

    for metric, old_value in baseline.items():

        new_value = final_metrics[metric]

        comparison.append({

            "metric": metric,

            "baseline_percent":
                old_value * 100,

            "improved_percent":
                new_value * 100,

            "change_percentage_points":
                (new_value - old_value) * 100
        })

    comparison = pd.DataFrame(comparison)

    print("\n" + "=" * 75)
    print("BASELINE VS IMPROVED STAGE 3")
    print("=" * 75)

    print(

        comparison.round(2)
        .to_string(index=False)
    )

    # Final summary.

    metrics_df = pd.DataFrame(results)

    metrics_df["model"] = MODEL_NAME
    metrics_df["alpha"] = ALPHA
    metrics_df["seed"] = SEED

    metrics_df["training_time_sec"] = (
        training_time
    )

    metrics_df["batch_inference_sec"] = (
        inference_time
    )

    print("\nFINAL EVALUATION SUMMARY")

    print(

        metrics_df[[

            "scenario",
            "support",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"

        ]].round(4).to_string(index=False)
    )

    print("\nPERFORMANCE TIMING")

    print(
        f"Training: {training_time:.2f} seconds"
    )

    print(
        f"Batch inference: "
        f"{inference_time:.4f} seconds"
    )

    print(
        f"Amortized inference per 100 records: "
        f"{inference_time / len(test) * 100 * 1000:.4f} ms"
    )

    # Save evaluation outputs only.

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    records.to_csv(
        records_path,
        index=False
    )

    parents.to_csv(
        parents_path,
        index=False
    )

    print("\nGENERATED FILES")

    print(metrics_path)
    print(records_path)
    print(parents_path)

    print("\nFINAL STAGE 3 EVALUATION COMPLETED")

    print("Existing production models unchanged.")
    print("No production model saved.")
    print("Deployment approval pending.")


if __name__ == "__main__":
    main()
