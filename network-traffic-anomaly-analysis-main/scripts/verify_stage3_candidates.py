
"""
Final Stage 3 Candidate Verification.

Evaluates shortlisted record-level configurations
across five random seeds.

No production models are modified.
"""

import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.utils.class_weight import (
    compute_sample_weight
)

from config import PROCESSED_DIR
from stage3_models import create_model

from train_stage3_records import (
    load_dataset,
    evaluate,
    aggregate_predictions
)


SEEDS = [42, 0, 1, 2, 3]

CANDIDATES = [

    ("xgboost", 0.50, "soft"),
    ("xgboost", 0.75, "soft"),

    ("random_forest", 0.75, "soft"),

    ("lightgbm", 0.50, "soft"),
    ("lightgbm", 0.75, "soft"),

    ("mlp", 0.00, "hard")
]


def main():

    runs_path = (
        PROCESSED_DIR /
        "stage3_candidate_runs.csv"
    )

    summary_path = (
        PROCESSED_DIR /
        "stage3_candidate_summary.csv"
    )

    predictions_path = (
        PROCESSED_DIR /
        "stage3_candidate_predictions.csv"
    )

    for path in [
        runs_path,
        summary_path,
        predictions_path
    ]:

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    train, validation, features = (
        load_dataset()
    )

    X_train = train[features].to_numpy(
        dtype=np.float32
    )

    X_val = validation[features].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X_train).all():
        raise ValueError("Invalid training data.")

    if not np.isfinite(X_val).all():
        raise ValueError("Invalid validation data.")

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(
        train["attack_cat"]
    )

    y_val = validation[
        "attack_cat"
    ].to_numpy()

    classes = encoder.classes_

    full_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    results = []
    all_predictions = []

    total_runs = len(CANDIDATES) * len(SEEDS)

    run = 0

    for name, alpha, aggregation in CANDIDATES:

        for seed in SEEDS:

            run += 1

            print("\n" + "=" * 70)

            print(
                f"RUN {run}/{total_runs}"
                f" | {name}"
                f" | Alpha: {alpha}"
                f" | {aggregation}"
                f" | Seed: {seed}"
            )

            model = create_model(
                name,
                random_state=seed
            )

            start = time.perf_counter()

            if name == "mlp":

                scaler = StandardScaler()

                X_fit = scaler.fit_transform(
                    X_train
                )

                X_predict = scaler.transform(
                    X_val
                )

                model.fit(
                    X_fit,
                    y_train
                )

            else:

                X_predict = X_val

                weights = full_weights ** alpha

                weights = (
                    weights / weights.mean()
                )

                model.fit(
                    X_train,
                    y_train,
                    sample_weight=weights
                )

            training_time = (
                time.perf_counter() - start
            )

            start = time.perf_counter()

            probabilities = model.predict_proba(
                X_predict
            )

            inference_time = (
                time.perf_counter() - start
            )

            if not np.array_equal(
                np.asarray(model.classes_),
                np.arange(len(classes))
            ):

                raise ValueError(
                    "Class order mismatch."
                )

            if probabilities.shape != (
                len(validation),
                len(classes)
            ):

                raise ValueError(
                    "Probability shape mismatch."
                )

            if not np.isfinite(
                probabilities
            ).all():

                raise ValueError(
                    "Invalid probabilities."
                )

            if not np.allclose(
                probabilities.sum(axis=1),
                1.0,
                atol=1e-5
            ):

                raise ValueError(
                    "Invalid probability sums."
                )

            predictions = encoder.inverse_transform(
                np.argmax(
                    probabilities,
                    axis=1
                )
            )

            record_metrics = evaluate(
                y_val,
                predictions
            )

            parents = aggregate_predictions(
                validation,
                predictions,
                probabilities,
                classes
            )

            if len(parents) != 400:

                raise ValueError(
                    "Unexpected parent count."
                )

            prediction_col = (
                f"{aggregation}_prediction"
            )

            parent_metrics = evaluate(
                parents["actual_category"],
                parents[prediction_col]
            )

            # Preserve both record and parent metrics.

            row = {

                "model": name,
                "alpha": alpha,
                "aggregation": aggregation,
                "seed": seed,

                "training_time_sec":
                    training_time,

                "batch_inference_sec":
                    inference_time
            }

            for metric, value in record_metrics.items():

                row[f"record_{metric}"] = value

            for metric, value in parent_metrics.items():

                row[f"parent_{metric}"] = value

            results.append(row)

            parents["model"] = name
            parents["alpha"] = alpha
            parents["aggregation"] = aggregation
            parents["seed"] = seed

            parents["predicted_category"] = (
                parents[prediction_col]
            )

            all_predictions.append(parents)

            print(
                "Record Macro F1:",
                round(
                    record_metrics["macro_f1"],
                    4
                )
            )

            print(
                "Record DoS Recall:",
                round(
                    record_metrics["dos_recall"],
                    4
                )
            )

            print(
                "Record Fuzzers Recall:",
                round(
                    record_metrics["fuzzers_recall"],
                    4
                )
            )

            print(
                "Parent Accuracy:",
                round(
                    parent_metrics["accuracy"],
                    4
                )
            )

            print(
                "Parent Macro F1:",
                round(
                    parent_metrics["macro_f1"],
                    4
                )
            )

            print(
                "Parent Fuzzers Recall:",
                round(
                    parent_metrics["fuzzers_recall"],
                    4
                )
            )

            print(
                f"Training time: "
                f"{training_time:.2f} sec"
            )

            del model
            del probabilities

    results = pd.DataFrame(results)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    metrics = [

        "record_accuracy",
        "record_macro_f1",
        "record_dos_recall",
        "record_fuzzers_recall",
        "record_exploits_recall",
        "record_generic_recall",

        "parent_accuracy",
        "parent_macro_f1",
        "parent_dos_recall",
        "parent_fuzzers_recall",
        "parent_exploits_recall",
        "parent_generic_recall",

        "training_time_sec",
        "batch_inference_sec"
    ]

    summary = results.groupby([

        "model",
        "alpha",
        "aggregation"

    ])[metrics].agg([
        "mean",
        "std"
    ])

    summary.columns = [

        f"{metric}_{stat}"

        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary = summary.sort_values(
        "parent_macro_f1_mean",
        ascending=False
    )

    print("\n" + "=" * 80)
    print("FINAL CANDIDATE VERIFICATION")
    print("=" * 80)

    columns = [

        "model",
        "alpha",
        "aggregation",

        "record_macro_f1_mean",
        "record_dos_recall_mean",
        "record_fuzzers_recall_mean",

        "parent_accuracy_mean",
        "parent_macro_f1_mean",
        "parent_macro_f1_std",
        "parent_fuzzers_recall_mean"
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    results.to_csv(
        runs_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    predictions.to_csv(
        predictions_path,
        index=False
    )

    print("\nTotal training runs:", len(results))
    print("Final candidates:", len(summary))
    print("Parent predictions:", len(predictions))

    print("\nSaved:", runs_path)
    print("Saved:", summary_path)
    print("Saved:", predictions_path)

    print("\nCANDIDATE VERIFICATION COMPLETED")
    print("Official test dataset not accessed.")
    print("Existing production models unchanged.")
    print("No production model selected.")


if __name__ == "__main__":
    main()
