
"""
Stage 3 Partial Class Balancing Experiment.

Reuses the record-level dataset and evaluation
functions without modifying existing models.
"""

import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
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


MODELS = [
    "random_forest",
    "xgboost",
    "lightgbm"
]

ALPHAS = [0.25, 0.50, 0.75]

SEED = 42


def main():

    runs_path = (
        PROCESSED_DIR /
        "stage3_record_weight_tuning.csv"
    )

    parents_path = (
        PROCESSED_DIR /
        "stage3_record_weight_parents.csv"
    )

    for path in [runs_path, parents_path]:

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
    parent_results = []

    total_runs = len(MODELS) * len(ALPHAS)

    run = 0

    for name in MODELS:

        for alpha in ALPHAS:

            run += 1

            print("\n" + "=" * 70)

            print(
                f"RUN {run}/{total_runs}"
                f" | {name}"
                f" | Alpha: {alpha}"
            )

            # Partial balancing.

            weights = full_weights ** alpha

            # Normalize average weight to one.

            weights = weights / weights.mean()

            model = create_model(
                name,
                random_state=SEED
            )

            start = time.perf_counter()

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
                X_val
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

            parents = aggregate_predictions(
                validation,
                predictions,
                probabilities,
                classes
            )

            if len(parents) != 400:

                raise ValueError(
                    "Expected 400 parent windows."
                )

            evaluations = {

                "record": evaluate(
                    y_val,
                    predictions
                ),

                "parent_hard": evaluate(
                    parents["actual_category"],
                    parents["hard_prediction"]
                ),

                "parent_soft": evaluate(
                    parents["actual_category"],
                    parents["soft_prediction"]
                )
            }

            for level, metrics in evaluations.items():

                results.append({

                    "model": name,

                    "alpha": alpha,

                    "seed": SEED,

                    "evaluation_level": level,

                    **metrics,

                    "training_time_sec":
                        training_time,

                    "inference_time_sec":
                        inference_time
                })

                print(
                    f"{level:12}"
                    f" | Accuracy: "
                    f"{metrics['accuracy']:.4f}"
                    f" | Macro F1: "
                    f"{metrics['macro_f1']:.4f}"
                    f" | DoS Recall: "
                    f"{metrics['dos_recall']:.4f}"
                    f" | Fuzzers Recall: "
                    f"{metrics['fuzzers_recall']:.4f}"
                    f" | Exploits Recall: "
                    f"{metrics['exploits_recall']:.4f}"
                )

            parents["model"] = name
            parents["alpha"] = alpha
            parents["seed"] = SEED

            parent_results.append(parents)

            print(
                f"Training time: "
                f"{training_time:.2f} sec"
            )

            print(
                f"Batch inference time: "
                f"{inference_time:.4f} sec"
            )

            del model
            del probabilities

    results = pd.DataFrame(results)

    parent_results = pd.concat(
        parent_results,
        ignore_index=True
    )

    columns = [

        "model",
        "alpha",
        "accuracy",
        "macro_f1",
        "dos_recall",
        "fuzzers_recall",
        "exploits_recall",
        "generic_recall"
    ]

    for level in [
        "record",
        "parent_hard",
        "parent_soft"
    ]:

        print("\n" + "=" * 80)

        print(
            "FINAL RESULTS:",
            level.upper()
        )

        print("=" * 80)

        selected = results[
            results["evaluation_level"] == level
        ].sort_values(
            "macro_f1",
            ascending=False
        )

        print(
            selected[columns]
            .round(4)
            .to_string(index=False)
        )

    results.to_csv(
        runs_path,
        index=False
    )

    parent_results.to_csv(
        parents_path,
        index=False
    )

    print("\nTotal training runs:", total_runs)
    print("Evaluation rows:", len(results))

    print(
        "Parent predictions:",
        len(parent_results)
    )

    print("\nSaved:", runs_path)
    print("Saved:", parents_path)

    print("\nWEIGHT TUNING COMPLETED")
    print("Official test dataset not accessed.")
    print("Existing production models unchanged.")


if __name__ == "__main__":
    main()
