
"""
Stage 3 Record-level Classification Experiment.

Compare four classifiers using:
    - Unweighted training
    - Balanced training
    - Record-level evaluation
    - Parent-window hard voting
    - Parent-window probability aggregation

Official test dataset is not accessed.
"""

import json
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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from config import PROCESSED_DIR

from stage3_models import (
    create_model,
    MODEL_NAMES,
    PRIMARY_CATEGORIES
)

from train_stage3_subwindows import (
    random_oversample
)


RANDOM_SEEDS = [42]

BALANCING_METHODS = [
    "unweighted",
    "balanced"
]


def load_dataset():

    with open(
        PROCESSED_DIR /
        "stage3_record_features.json"
    ) as f:

        schema = json.load(f)

    feature_cols = schema["feature_columns"]

    df = pd.read_csv(
        PROCESSED_DIR /
        "stage3_record_dataset.csv"
    )

    train = df[
        df["partition"] == "train"
    ].copy()

    validation = df[
        df["partition"] == "validation"
    ].copy()

    shared = set(
        train["parent_window_id"]
    ) & set(
        validation["parent_window_id"]
    )

    if shared:

        raise ValueError(
            "Parent-window leakage detected."
        )

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Feature count:", len(feature_cols))
    print("Shared parent windows:", len(shared))

    return train, validation, feature_cols


def evaluate(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mask = np.isin(
        y_true,
        PRIMARY_CATEGORIES
    )

    actual = y_true[mask]
    predicted = y_pred[mask]

    present = [

        category

        for category in PRIMARY_CATEGORIES

        if category in actual
    ]

    metrics = {

        "accuracy": accuracy_score(
            actual,
            predicted
        ),

        "macro_precision": precision_score(
            actual,
            predicted,
            labels=present,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            actual,
            predicted,
            labels=present,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            actual,
            predicted,
            labels=present,
            average="macro",
            zero_division=0
        ),

        "all_category_accuracy":
            accuracy_score(y_true, y_pred)
    }

    for category in PRIMARY_CATEGORIES:

        selected = y_true == category

        metrics[
            f"{category.lower()}_support"
        ] = int(selected.sum())

        metrics[
            f"{category.lower()}_recall"
        ] = (

            (y_pred[selected] == category).mean()

            if selected.any()

            else np.nan
        )

    return metrics


def train_model(
    name,
    seed,
    balancing,
    X_train,
    y_train
):

    model = create_model(
        name,
        random_state=seed
    )

    scaler = None

    if name == "mlp":

        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            X_train
        )

    if balancing == "balanced":

        if name == "mlp":

            X_fit, y_fit = random_oversample(
                X_train,
                y_train,
                seed
            )

            model.fit(X_fit, y_fit)

        else:

            weights = compute_sample_weight(
                "balanced",
                y_train
            )

            model.fit(
                X_train,
                y_train,
                sample_weight=weights
            )

    else:

        model.fit(X_train, y_train)

    return model, scaler


def aggregate_predictions(
    validation,
    predictions,
    probabilities,
    classes
):

    metadata = validation[[
        "raw_record_id",
        "parent_window_id",
        "parent_dominant_cat"
    ]].reset_index(drop=True)

    metadata["prediction"] = predictions

    probability_cols = [

        f"prob_{category}"

        for category in classes
    ]

    probability_df = pd.DataFrame(
        probabilities,
        columns=probability_cols
    )

    metadata = pd.concat(
        [metadata, probability_df],
        axis=1
    )

    metadata = metadata.sort_values(
        "raw_record_id"
    )

    rows = []

    for parent_id, group in metadata.groupby(
        "parent_window_id"
    ):

        if len(group) != 100:

            raise ValueError(
                "Unexpected parent-window size."
            )

        actual_labels = group[
            "parent_dominant_cat"
        ].unique()

        if len(actual_labels) != 1:

            raise ValueError(
                "Inconsistent parent labels."
            )

        # Hard voting.
        # Resolve ties by first occurrence.

        hard_prediction = group[
            "prediction"
        ].value_counts(
            sort=False
        ).idxmax()

        # Soft voting using mean
        # predicted class probabilities.

        mean_probabilities = group[
            probability_cols
        ].mean().to_numpy()

        soft_prediction = classes[
            np.argmax(mean_probabilities)
        ]

        rows.append({

            "parent_window_id": parent_id,

            "actual_category":
                actual_labels[0],

            "hard_prediction":
                hard_prediction,

            "soft_prediction":
                soft_prediction,

            "record_count":
                len(group)
        })

    return pd.DataFrame(rows)


def main():

    output_paths = {

        "runs": PROCESSED_DIR /
            "stage3_record_runs.csv",

        "parents": PROCESSED_DIR /
            "stage3_record_parent_predictions.csv",

        "predictions": PROCESSED_DIR /
            "stage3_record_predictions.csv"
    }

    for path in output_paths.values():

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    train, validation, feature_cols = (
        load_dataset()
    )

    X_train = train[
        feature_cols
    ].to_numpy(dtype=np.float32)

    X_val = validation[
        feature_cols
    ].to_numpy(dtype=np.float32)

    if not np.isfinite(X_train).all():

        raise ValueError(
            "Invalid training features."
        )

    if not np.isfinite(X_val).all():

        raise ValueError(
            "Invalid validation features."
        )

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(
        train["attack_cat"]
    )

    y_val = validation[
        "attack_cat"
    ].to_numpy()

    classes = encoder.classes_

    print("\nTraining classes:", classes)

    results = []
    parent_predictions = []
    record_predictions = []

    total_runs = (

        len(MODEL_NAMES) *
        len(BALANCING_METHODS) *
        len(RANDOM_SEEDS)
    )

    run_number = 0

    for name in MODEL_NAMES:

        for balancing in BALANCING_METHODS:

            for seed in RANDOM_SEEDS:

                run_number += 1

                print("\n" + "=" * 70)

                print(
                    f"RUN {run_number}/{total_runs}"
                    f" | {name}"
                    f" | {balancing}"
                    f" | Seed: {seed}"
                )

                start = time.perf_counter()

                model, scaler = train_model(
                    name,
                    seed,
                    balancing,
                    X_train,
                    y_train
                )

                training_time = (
                    time.perf_counter() - start
                )

                X_predict = X_val

                if scaler is not None:

                    X_predict = scaler.transform(
                        X_val
                    )

                encoded_predictions = (
                    model.predict(X_predict)
                )

                predictions = (
                    encoder.inverse_transform(
                        np.asarray(
                            encoded_predictions,
                            dtype=int
                        )
                    )
                )

                probabilities = (
                    model.predict_proba(
                        X_predict
                    )
                )

                # Ensure probability columns match
                # the LabelEncoder class order.

                class_indices = np.asarray(
                    model.classes_,
                    dtype=int
                )

                if not np.array_equal(
                    class_indices,
                    np.arange(len(classes))
                ):

                    raise ValueError(
                        "Probability class order mismatch."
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
                        "Probabilities do not sum to one."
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
                        "Expected 400 validation parents."
                    )

                hard_metrics = evaluate(

                    parents["actual_category"],

                    parents["hard_prediction"]
                )

                soft_metrics = evaluate(

                    parents["actual_category"],

                    parents["soft_prediction"]
                )

                evaluations = {

                    "record": record_metrics,

                    "parent_hard": hard_metrics,

                    "parent_soft": soft_metrics
                }

                for level, metrics in evaluations.items():

                    results.append({

                        "model": name,

                        "balancing": balancing,

                        "seed": seed,

                        "evaluation_level": level,

                        **metrics,

                        "training_time_sec":
                            training_time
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
                    )

                parents["model"] = name
                parents["balancing"] = balancing
                parents["seed"] = seed

                parent_predictions.append(
                    parents
                )

                records = validation[[
                    "raw_record_id",
                    "parent_window_id",
                    "attack_cat"
                ]].copy()

                records = records.rename(
                    columns={
                        "attack_cat":
                            "actual_category"
                    }
                )

                records["predicted_category"] = (
                    predictions
                )

                records["model"] = name
                records["balancing"] = balancing
                records["seed"] = seed

                record_predictions.append(
                    records
                )

                print(
                    f"Training time: "
                    f"{training_time:.2f} seconds"
                )

                del model
                del probabilities

    results = pd.DataFrame(results)

    parents = pd.concat(
        parent_predictions,
        ignore_index=True
    )

    records = pd.concat(
        record_predictions,
        ignore_index=True
    )

    display_columns = [

        "model",
        "balancing",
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
        print("RESULTS:", level.upper())
        print("=" * 80)

        selected = results[
            results["evaluation_level"] == level
        ]

        selected = selected.sort_values(
            "macro_f1",
            ascending=False
        )

        print(
            selected[display_columns]
            .round(4)
            .to_string(index=False)
        )

    results.to_csv(
        output_paths["runs"],
        index=False
    )

    parents.to_csv(
        output_paths["parents"],
        index=False
    )

    records.to_csv(
        output_paths["predictions"],
        index=False
    )

    print("\nTotal training runs:", total_runs)
    print("Evaluation rows:", len(results))
    print("Parent prediction rows:", len(parents))
    print("Record predictions:", len(records))

    print("\nGenerated files:")

    for path in output_paths.values():

        print(path)

    print("\nRECORD-LEVEL EXPERIMENT COMPLETED")
    print("Official test dataset not accessed.")
    print("Existing production models unchanged.")
    print("No production model selected.")


if __name__ == "__main__":
    main()
