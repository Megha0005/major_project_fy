
"""
Experimental Stage 3 Sub-window Training

Compare:
    10-record and 20-record windows
    Random Forest, XGBoost, LightGBM, MLP
    Unweighted and balanced training

Uses training-only validation.
Does not access the official test dataset.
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


SUBWINDOW_SIZES = [10, 20]

RANDOM_SEEDS = [42, 0, 1, 2, 3]

BALANCING_METHODS = [
    "unweighted",
    "balanced"
]


def load_feature_columns():

    with open(
        PROCESSED_DIR / "windowed_columns.json"
    ) as f:

        columns = json.load(f)

    features = [
        col for col in columns
        if col not in [
            "window_id",
            "window_attack"
        ]
    ]

    if len(features) != 40:

        raise ValueError(
            "Expected exactly 40 features."
        )

    return features


def load_dataset(size, feature_cols):

    path = PROCESSED_DIR / (
        f"stage3_subwindows_{size}.csv"
    )

    df = pd.read_csv(path)

    train = df[
        df["partition"] == "train"
    ].copy()

    validation = df[
        df["partition"] == "validation"
    ].copy()

    # Check parent-window separation.

    overlap = set(
        train["parent_window_id"]
    ) & set(
        validation["parent_window_id"]
    )

    if overlap:

        raise ValueError(
            "Parent-window leakage detected."
        )

    for subset in [train, validation]:

        if not np.isfinite(
            subset[feature_cols].to_numpy(
                dtype=float
            )
        ).all():

            raise ValueError(
                "Invalid feature values."
            )

    return train, validation


def random_oversample(X, y, seed):

    rng = np.random.default_rng(seed)

    classes, counts = np.unique(
        y,
        return_counts=True
    )

    target_count = counts.max()

    selected_indices = []

    for category in classes:

        indices = np.flatnonzero(
            y == category
        )

        additional = (
            target_count - len(indices)
        )

        if additional > 0:

            extra_indices = rng.choice(
                indices,
                size=additional,
                replace=True
            )

            indices = np.concatenate([
                indices,
                extra_indices
            ])

        selected_indices.extend(indices)

    selected_indices = np.asarray(
        selected_indices
    )

    rng.shuffle(selected_indices)

    return (
        X[selected_indices],
        y[selected_indices]
    )


def train_classifier(
    model_name,
    seed,
    balancing,
    X_train,
    y_train
):

    model = create_model(
        model_name,
        random_state=seed
    )

    scaler = None

    if model_name == "mlp":

        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            X_train
        )

    if balancing == "balanced":

        if model_name == "mlp":

            X_fit, y_fit = random_oversample(
                X_train,
                y_train,
                seed
            )

            model.fit(X_fit, y_fit)

        else:

            weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train
            )

            model.fit(
                X_train,
                y_train,
                sample_weight=weights
            )

    else:

        model.fit(
            X_train,
            y_train
        )

    return model, scaler


def evaluate_predictions(
    y_true,
    y_pred
):

    # Conditional evaluation on the four
    # primary attack categories.

    mask = np.isin(
        y_true,
        PRIMARY_CATEGORIES
    )

    actual = y_true[mask]

    predicted = y_pred[mask]

    metrics = {

        "accuracy": accuracy_score(
            actual,
            predicted
        ),

        "macro_precision": precision_score(
            actual,
            predicted,
            labels=PRIMARY_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            actual,
            predicted,
            labels=PRIMARY_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            actual,
            predicted,
            labels=PRIMARY_CATEGORIES,
            average="macro",
            zero_division=0
        ),

        "all_category_accuracy":
            accuracy_score(y_true, y_pred)
    }

    recalls = recall_score(
        actual,
        predicted,
        labels=PRIMARY_CATEGORIES,
        average=None,
        zero_division=0
    )

    for category, value in zip(
        PRIMARY_CATEGORIES,
        recalls
    ):

        metrics[
            f"{category.lower()}_recall"
        ] = value

    # Measure false attack predictions
    # among Normal-dominant sub-windows.

    normal_mask = y_true == "Normal"

    if normal_mask.any():

        metrics["normal_false_attack_rate"] = (
            y_pred[normal_mask] != "Normal"
        ).mean()

    else:

        metrics["normal_false_attack_rate"] = (
            np.nan
        )

    return metrics


def run_experiments(feature_cols):

    results = []
    predictions = []

    total_runs = (
        len(SUBWINDOW_SIZES) *
        len(MODEL_NAMES) *
        len(BALANCING_METHODS) *
        len(RANDOM_SEEDS)
    )

    run_number = 0

    for size in SUBWINDOW_SIZES:

        train, validation = load_dataset(
            size,
            feature_cols
        )

        X_train = train[
            feature_cols
        ].to_numpy(dtype=float)

        X_val = validation[
            feature_cols
        ].to_numpy(dtype=float)

        encoder = LabelEncoder()

        y_train = encoder.fit_transform(
            train["dominant_cat"]
        )

        y_val = validation[
            "dominant_cat"
        ].to_numpy()

        print("\n" + "=" * 70)
        print("SUB-WINDOW SIZE:", size)
        print("=" * 70)

        print("Training samples:", len(train))
        print("Validation samples:", len(validation))
        print("Classes:", encoder.classes_)

        for model_name in MODEL_NAMES:

            for balancing in BALANCING_METHODS:

                for seed in RANDOM_SEEDS:

                    run_number += 1

                    print(
                        f"\nRUN {run_number}/{total_runs}"
                        f" | Size: {size}"
                        f" | {model_name}"
                        f" | {balancing}"
                        f" | Seed: {seed}"
                    )

                    start = time.perf_counter()

                    model, scaler = train_classifier(
                        model_name,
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

                    y_pred = encoder.inverse_transform(
                        np.asarray(
                            encoded_predictions,
                            dtype=int
                        )
                    )

                    metrics = evaluate_predictions(
                        y_val,
                        y_pred
                    )

                    method = "none"

                    if balancing == "balanced":

                        method = (
                            "random_oversampling"
                            if model_name == "mlp"
                            else "sample_weight"
                        )

                    results.append({

                        "window_size": size,
                        "model": model_name,
                        "balancing": balancing,
                        "balancing_method": method,
                        "seed": seed,

                        "train_samples": len(train),
                        "validation_samples":
                            len(validation),

                        **metrics,

                        "training_time_sec":
                            training_time
                    })

                    run_predictions = validation[[
                        "subwindow_id",
                        "parent_window_id",
                        "parent_dominant_cat",
                        "record_count"
                    ]].copy()

                    run_predictions["window_size"] = size
                    run_predictions["model"] = model_name
                    run_predictions["balancing"] = balancing
                    run_predictions["seed"] = seed

                    run_predictions[
                        "actual_category"
                    ] = y_val

                    run_predictions[
                        "predicted_category"
                    ] = y_pred

                    run_predictions["correct"] = (
                        y_val == y_pred
                    ).astype(int)

                    predictions.append(
                        run_predictions
                    )

                    print(
                        f"Accuracy: "
                        f"{metrics['accuracy']:.4f}"
                        f" | Macro F1: "
                        f"{metrics['macro_f1']:.4f}"
                        f" | DoS Recall: "
                        f"{metrics['dos_recall']:.4f}"
                        f" | Fuzzers Recall: "
                        f"{metrics['fuzzers_recall']:.4f}"
                    )

    return (
        pd.DataFrame(results),
        pd.concat(
            predictions,
            ignore_index=True
        )
    )


def summarize_results(results):

    metric_columns = [

        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "dos_recall",
        "exploits_recall",
        "fuzzers_recall",
        "generic_recall",
        "all_category_accuracy",
        "normal_false_attack_rate"
    ]

    summary = results.groupby([

        "window_size",
        "model",
        "balancing"

    ])[metric_columns].agg([
        "mean",
        "std"
    ])

    summary.columns = [

        f"{metric}_{stat}"

        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary = summary.sort_values(
        "macro_f1_mean",
        ascending=False
    )

    return summary


def main():

    output_paths = {

        "runs": PROCESSED_DIR /
            "stage3_subwindow_runs.csv",

        "summary": PROCESSED_DIR /
            "stage3_subwindow_summary.csv",

        "predictions": PROCESSED_DIR /
            "stage3_subwindow_predictions.csv"
    }

    for path in output_paths.values():

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    feature_cols = load_feature_columns()

    results, predictions = run_experiments(
        feature_cols
    )

    summary = summarize_results(results)

    print("\n" + "=" * 80)
    print("FINAL SUB-WINDOW VALIDATION RESULTS")
    print("=" * 80)

    display_columns = [

        "window_size",
        "model",
        "balancing",
        "accuracy_mean",
        "macro_f1_mean",
        "dos_recall_mean",
        "fuzzers_recall_mean",
        "exploits_recall_mean",
        "generic_recall_mean"
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    results.to_csv(
        output_paths["runs"],
        index=False
    )

    summary.to_csv(
        output_paths["summary"],
        index=False
    )

    predictions.to_csv(
        output_paths["predictions"],
        index=False
    )

    print("\nTotal training runs:", len(results))

    print(
        "Total configurations:",
        len(summary)
    )

    print(
        "Total validation predictions:",
        len(predictions)
    )

    print("\nGenerated files:")

    for path in output_paths.values():

        print(path)

    print("\nSUB-WINDOW TRAINING COMPLETED")

    print("Official test dataset was not accessed.")
    print("Existing production models unchanged.")
    print("No production model selected.")


if __name__ == "__main__":
    main()
