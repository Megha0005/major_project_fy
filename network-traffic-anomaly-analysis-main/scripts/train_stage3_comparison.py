
"""
Stage 3 Comparative Training and Evaluation

Models:
    Random Forest
    XGBoost
    LightGBM
    MLP

Evaluation:
    Five random seeds
    Original UNSW-NB15 category labels
    Fixed Stage 1 and Stage 2 predictions
"""

import json
import time
import numpy as np
import pandas as pd

from config import PROCESSED_DIR

from stage3_models import (
    Stage3Classifier,
    MODEL_NAMES,
    RANDOM_SEEDS,
    PRIMARY_CATEGORIES,
    evaluate_stage3
)


METRIC_COLUMNS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]


def load_datasets():

    train = pd.read_csv(
        PROCESSED_DIR / "stage3_train_windowed.csv"
    )

    test = pd.read_csv(
        PROCESSED_DIR / "stage3_test_windowed.csv"
    )

    # Use only original model features.
    # Exclude IDs, labels and prediction metadata.

    with open(
        PROCESSED_DIR / "windowed_columns.json"
    ) as f:
        windowed_columns = json.load(f)

    feature_cols = [
        col for col in windowed_columns
        if col not in ["window_id", "window_attack"]
    ]

    if len(feature_cols) != 40:
        raise ValueError(
            f"Expected 40 features, found {len(feature_cols)}"
        )

    for df in [train, test]:

        missing = set(feature_cols) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

        if not np.isfinite(
            df[feature_cols].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Dataset contains NaN or infinite features."
            )

    return train, test, feature_cols


def prepare_training_data(train, feature_cols):

    # Retain all attack-dominant training categories,
    # including Backdoor for the report baseline.

    attack_train = train[
        train["dominant_cat"] != "Normal"
    ].copy()

    X_train = attack_train[feature_cols]

    y_train = attack_train["dominant_cat"]

    print("\nTRAINING DATA")
    print("=" * 60)

    print("Training samples:", len(X_train))
    print("Features:", len(feature_cols))

    print("\nTraining category distribution:")
    print(y_train.value_counts())

    return X_train, y_train


def prepare_test_scenarios(test):

    # Ground-truth filtering is used only for
    # conditional classification evaluation.

    primary = test[
        test["dominant_cat"].isin(PRIMARY_CATEGORIES)
    ].copy()

    scenarios = {

        "all_primary_attacks": primary.copy(),

        "without_stage2": primary[
            primary["stage1_pred"] == 1
        ].copy(),

        "with_stage2": primary[
            primary["final_pred"] == 1
        ].copy()
    }

    print("\nTEST SCENARIOS")
    print("=" * 60)

    for name, df in scenarios.items():

        if df.empty:
            raise ValueError(
                f"Empty test scenario: {name}"
            )

        print(f"\n{name}: {len(df)} windows")
        print(df["dominant_cat"].value_counts())

    return scenarios


def run_experiments(
    X_train,
    y_train,
    scenarios,
    feature_cols
):

    results = []
    prediction_results = []

    total_runs = (
        len(MODEL_NAMES) * len(RANDOM_SEEDS)
    )

    run_number = 0

    for model_name in MODEL_NAMES:

        for seed in RANDOM_SEEDS:

            run_number += 1

            print("\n" + "=" * 60)

            print(
                f"RUN {run_number}/{total_runs} | "
                f"{model_name} | Seed: {seed}"
            )

            print("=" * 60)

            model = Stage3Classifier(
                model_name=model_name,
                random_state=seed
            )

            start = time.perf_counter()

            model.fit(X_train, y_train)

            training_time = (
                time.perf_counter() - start
            )

            print(
                f"Training time: {training_time:.3f} sec"
            )

            for scenario_name, df in scenarios.items():

                X_test = df[feature_cols]

                y_true = df["dominant_cat"].to_numpy()

                start = time.perf_counter()

                y_pred = model.predict(X_test)

                prediction_time = (
                    time.perf_counter() - start
                )

                # Evaluate the four primary categories.

                metrics = evaluate_stage3(
                    y_true,
                    y_pred,
                    labels=PRIMARY_CATEGORIES
                )

                # Additional metrics including Backdoor.

                metrics_all = evaluate_stage3(
                    y_true,
                    y_pred,
                    labels=model.classes_
                )

                backdoor_predictions = int(
                    (y_pred == "Backdoor").sum()
                )

                results.append({

                    "model": model_name,
                    "seed": seed,
                    "scenario": scenario_name,

                    "train_samples": len(X_train),
                    "test_samples": len(X_test),

                    **metrics,

                    "macro_precision_all_classes":
                        metrics_all["macro_precision"],

                    "macro_recall_all_classes":
                        metrics_all["macro_recall"],

                    "macro_f1_all_classes":
                        metrics_all["macro_f1"],

                    "backdoor_predictions":
                        backdoor_predictions,

                    "training_time_sec":
                        training_time,

                    "prediction_time_sec":
                        prediction_time
                })

                for window_id, actual, predicted in zip(
                    df["window_id"],
                    y_true,
                    y_pred
                ):

                    prediction_results.append({

                        "model": model_name,
                        "seed": seed,
                        "scenario": scenario_name,
                        "window_id": window_id,
                        "actual_category": actual,
                        "predicted_category": predicted,
                        "correct": int(actual == predicted)
                    })

                print(
                    f"{scenario_name:22} | "
                    f"Accuracy: {metrics['accuracy']:.4f} | "
                    f"Macro F1: {metrics['macro_f1']:.4f}"
                )

    return (
        pd.DataFrame(results),
        pd.DataFrame(prediction_results)
    )


def summarize_results(results):

    summary = results.groupby(
        ["model", "scenario"]
    )[METRIC_COLUMNS].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    print("\n" + "=" * 75)
    print("FINAL COMPARATIVE RESULTS")
    print("=" * 75)

    for scenario in [
        "all_primary_attacks",
        "without_stage2",
        "with_stage2"
    ]:

        print("\nSCENARIO:", scenario)
        print("-" * 75)

        subset = summary[
            summary["scenario"] == scenario
        ]

        display = pd.DataFrame({
            "Model": subset["model"]
        })

        for metric in METRIC_COLUMNS:

            display[metric] = subset.apply(

                lambda row:
                    f"{row[f'{metric}_mean']:.4f}"
                    f" +/- "
                    f"{row[f'{metric}_std']:.4f}",

                axis=1
            )

        print(display.to_string(index=False))

    return summary


def main():

    output_paths = {

        "runs": PROCESSED_DIR /
            "stage3_comparison_runs.csv",

        "summary": PROCESSED_DIR /
            "stage3_comparison_summary.csv",

        "predictions": PROCESSED_DIR /
            "stage3_comparison_predictions.csv"
    }

    # Protect existing experimental results.

    for path in output_paths.values():

        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    train, test, feature_cols = load_datasets()

    X_train, y_train = prepare_training_data(
        train,
        feature_cols
    )

    scenarios = prepare_test_scenarios(test)

    results, predictions = run_experiments(
        X_train,
        y_train,
        scenarios,
        feature_cols
    )

    summary = summarize_results(results)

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

    print("\n" + "=" * 60)
    print("STAGE 3 COMPARATIVE TRAINING COMPLETED")
    print("=" * 60)

    print("Total training runs:",
          len(MODEL_NAMES) * len(RANDOM_SEEDS))

    print("Total evaluation records:", len(results))

    print("\nGenerated files:")

    for path in output_paths.values():
        print(path)

    print("\nExisting models remain unchanged.")
    print("No production model has been selected.")


if __name__ == "__main__":
    main()
