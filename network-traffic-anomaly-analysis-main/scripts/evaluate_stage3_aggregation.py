
"""
Stage 3 Parent-window Aggregation Evaluation

Aggregates existing sub-window predictions
into original 100-record parent windows.

Uses validation data only.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from config import PROCESSED_DIR


PRIMARY_CATEGORIES = [
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic"
]

GROUP_COLUMNS = [
    "window_size",
    "model",
    "balancing",
    "seed"
]


def aggregate_predictions(df):

    # Preserve sub-window ordering for
    # deterministic tie resolution.

    df = df.sort_values("subwindow_id")

    rows = []

    for parent_id, group in df.groupby(
        "parent_window_id"
    ):

        actual_labels = (
            group["parent_dominant_cat"]
            .unique()
        )

        if len(actual_labels) != 1:

            raise ValueError(
                "Inconsistent parent labels."
            )

        if group["record_count"].sum() != 100:

            raise ValueError(
                "Unexpected validation parent size."
            )

        votes = group.groupby(
            "predicted_category",
            sort=False
        )["record_count"].sum()

        predicted = votes.idxmax()

        rows.append({

            "parent_window_id": parent_id,

            "actual_category":
                actual_labels[0],

            "predicted_category":
                predicted,

            "subwindow_count":
                len(group),

            "winning_vote_share":
                votes.max() /
                votes.sum(),

            "correct": int(
                actual_labels[0] == predicted
            )
        })

    return pd.DataFrame(rows)


def evaluate_parent_predictions(df):

    primary = df[
        df["actual_category"].isin(
            PRIMARY_CATEGORIES
        )
    ]

    actual = primary[
        "actual_category"
    ].to_numpy()

    predicted = primary[
        "predicted_category"
    ].to_numpy()

    # Only evaluate macro metrics over
    # categories present in validation.

    present_categories = [

        category

        for category in PRIMARY_CATEGORIES

        if category in actual
    ]

    metrics = {

        "primary_parent_count":
            len(primary),

        "accuracy": accuracy_score(
            actual,
            predicted
        ),

        "macro_precision": precision_score(
            actual,
            predicted,
            labels=present_categories,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            actual,
            predicted,
            labels=present_categories,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            actual,
            predicted,
            labels=present_categories,
            average="macro",
            zero_division=0
        ),

        "all_parent_accuracy":
            df["correct"].mean()
    }

    for category in PRIMARY_CATEGORIES:

        subset = primary[
            primary["actual_category"]
            == category
        ]

        metrics[
            f"{category.lower()}_support"
        ] = len(subset)

        metrics[
            f"{category.lower()}_recall"
        ] = (

            subset["correct"].mean()

            if len(subset) > 0

            else np.nan
        )

    normal = df[
        df["actual_category"] == "Normal"
    ]

    metrics["normal_false_attack_rate"] = (

        (
            normal["predicted_category"]
            != "Normal"
        ).mean()

        if len(normal) > 0

        else np.nan
    )

    return metrics


def main():

    source = PROCESSED_DIR / (
        "stage3_subwindow_predictions.csv"
    )

    runs_path = PROCESSED_DIR / (
        "stage3_aggregation_runs.csv"
    )

    summary_path = PROCESSED_DIR / (
        "stage3_aggregation_summary.csv"
    )

    predictions_path = PROCESSED_DIR / (
        "stage3_aggregation_predictions.csv"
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

    df = pd.read_csv(source)

    print("\nPARENT-WINDOW AGGREGATION")
    print("=" * 70)

    print(
        "Input predictions:",
        len(df)
    )

    results = []
    all_predictions = []

    for keys, group in df.groupby(
        GROUP_COLUMNS
    ):

        config = dict(
            zip(GROUP_COLUMNS, keys)
        )

        aggregated = aggregate_predictions(
            group
        )

        if len(aggregated) != 400:

            raise ValueError(
                "Expected 400 validation parents."
            )

        metrics = evaluate_parent_predictions(
            aggregated
        )

        results.append({

            **config,

            **metrics
        })

        for key, value in config.items():

            aggregated[key] = value

        all_predictions.append(
            aggregated
        )

        print(

            f"Size: {config['window_size']}"

            f" | {config['model']}"

            f" | {config['balancing']}"

            f" | Seed: {config['seed']}"

            f" | Accuracy: "
            f"{metrics['accuracy']:.4f}"

            f" | Macro F1: "
            f"{metrics['macro_f1']:.4f}"
        )

    results = pd.DataFrame(results)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    metric_columns = [

        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "dos_recall",
        "exploits_recall",
        "fuzzers_recall",
        "generic_recall",
        "all_parent_accuracy",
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

    print("\n" + "=" * 70)
    print("PARENT CATEGORY DISTRIBUTION")
    print("=" * 70)

    unique_parents = predictions[
        [
            "parent_window_id",
            "actual_category"
        ]
    ].drop_duplicates()

    print(
        unique_parents["actual_category"]
        .value_counts()
        .to_string()
    )

    print("\n" + "=" * 70)
    print("FINAL AGGREGATION RESULTS")
    print("=" * 70)

    display_columns = [

        "window_size",
        "model",
        "balancing",
        "accuracy_mean",
        "macro_f1_mean",
        "dos_recall_mean",
        "fuzzers_recall_mean",
        "exploits_recall_mean",
        "generic_recall_mean",
        "normal_false_attack_rate_mean"
    ]

    print(

        summary[display_columns]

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

    print("\nTotal runs:", len(results))

    print(
        "Total configurations:",
        len(summary)
    )

    print(
        "Total parent predictions:",
        len(predictions)
    )

    print("\nAGGREGATION COMPLETED")

    print(
        "Official test dataset was not accessed."
    )

    print(
        "Existing production models unchanged."
    )


if __name__ == "__main__":
    main()
