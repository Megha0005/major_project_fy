
"""
Save the approved Stage 3 production model.

Configuration:
    XGBoost
    Alpha = 0.50
    Seed = 42
    Soft probability aggregation

Existing production models are preserved.
"""

import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from config import PROCESSED_DIR, MODEL_DIR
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


def main():

    model_path = (
        MODEL_DIR /
        "xgb_stage3_production.joblib"
    )

    if model_path.exists():
        raise FileExistsError(
            f"Model already exists: {model_path}"
        )

    # Load frozen preprocessing schema.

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

    # Load complete training dataset.

    train = pd.read_csv(
        PROCESSED_DIR /
        "stage3_record_dataset.csv"
    )

    test = pd.read_csv(
        PROCESSED_DIR /
        "stage3_record_test_dataset.csv"
    )

    if len(train) != 175341:
        raise ValueError("Invalid training count.")

    if len(test) != 82332:
        raise ValueError("Invalid testing count.")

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

    classes = encoder.classes_

    if len(classes) != 10:
        raise ValueError("Expected ten classes.")

    # Reproduce partial class balancing.

    full_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    weights = full_weights ** ALPHA
    weights = weights / weights.mean()

    print("\nPRODUCTION MODEL CONFIGURATION")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Alpha:", ALPHA)
    print("Seed:", SEED)
    print("Training records:", len(train))
    print("Features:", len(feature_cols))
    print("Classes:", classes)

    model = create_model(
        MODEL_NAME,
        random_state=SEED
    )

    print("\nTraining production model...")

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

    # Verify reproducibility against
    # the completed official evaluation.

    probabilities = model.predict_proba(
        X_test
    )

    if not np.array_equal(
        np.asarray(model.classes_),
        np.arange(len(classes))
    ):
        raise ValueError("Class order mismatch.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    predictions = encoder.inverse_transform(
        probabilities.argmax(axis=1)
    )

    reference = pd.read_csv(
        PROCESSED_DIR /
        "stage3_final_record_predictions.csv"
    )

    if not reference["raw_record_id"].is_unique:
        raise ValueError("Duplicate reference IDs.")

    reference = reference.set_index(
        "raw_record_id"
    ).reindex(
        test["raw_record_id"]
    )

    if reference["predicted_category"].isna().any():
        raise ValueError("Reference alignment failed.")

    mismatches = int(np.sum(
        predictions !=
        reference["predicted_category"].to_numpy()
    ))

    print("\nRECORD PREDICTION VERIFICATION")
    print("Records compared:", len(test))
    print("Prediction mismatches:", mismatches)

    if mismatches != 0:
        raise ValueError(
            "Production predictions differ "
            "from evaluated predictions."
        )

    # Verify parent-window aggregation.

    prob_cols = [
        f"prob_{category}"
        for category in classes
    ]

    prob_df = pd.DataFrame(
        probabilities,
        columns=prob_cols
    )

    prob_df["parent_window_id"] = (
        test["parent_window_id"].to_numpy()
    )

    parent_probs = prob_df.groupby(
        "parent_window_id"
    )[prob_cols].mean()

    parent_predictions = encoder.inverse_transform(
        parent_probs.to_numpy().argmax(axis=1)
    )

    parent_reference = pd.read_csv(
        PROCESSED_DIR /
        "stage3_final_parent_predictions.csv"
    )

    if not parent_reference[
        "parent_window_id"
    ].is_unique:
        raise ValueError("Duplicate parent IDs.")

    parent_reference = (
        parent_reference
        .set_index("parent_window_id")
        .reindex(parent_probs.index)
    )

    parent_mismatches = int(np.sum(
        parent_predictions !=
        parent_reference[
            "predicted_category"
        ].to_numpy()
    ))

    print("\nPARENT PREDICTION VERIFICATION")
    print("Parents compared:", len(parent_probs))
    print("Prediction mismatches:", parent_mismatches)

    if parent_mismatches != 0:
        raise ValueError(
            "Parent prediction verification failed."
        )

    # Package model and preprocessing
    # information together.

    bundle = {
        "version": "stage3_record_v1",
        "model_name": MODEL_NAME,
        "model": model,
        "label_encoder": encoder,
        "classes": classes.tolist(),
        "feature_columns": feature_cols,
        "preprocessing_schema": schema,
        "primary_categories": PRIMARY_CATEGORIES,
        "alpha": ALPHA,
        "random_state": SEED,
        "aggregation": "soft",
        "training_records": len(train),
        "normal_confirmed_policy": (
            "Unclassified attack"
        )
    }

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save temporarily and verify loading
    # before publishing the final file.

    temp_path = model_path.with_suffix(
        ".tmp"
    )

    if temp_path.exists():
        raise FileExistsError(temp_path)

    try:

        joblib.dump(
            bundle,
            temp_path,
            compress=3
        )

        loaded = joblib.load(temp_path)

        loaded_probabilities = (
            loaded["model"].predict_proba(
                X_test[:100]
            )
        )

        if not np.allclose(
            loaded_probabilities,
            probabilities[:100],
            atol=1e-7
        ):
            raise ValueError(
                "Saved model verification failed."
            )

        if model_path.exists():
            raise FileExistsError(model_path)

        temp_path.rename(model_path)

    finally:

        if temp_path.exists():
            temp_path.unlink()

    size_mb = (
        model_path.stat().st_size /
        (1024 * 1024)
    )

    print("\nPRODUCTION MODEL SAVED")
    print("=" * 65)

    print("Path:", model_path)
    print(f"Model size: {size_mb:.2f} MB")
    print("Record mismatches:", mismatches)
    print("Parent mismatches:", parent_mismatches)
    print("Save/load verification: PASSED")

    print("\nSTAGE 3 PRODUCTION TRAINING COMPLETED")
    print("Existing models unchanged.")
    print("Dashboard integration pending.")


if __name__ == "__main__":
    main()
