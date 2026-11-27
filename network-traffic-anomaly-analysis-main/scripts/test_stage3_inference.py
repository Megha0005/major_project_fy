
import time
import numpy as np
import pandas as pd

from stage3_inference import Stage3Inference
from config import RAW_DIR, PROCESSED_DIR


def main():

    classifier = Stage3Inference()

    print("Production XGBoost loaded successfully.")
    print("Features:", len(classifier.feature_columns))
    print("Classes:", classifier.classes)

    raw = pd.read_csv(
        RAW_DIR / "UNSW_NB15_testing-set.csv"
    ).reset_index(drop=True)

    prepared = pd.read_csv(
        PROCESSED_DIR /
        "stage3_record_test_dataset.csv"
    )

    record_reference = pd.read_csv(
        PROCESSED_DIR /
        "stage3_final_record_predictions.csv"
    ).set_index("raw_record_id")

    parent_reference = pd.read_csv(
        PROCESSED_DIR /
        "stage3_final_parent_predictions.csv"
    ).set_index("parent_window_id")

    assert len(raw) == 82332
    assert len(prepared) == len(raw)

    assert np.array_equal(
        prepared["raw_record_id"].to_numpy(),
        raw.index.to_numpy()
    )

    # Test preprocessing.

    features = classifier.preprocess(raw)

    expected_features = prepared[
        classifier.feature_columns
    ]

    np.testing.assert_allclose(

        features.to_numpy(dtype=np.float32),

        expected_features.to_numpy(dtype=np.float32),

        rtol=1e-6,
        atol=1e-7
    )

    print("\nPREPROCESSING VERIFICATION")
    print("Records:", len(features))
    print("Features:", features.shape[1])
    print("Feature alignment: PASSED")

    # Test record-level predictions.

    start = time.perf_counter()

    predictions = classifier.predict_records(
        features,
        preprocessed=True
    )

    inference_time = time.perf_counter() - start

    expected = record_reference.reindex(
        raw.index
    )["predicted_category"].to_numpy()

    record_mismatches = int(np.sum(

        predictions["predicted_category"].to_numpy()

        != expected
    ))

    print("\nRECORD PREDICTION VERIFICATION")
    print("Records compared:", len(predictions))
    print("Mismatches:", record_mismatches)

    assert record_mismatches == 0

    # Test parent-window inference.

    parent_mismatches = 0
    cascade_mismatches = 0
    parent_count = 0
    confirmed_count = 0
    timings = []

    for parent_id, group in features.groupby(
        features.index // classifier.window_size
    ):

        reference = parent_reference.loc[parent_id]

        confirmed = bool(reference["final_pred"])

        start = time.perf_counter()

        result = classifier.predict_window(
            group,
            preprocessed=True,
            confirmed_attack=confirmed
        )

        timings.append(
            time.perf_counter() - start
        )

        if (
            result["predicted_category"] !=
            reference["predicted_category"]
        ):
            parent_mismatches += 1

        if (
            result["category"] !=
            reference["cascade_category"]
        ):
            cascade_mismatches += 1

        parent_count += 1
        confirmed_count += int(confirmed)

    print("\nPARENT PREDICTION VERIFICATION")
    print("Parents compared:", parent_count)
    print("Parent mismatches:", parent_mismatches)
    print("Cascade mismatches:", cascade_mismatches)
    print("Confirmed windows:", confirmed_count)

    assert parent_count == 824
    assert confirmed_count == 457
    assert parent_mismatches == 0
    assert cascade_mismatches == 0

    print("\nINFERENCE TIMING")

    print(
        f"Batch record inference: "
        f"{inference_time:.4f} seconds"
    )

    print(
        f"Mean single-window inference: "
        f"{np.mean(timings) * 1000:.4f} ms"
    )

    print(
        f"95th percentile window inference: "
        f"{np.percentile(timings, 95) * 1000:.4f} ms"
    )

    print("\nALL INFERENCE TESTS PASSED")
    print("No models retrained.")
    print("Existing production models unchanged.")
    print("Ready for Replay Monitor integration.")


if __name__ == "__main__":
    main()
