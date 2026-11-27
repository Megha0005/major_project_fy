
"""
Compare experimental live flow features against
the original UNSW-NB15 training dataset.

This script does not retrain models or classify
live traffic as normal or malicious.
"""

import json
import numpy as np
import pandas as pd

from scapy.all import sniff, conf

from config import RAW_DIR, PROCESSED_DIR
from flow_tracker import FlowTracker

from live_feature_extractor import (
    RAW_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    extract_flow_batch
)


def capture_live_features():

    tracker = FlowTracker()

    completed = []

    def handle_packet(packet):

        completed.extend(
            tracker.process_packet(packet)
        )

    print("\nLIVE TRAFFIC CAPTURE")

    print("Interface:", conf.iface)

    print(
        "Capturing up to 5000 packets "
        "for 120 seconds..."
    )

    print(
        "Browse websites normally "
        "during the capture."
    )

    sniff(
        iface=conf.iface,
        count=5000,
        timeout=120,
        prn=handle_packet,
        store=False
    )

    completed.extend(tracker.flush())

    print("\nCAPTURE STATISTICS")

    for key, value in tracker.statistics().items():

        print(f"{key}: {value}")

    if not completed:

        raise RuntimeError(
            "No supported flows captured."
        )

    df = extract_flow_batch(completed)

    df["termination_reason"] = [
        flow.termination_reason
        for flow in completed
    ]

    df["ip_version"] = [
        flow.ip_version
        for flow in completed
    ]

    return df


def compare_numeric(train, normal, live):

    rows = []

    for col in NUMERIC_FEATURES:

        t = train[col].astype(float)
        n = normal[col].astype(float)
        l = live[col].astype(float)

        lower = float(t.quantile(0.01))
        upper = float(t.quantile(0.99))

        outside = (
            (l < lower) |
            (l > upper)
        ).mean() * 100

        outside_full = (
            (l < t.min()) |
            (l > t.max())
        ).mean() * 100

        rows.append({

            "feature": col,

            "train_min": t.min(),
            "train_max": t.max(),

            "train_median": t.median(),
            "normal_median": n.median(),
            "live_median": l.median(),

            "train_p01": lower,
            "train_p99": upper,

            "live_min": l.min(),
            "live_max": l.max(),

            "outside_p01_p99_pct": outside,

            "outside_train_range_pct":
                outside_full
        })

    return pd.DataFrame(rows)


def compare_categorical(train, normal, live, schema):

    rows = []

    vocabulary = schema[
        "categorical_vocabulary"
    ]

    for col in CATEGORICAL_FEATURES:

        train_values = set(
            train[col].astype(str)
        )

        model_values = set(
            vocabulary[col]
        )

        live_values = set(
            live[col].astype(str)
        )

        unknown_values = (
            live_values - model_values
        )

        unknown_count = int(
            (~live[col].astype(str).isin(
                model_values
            )).sum()
        )

        print(f"\n{col.upper()}")

        print(
            "Training categories:",
            len(train_values)
        )

        print(
            "Model vocabulary size:",
            len(model_values)
        )

        print(
            "Live categories:",
            sorted(live_values)
        )

        print(
            "Unknown model categories:",
            sorted(unknown_values)
        )

        print(
            "Unknown records:",
            unknown_count
        )

        t = train[col].astype(str)
        n = normal[col].astype(str)
        l = live[col].astype(str)

        for value in sorted(
            train_values | live_values
        ):

            rows.append({

                "feature": col,

                "category": value,

                "train_pct":
                    (t == value).mean() * 100,

                "normal_pct":
                    (n == value).mean() * 100,

                "live_pct":
                    (l == value).mean() * 100,

                "known_to_model":
                    value in model_values
            })

    return pd.DataFrame(rows)


def main():

    print("LIVE FEATURE COMPATIBILITY AUDIT")

    train = pd.read_csv(
        RAW_DIR /
        "UNSW_NB15_training-set.csv"
    )

    normal = train[
        train["label"] == 0
    ].copy()

    with open(

        PROCESSED_DIR /
        "stage3_record_features.json",

        encoding="utf-8"

    ) as f:

        schema = json.load(f)

    print("\nREFERENCE DATASET")

    print("Training records:", len(train))

    print("Normal records:", len(normal))

    print(
        "Production encoded features:",
        len(schema["feature_columns"])
    )

    missing = [

        col for col in RAW_FEATURES

        if col not in train.columns
    ]

    if missing:

        raise ValueError(
            f"Missing training features: {missing}"
        )

    live = capture_live_features()

    numeric = live[
        NUMERIC_FEATURES
    ].to_numpy(dtype=float)

    assert np.isfinite(numeric).all()
    assert (numeric >= 0).all()

    assert not live[
        RAW_FEATURES
    ].isna().any().any()

    print("\nLIVE FEATURE SUMMARY")

    print("Flow records:", len(live))

    print("Raw features:", len(RAW_FEATURES))

    print("\nIP VERSION DISTRIBUTION")

    print(
        live["ip_version"]
        .value_counts()
        .to_string()
    )

    print("\nFLOW TERMINATION DISTRIBUTION")

    print(
        live["termination_reason"]
        .value_counts()
        .to_string()
    )

    numeric_report = compare_numeric(
        train, normal, live
    )

    print("\nNUMERIC COMPATIBILITY")

    print(
        numeric_report.round(4)
        .to_string(index=False)
    )

    print("\nCATEGORICAL COMPATIBILITY")

    categorical_report = compare_categorical(
        train, normal, live, schema
    )

    print("\nOBSERVED CATEGORY DISTRIBUTIONS")

    print(

        categorical_report[
            categorical_report["live_pct"] > 0
        ].round(4).to_string(index=False)
    )

    # Verify production preprocessing only.
    # No live attack predictions are generated.

    from stage3_inference import Stage3Inference

    classifier = Stage3Inference()

    encoded = classifier.preprocess(
        live[RAW_FEATURES]
    )

    assert encoded.shape == (
        len(live), 165
    )

    assert list(encoded.columns) == (
        classifier.feature_columns
    )

    assert np.isfinite(
        encoded.to_numpy(dtype=float)
    ).all()

    print("\nPRODUCTION PREPROCESSING")

    print("Encoded shape:", encoded.shape)

    print("Feature order: PASSED")
    print("Finite encoded values: PASSED")

    unknown_columns = [

        col for col in encoded.columns

        if col.endswith("__unknown")
    ]

    print("\nUNKNOWN CATEGORY INDICATORS")

    for col in unknown_columns:

        print(
            f"{col}: "
            f"{int(encoded[col].sum())}"
        )

    # Save feature-only audit results.
    # No IP addresses or packet payloads are saved.

    live.to_csv(

        PROCESSED_DIR /
        "live_feature_sample.csv",

        index=False
    )

    numeric_report.to_csv(

        PROCESSED_DIR /
        "live_numeric_compatibility.csv",

        index=False
    )

    categorical_report.to_csv(

        PROCESSED_DIR /
        "live_categorical_compatibility.csv",

        index=False
    )

    print("\nWINDOW AVAILABILITY")

    print(
        "Complete 100-flow groups:",
        len(live) // 100
    )

    print(
        "Remaining flows:",
        len(live) % 100
    )

    print("\nAUDIT FILES SAVED")

    print("live_feature_sample.csv")
    print("live_numeric_compatibility.csv")
    print("live_categorical_compatibility.csv")

    print("\nSCHEMA COMPATIBILITY: PASSED")

    print(
        "Statistical and semantic compatibility "
        "requires further review."
    )

    print("No live attack predictions generated.")
    print("No models retrained.")


if __name__ == "__main__":

    main()
