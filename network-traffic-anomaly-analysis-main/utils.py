import streamlit as st
import joblib
import pandas as pd
import json
from scripts.config import MODEL_DIR, PROCESSED_DIR

@st.cache_resource
def load_pipeline():
    """Loads the full 3-stage detection pipeline."""
    # Stage 1: Isolation Forest (anomaly detection)
    iso = joblib.load(MODEL_DIR / 'isolation_forest.pkl')
    # Shared scaler
    scaler = joblib.load(MODEL_DIR / 'scaler.pkl')
    # Stage 2: Random Forest (false-positive reduction)
    rf = joblib.load(MODEL_DIR / 'rf_stage2.pkl')

    # Stage 3: Attack Category Classifier (loads only if model file exists)
    s3_model   = None
    s3_scaler  = None
    s3_classes = None
    s3_path = MODEL_DIR / 'rf_stage3_category.pkl'
    if s3_path.exists():
        s3_model   = joblib.load(MODEL_DIR / 'rf_stage3_category.pkl')
        s3_scaler  = joblib.load(MODEL_DIR / 'rf_stage3_category_scaler.pkl')
        s3_classes = joblib.load(MODEL_DIR / 'rf_stage3_category_classes.pkl')

    return iso, scaler, rf, 0.0262, s3_model, s3_scaler, s3_classes


@st.cache_data
def load_data():
    df_windowed  = pd.read_csv(PROCESSED_DIR / 'test_windowed_results.csv')
    df_normal    = pd.read_csv(PROCESSED_DIR / 'normal_windowed.csv')
    attack_stats = pd.read_csv(PROCESSED_DIR / 'attack_category_results.csv')

    with open(PROCESSED_DIR / 'windowed_columns.json') as f:
        expected_cols = json.load(f)

    return df_windowed, df_normal, attack_stats, expected_cols


def predict_window(window_features, feature_cols, scaler, s1_model, s2_model,
                   s3_model=None, s3_scaler=None, s3_classes=None):
    """
    Run a single window through the full 3-stage pipeline.

    Returns
    -------
    score     : float  – Stage 1 suspicion score (higher = more suspicious)
    threshold : float  – Decision threshold for Stage 1
    s1        : int    – 1 if Stage 1 flagged the window, else 0
    s2        : int    – 1 if Stage 2 confirmed attack, else 0
    category  : str    – Attack category from Stage 3, or '' if not an attack
    """
    X = window_features[feature_cols].values

    X_scaled = scaler.transform(X)

    # Stage 1
    raw_score = s1_model.decision_function(X_scaled)[0]
    score     = -raw_score
    threshold = -0.0262
    s1        = int(raw_score < 0.0262)

    # Stage 2
    s2 = s1
    if s1 == 1:
        s2 = int(s2_model.predict(X)[0])

    # Stage 3 — only runs when Stage 2 confirms an attack
    category = ''
    if s2 == 1 and s3_model is not None and s3_scaler is not None:
        X_s3 = s3_scaler.transform(X)
        category = str(s3_model.predict(X_s3)[0])

    return score, threshold, s1, s2, category


# ==========================================================
# Improved Stage 3 Production Pipeline
# ==========================================================

from scripts.stage3_inference import Stage3Inference
from scripts.config import RAW_DIR, BEST_THRESHOLD


@st.cache_resource
def load_production_pipeline():

    """Load the improved three-stage pipeline."""

    iso = joblib.load(
        MODEL_DIR / "isolation_forest.pkl"
    )

    scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    rf = joblib.load(
        MODEL_DIR / "rf_stage2.pkl"
    )

    stage3 = Stage3Inference()

    return iso, scaler, rf, BEST_THRESHOLD, stage3


@st.cache_data
def load_replay_records():

    """Load original official test records."""

    records = pd.read_csv(
        RAW_DIR / "UNSW_NB15_testing-set.csv"
    ).reset_index(drop=True)

    if len(records) != 82332:
        raise ValueError(
            "Unexpected official test record count."
        )

    return records


def predict_production_window(
    window_features,
    feature_cols,
    scaler,
    s1_model,
    s2_model,
    stage3,
    raw_records,
    model_threshold=BEST_THRESHOLD
):

    """Run the improved three-stage pipeline."""

    if len(window_features) != 1:
        raise ValueError(
            "Expected one parent window."
        )

    X = window_features[
        feature_cols
    ].to_numpy()

    X_scaled = scaler.transform(X)

    # Stage 1: Isolation Forest.

    raw_score = float(
        s1_model.decision_function(
            X_scaled
        )[0]
    )

    score = -raw_score

    threshold = -model_threshold

    s1 = int(
        raw_score < model_threshold
    )

    # Stage 2: Random Forest.

    s2 = 0

    if s1 == 1:

        s2 = int(
            s2_model.predict(X)[0]
        )

    # Stage 3: Production XGBoost.

    category = ""
    confidence = None
    stage3_result = None

    if s2 == 1:

        stage3_result = stage3.predict_window(
            raw_records,
            preprocessed=False,
            confirmed_attack=True
        )

        category = stage3_result["category"]

        confidence = stage3_result["confidence"]

    return {
        "score": score,
        "threshold": threshold,
        "stage1": s1,
        "final": s2,
        "category": category,
        "confidence": confidence,
        "stage3_result": stage3_result
    }
