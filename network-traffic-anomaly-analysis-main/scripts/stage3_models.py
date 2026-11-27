
"""
Stage 3 - Multiclass Attack Classification

Report-aligned comparative implementation:
1. Random Forest
2. XGBoost
3. LightGBM
4. Multilayer Perceptron (MLP)

Independent of the legacy Stage 3 implementation.
"""

import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# Experimental configuration

RANDOM_SEEDS = [42, 0, 1, 2, 3]

MODEL_NAMES = [
    "random_forest",
    "xgboost",
    "lightgbm",
    "mlp"
]

PRIMARY_CATEGORIES = [
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic"
]


# Model factory

def create_model(model_name, random_state=42):

    if model_name == "random_forest":

        return RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1
        )

    elif model_name == "xgboost":

        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )

    elif model_name == "lightgbm":

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.1,
            objective="multiclass",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1
        )

    elif model_name == "mlp":

        return MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=False,
            random_state=random_state
        )

    else:

        raise ValueError(
            f"Unknown Stage 3 model: {model_name}"
        )


# Common classifier interface

class Stage3Classifier:

    def __init__(self, model_name, random_state=42):

        self.model_name = model_name
        self.random_state = random_state

        self.model = create_model(
            model_name,
            random_state
        )

        self.label_encoder = LabelEncoder()

        # Scaling is required for MLP.
        # Tree-based models use original features.

        self.scaler = (
            StandardScaler()
            if model_name == "mlp"
            else None
        )

        self.classes_ = None
        self.feature_names_ = None
        self.is_fitted = False

    def _prepare_features(self, X):

        if self.feature_names_ is not None:

            if not hasattr(X, "columns"):
                raise ValueError(
                    "Expected a DataFrame with feature names."
                )

            X = X.loc[:, self.feature_names_]

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError(
                "Features must be a two-dimensional array."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        return X

    def fit(self, X_train, y_train):

        if hasattr(X_train, "columns"):
            self.feature_names_ = (
                X_train.columns.tolist()
            )

        X_train = self._prepare_features(X_train)

        # Convert string categories into integer labels

        y_encoded = self.label_encoder.fit_transform(
            y_train
        )

        self.classes_ = (
            self.label_encoder.classes_.tolist()
        )

        # Fit scaler only on training data

        if self.scaler is not None:

            X_train = self.scaler.fit_transform(
                X_train
            )

        self.model.fit(X_train, y_encoded)

        self.is_fitted = True

        return self

    def predict(self, X):

        if not self.is_fitted:
            raise RuntimeError(
                "Model must be trained before prediction."
            )

        X = self._prepare_features(X)

        if self.scaler is not None:
            X = self.scaler.transform(X)

        predictions = self.model.predict(X)

        predictions = np.asarray(
            predictions,
            dtype=int
        )

        # Convert integers back to original attack names

        return self.label_encoder.inverse_transform(
            predictions
        )

    def predict_proba(self, X):

        if not self.is_fitted:
            raise RuntimeError(
                "Model must be trained before prediction."
            )

        X = self._prepare_features(X)

        if self.scaler is not None:
            X = self.scaler.transform(X)

        return self.model.predict_proba(X)

    def save(self, filepath):

        if not self.is_fitted:
            raise RuntimeError(
                "Cannot save an untrained model."
            )

        filepath = Path(filepath)

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Protect existing models

        if filepath.exists():
            raise FileExistsError(
                f"Model already exists: {filepath}"
            )

        artifact = {
            "model_name": self.model_name,
            "random_state": self.random_state,
            "model": self.model,
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "classes": self.classes_,
            "feature_names": self.feature_names_
        }

        joblib.dump(artifact, filepath)

        print("Model saved:", filepath)

    @classmethod
    def load(cls, filepath):

        artifact = joblib.load(filepath)

        instance = cls(
            artifact["model_name"],
            artifact["random_state"]
        )

        instance.model = artifact["model"]
        instance.scaler = artifact["scaler"]

        instance.label_encoder = (
            artifact["label_encoder"]
        )

        instance.classes_ = artifact["classes"]

        instance.feature_names_ = (
            artifact["feature_names"]
        )

        instance.is_fitted = True

        return instance


# Multiclass evaluation

def evaluate_stage3(
    y_true,
    y_pred,
    labels=None
):

    return {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )
    }


def get_confusion_matrix(
    y_true,
    y_pred,
    labels=None
):

    return confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )


def get_classification_report(
    y_true,
    y_pred,
    labels=None
):

    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )
