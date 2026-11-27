
"""
Production Stage 3 inference pipeline.

Model: XGBoost
Alpha: 0.50
Aggregation: Soft probability voting
"""

import joblib
import numpy as np
import pandas as pd

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT /
    "models/xgb_stage3_production.joblib"
)


class Stage3Inference:

    def __init__(self, model_path=MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        bundle = joblib.load(model_path)

        self.model = bundle["model"]
        self.encoder = bundle["label_encoder"]
        self.classes = bundle["classes"]

        self.feature_columns = bundle[
            "feature_columns"
        ]

        self.schema = bundle[
            "preprocessing_schema"
        ]

        self.primary_categories = bundle[
            "primary_categories"
        ]

        self.window_size = self.schema[
            "parent_window_size"
        ]

        if len(self.feature_columns) != 165:
            raise ValueError(
                "Expected 165 model features."
            )

        if len(self.classes) != 10:
            raise ValueError(
                "Expected ten classes."
            )

        if list(self.encoder.classes_) != self.classes:
            raise ValueError(
                "Encoder class order mismatch."
            )

        if not np.array_equal(
            self.model.classes_,
            np.arange(len(self.classes))
        ):
            raise ValueError(
                "Model class order mismatch."
            )

    def preprocess(self, records):

        """Transform original traffic records."""

        if records.empty:
            raise ValueError("No records provided.")

        records = records.reset_index(drop=True)

        numeric_features = self.schema[
            "numeric_features"
        ]

        categorical_features = self.schema[
            "categorical_features"
        ]

        log_features = self.schema[
            "log_features"
        ]

        vocabulary = self.schema[
            "categorical_vocabulary"
        ]

        required = (
            numeric_features +
            categorical_features
        )

        missing = set(required) - set(records.columns)

        if missing:
            raise ValueError(
                f"Missing raw features: {sorted(missing)}"
            )

        features = records[
            numeric_features
        ].copy()

        for col in numeric_features:
            features[col] = pd.to_numeric(
                features[col],
                errors="raise"
            )

        for col in log_features:

            if (features[col] < 0).any():
                raise ValueError(
                    f"Negative values in {col}"
                )

            features[col] = np.log1p(
                features[col]
            )

        encoded_parts = [features]

        for col in categorical_features:

            values = records[col].astype(str)

            known_categories = vocabulary[col]

            encoded = pd.DataFrame({

                f"{col}_{category}":
                    (values == category)
                    .astype(np.int8)

                for category in known_categories
            })

            encoded[f"{col}__unknown"] = (
                ~values.isin(known_categories)
            ).astype(np.int8)

            encoded_parts.append(encoded)

        features = pd.concat(
            encoded_parts,
            axis=1
        )

        if not features.columns.is_unique:
            raise ValueError(
                "Duplicate feature columns."
            )

        if set(features.columns) != set(
            self.feature_columns
        ):
            raise ValueError(
                "Preprocessing schema mismatch."
            )

        return features[self.feature_columns]

    def predict_probabilities(
        self,
        records,
        preprocessed=False
    ):

        """Predict probabilities for traffic records."""

        if records.empty:
            raise ValueError("No records provided.")

        if preprocessed:

            missing = (
                set(self.feature_columns) -
                set(records.columns)
            )

            if missing:
                raise ValueError(
                    f"Missing features: {sorted(missing)}"
                )

            features = records[
                self.feature_columns
            ]

        else:

            features = self.preprocess(records)

        X = features.to_numpy(
            dtype=np.float32
        )

        if not np.isfinite(X).all():
            raise ValueError(
                "Non-finite input features."
            )

        probabilities = self.model.predict_proba(X)

        if probabilities.shape != (
            len(records),
            len(self.classes)
        ):
            raise ValueError(
                "Probability shape mismatch."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Invalid model probabilities."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            raise ValueError(
                "Invalid probability sums."
            )

        return probabilities

    def predict_records(
        self,
        records,
        preprocessed=False
    ):

        probabilities = self.predict_probabilities(
            records,
            preprocessed=preprocessed
        )

        predictions = self.encoder.inverse_transform(
            probabilities.argmax(axis=1)
        )

        return pd.DataFrame({

            "predicted_category": predictions,

            "confidence": probabilities.max(axis=1)

        }, index=records.index)

    def predict_window(
        self,
        records,
        preprocessed=False,
        confirmed_attack=True
    ):

        """Classify a single parent window."""

        if not 1 <= len(records) <= self.window_size:
            raise ValueError(
                f"Expected 1-{self.window_size} records."
            )

        probabilities = self.predict_probabilities(
            records,
            preprocessed=preprocessed
        )

        # Soft probability aggregation.

        mean_probabilities = probabilities.mean(
            axis=0
        )

        winning_index = int(
            mean_probabilities.argmax()
        )

        predicted_category = self.classes[
            winning_index
        ]

        category = predicted_category

        if not confirmed_attack:

            category = "Not flagged"

        elif predicted_category == "Normal":

            category = "Unclassified attack"

        record_predictions = (
            self.encoder.inverse_transform(
                probabilities.argmax(axis=1)
            )
        )

        distribution = (
            pd.Series(record_predictions)
            .value_counts()
            .to_dict()
        )

        return {

            "category": category,

            "predicted_category": predicted_category,

            "confidence": float(
                mean_probabilities[winning_index]
            ),

            "record_count": len(records),

            "record_distribution": {
                str(k): int(v)
                for k, v in distribution.items()
            },

            "category_probabilities": {

                category: float(probability)

                for category, probability in zip(
                    self.classes,
                    mean_probabilities
                )
            }
        }
