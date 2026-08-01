"""ColumnTransformer for the 11 model features. Meant to live inside a Pipeline with
an estimator and be fit only on training folds -- never on the full dataset. See
src/leakage_audit.py for why that matters and how it's checked.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    binary_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])

    nominal_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, config.NUMERIC_CONTINUOUS_COLUMNS),
            ("binary", binary_pipeline, config.BINARY_COLUMNS),
            ("nominal", nominal_pipeline, config.NOMINAL_CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )
