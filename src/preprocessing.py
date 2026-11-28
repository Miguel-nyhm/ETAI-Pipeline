"""
preprocessing.py
================

Week 4 — from a cleaned table to a model-ready, leak-safe recipe.

The Week 2/3 `preprocess()` (dropna + get_dummies + one split) is gone. In its
place: cleaning that keeps every row, a training-only duplicate drop, the
feature/target split, the locked-test-set split, and a `build_preprocessor()`
factory whose fitted steps (imputer/encoder/scaler) live *inside* the model
Pipeline — so they are re-learned on the training rows of every split and never
see held-out rows.

`flag_invalid_values()` now lives here (it's a cleaning rule); `src/data_diagnostics.py`
is deleted — its other functions were EDA-only and stay in the notebooks.

Three kinds of step, and where each may run:
  - stateless rule (clean_dataset, split_features_target): anywhere, incl. new data
  - training-data decision (drop_duplicate_rows): training file only, before the split
  - fitted step (impute/encode/scale): inside the Pipeline, fit on train rows only

Requires scikit-learn >= 1.9 and category_encoders (see requirements.txt).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler, MinMaxScaler, RobustScaler,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from category_encoders import CountEncoder


# --------------------------------------------------------------------------- #
# Cleaning (stateless rules — run on training data AND on data to predict)
# --------------------------------------------------------------------------- #
def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Convert impossible-but-present values to NaN, in place, per domain rule.

    ``rules`` maps a column to ``{"min": ..., "max": ...}`` (either bound optional).
    An age of -3 or a decile score of 15 is "missing" once this runs, even though
    ``.isna()`` would never have caught it. Returns a per-column violation report.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def _canonicalize_categories(df: pd.DataFrame, columns_and_maps: dict, placeholder_tokens: set) -> pd.DataFrame:
    """Map spelling variants of a category to one canonical label; placeholders -> NaN.
    Returns a copy — does not mutate the input."""
    out = df.copy()
    for col, mapping in columns_and_maps.items():
        if col not in out.columns:
            continue
        cleaned = out[col].astype(str).str.strip()
        out[col] = cleaned.str.lower().map(mapping).fillna(cleaned)
        out.loc[out[col].astype(str).str.strip().isin(placeholder_tokens), col] = np.nan
    return out


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """Apply the Week 3 diagnosis: coerce numeric-text columns, invalid/placeholder
    values -> NaN, canonicalize category spelling, drop redundant columns.

    ROW-PRESERVING (Week 4): every input row comes out, same order. Removing
    duplicate rows is a training-only decision and lives in `drop_duplicate_rows()`
    — at prediction time every row needs a prediction (a Kaggle submission needs
    one per id). Target-agnostic: safe on label-free inference data.
    """
    out = df.copy()
    tokens = set(diagnostics_config.get("placeholder_tokens", []))

    for col in diagnostics_config.get("numeric_text_columns", []):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col].replace(list(tokens), np.nan), errors="coerce")

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))

    out = _canonicalize_categories(out, diagnostics_config.get("canonical_categories", {}), tokens)

    drop_cols = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    out = out.drop(columns=drop_cols)
    return out


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """TRAINING DATA ONLY. Drop exact duplicate rows and repeated ids (keep first),
    so the same person isn't counted twice or split across dev/test. Run BEFORE
    `split_dev_test()`. Never call on data you're predicting for."""
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out


# --------------------------------------------------------------------------- #
# Features, target, and the locked test set
# --------------------------------------------------------------------------- #
def add_missingness_indicators(df: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """Add a `<col>_was_missing` flag for each MNAR column, BEFORE imputation — so the
    pattern survives a median/mode fill that can't carry it. Target-agnostic."""
    out = df.copy()
    for col in mnar_indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list):
    """Return (X, y, extras). `y` is None and `extras` has no target when called on
    label-free data. `race` and `score_text` are kept in `extras` for the fairness
    audit/comparison, never as features."""
    target = data_config["target"]
    sensitive_attr = data_config["sensitive_attr"]
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources)
    y = df[target] if target in df.columns else None

    extras_cols = [c for c in [sensitive_attr, "score_text"] if c in df.columns]
    extras = df[extras_cols].copy() if extras_cols else None

    always_drop = set(drop_columns) | {target, sensitive_attr}
    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]
    return X, y, extras


def split_dev_test(X, y, extras, test_size: float, random_state: int):
    """Carve out the LOCKED TEST SET (Week 4 — replaces split_train_test).

    Stratified split of X, y and extras together (kept row-aligned). The development
    set is everything we may learn from and compare on (CV splits it again into
    train/validation folds). The locked test set is never used to fit, tune, compare
    or choose — its size/seed live in config.yaml's `test_set` and never change again.
    """
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = train_test_split(
        X, y, extras, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, X_test, y_dev, y_test, extras_dev, extras_test


# --------------------------------------------------------------------------- #
# The recipe: build_preprocessor() — fitted INSIDE the model Pipeline
# --------------------------------------------------------------------------- #
_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    # requires scikit-learn >= 1.9 (cv accepts a splitter). On older sklearn use:
    #   TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=seed)
    "target": lambda seed: TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed)),
}

# Week 10: numeric imputers, one entry per `numeric_strategy` (like _SCALERS / _ENCODERS).
# Each takes the `imputation` config block and a seed. "iterative" is MICE with one completed
# dataset (each gap = the regression's best guess); "random_forest" is the missForest idea
# (each column predicted from the others by a random forest). All learn only from the FEATURE
# columns, never from the target, so they also run unchanged on the data we predict for.
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """Factory: a leak-safe ColumnTransformer for the chosen imputer/encoder/scaler
    (read from config, not hardcoded). Nothing is fit here — fitting happens on the
    training rows of each fold, because this object sits inside the model Pipeline.

    Week 10: numeric columns are SCALED FIRST, THEN IMPUTED. Distance- and model-based
    imputers (knn, iterative, random_forest) compare columns to one another, so every
    column must be on one scale; scikit-learn's scalers ignore NaN when they learn the
    scale, so scaling before imputing is safe. The numeric imputer is chosen by
    `numeric_strategy` ("median" keeps the earlier behaviour)."""
    encoder_name = preprocessing_config["encoder"]
    scaler_name = preprocessing_config["scaler"]
    numeric_features = preprocessing_config["numeric_features"]
    categorical_features = preprocessing_config["categorical_features"]
    mnar_indicator_sources = preprocessing_config.get("mnar_indicator_sources", [])
    imputation = preprocessing_config.get("imputation", {})
    seed = preprocessing_config.get("random_state")

    scaler_factory = _SCALERS[scaler_name]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder = _ENCODERS[encoder_name](seed)
    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[numeric_strategy](imputation, seed)),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"))),
        ("encode", encoder),
    ])
    indicator_cols = [f"{c}_was_missing" for c in mnar_indicator_sources]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
        ("indicators", "passthrough", indicator_cols),
    ])


# --------------------------------------------------------------------------- #
# Week 11: anomaly score as a learned Pipeline step (fitted inside each fold)
# --------------------------------------------------------------------------- #
class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Appends one column, `anomaly_score`, to the preprocessed features: how unusual each row is
    compared with the training rows (higher = more unusual). `method` is "isolation_forest"
    (the score is the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies)
    or "lof" (the Local Outlier Factor, about 1 for ordinary rows; `n_neighbors` should be
    larger than the largest group of identical rows). The detector is fitted on the training
    rows only and then scores any rows, so it runs unchanged in CV and on data to predict.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")
