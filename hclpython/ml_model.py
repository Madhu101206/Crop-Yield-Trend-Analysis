"""
ml_model.py - Machine Learning Module for Crop Yield Trend Analysis

Provides utilities for training regression models on agricultural data,
evaluating performance, predicting future yields, and interpreting
feature importances.
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# 1. Feature Preparation
# ---------------------------------------------------------------------------

def prepare_features(
    df: pd.DataFrame,
    col_mapping: Dict[str, str],
    target: str = "yield",
) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, LabelEncoder]]:
    """Prepare features and target variable for model training.

    Parameters
    ----------
    df : pd.DataFrame
        Raw agricultural dataset.
    col_mapping : dict
        Mapping of logical names to actual column names.  Expected keys
        include ``'yield'``, ``'production'``, ``'area'``, ``'year'``,
        ``'crop'``, ``'state'``, ``'season'``, and optionally
        ``'rainfall'`` and ``'temperature'``.
    target : str, optional
        Which column to predict — ``'yield'`` or ``'production'``
        (default ``'yield'``).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (numeric + encoded categoricals).
    y : pd.Series
        Target variable.
    feature_names : list[str]
        Ordered list of feature column names in *X*.
    label_encoders : dict[str, LabelEncoder]
        Fitted ``LabelEncoder`` instances keyed by logical column name.
    """
    if target not in ("yield", "production"):
        raise ValueError(f"target must be 'yield' or 'production', got '{target}'")

    target_col = col_mapping.get(target)
    if target_col is None or target_col not in df.columns:
        raise KeyError(
            f"Target column '{target}' not found in col_mapping or DataFrame."
        )

    work = df.copy()

    # --- numeric feature candidates ---
    numeric_keys = ["area", "year"]
    optional_numeric = ["rainfall", "temperature"]
    numeric_cols: List[str] = []
    for key in numeric_keys + optional_numeric:
        col = col_mapping.get(key)
        if col and col in work.columns:
            numeric_cols.append(col)

    # --- categorical feature candidates ---
    categorical_keys = ["crop", "state", "season"]
    categorical_cols: List[str] = []
    label_encoders: Dict[str, LabelEncoder] = {}

    for key in categorical_keys:
        col = col_mapping.get(key)
        if col and col in work.columns:
            categorical_cols.append(col)
            le = LabelEncoder()
            work[col] = work[col].astype(str)
            work[col] = le.fit_transform(work[col])
            label_encoders[key] = le

    # --- assemble features & target ---
    feature_cols = numeric_cols + categorical_cols
    if not feature_cols:
        raise ValueError("No usable feature columns found in the DataFrame.")

    cols_needed = feature_cols + [target_col]
    work = work[cols_needed].dropna()

    X = work[feature_cols]
    y = work[target_col]
    feature_names = list(X.columns)

    return X, y, feature_names, label_encoders


# ---------------------------------------------------------------------------
# 2. Model Training
# ---------------------------------------------------------------------------

def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "random_forest",
    test_size: float = 0.2,
) -> Tuple[Any, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train a regression model on the prepared feature set.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    model_type : str, optional
        ``'random_forest'`` (default) or ``'linear_regression'``.
    test_size : float, optional
        Fraction of data reserved for testing (default 0.2).

    Returns
    -------
    model : estimator
        Fitted scikit-learn model.
    X_train, X_test : pd.DataFrame
        Training / testing feature matrices.
    y_train, y_test : pd.Series
        Training / testing target vectors.
    """
    if model_type not in ("random_forest", "linear_regression"):
        raise ValueError(
            f"model_type must be 'random_forest' or 'linear_regression', "
            f"got '{model_type}'"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    if model_type == "linear_regression":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 3. Model Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """Evaluate a trained model on the test set.

    Parameters
    ----------
    model : estimator
        A fitted scikit-learn regression model.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        True target values for the test set.

    Returns
    -------
    dict
        Dictionary with keys ``r2_score``, ``mae``, ``rmse``, and ``mape``.
    """
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # MAPE — guard against zero values in y_test
    non_zero_mask = y_test != 0
    if non_zero_mask.sum() > 0:
        mape = float(
            np.mean(np.abs((y_test[non_zero_mask] - y_pred[non_zero_mask]) / y_test[non_zero_mask])) * 100
        )
    else:
        mape = float("inf")

    return {
        "r2_score": round(r2, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
    }


# ---------------------------------------------------------------------------
# 4. Future Prediction
# ---------------------------------------------------------------------------

def predict_future(
    model: Any,
    df: pd.DataFrame,
    col_mapping: Dict[str, str],
    label_encoders: Dict[str, LabelEncoder],
    years_ahead: int = 3,
) -> pd.DataFrame:
    """Generate yield predictions for future years.

    For every unique (crop, state, season) combination in *df*, the function
    creates rows for each future year (max_year + 1 … max_year + years_ahead)
    and uses *model* to predict yield.

    Parameters
    ----------
    model : estimator
        A fitted scikit-learn model.
    df : pd.DataFrame
        Original (raw) dataset — **before** label-encoding.
    col_mapping : dict
        Same column mapping used during ``prepare_features``.
    label_encoders : dict[str, LabelEncoder]
        Fitted encoders returned by ``prepare_features``.
    years_ahead : int, optional
        Number of future years to predict (default 3).

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the future year, crop, state, season, and
        predicted yield for each combination.
    """
    year_col = col_mapping.get("year")
    area_col = col_mapping.get("area")
    crop_col = col_mapping.get("crop")
    state_col = col_mapping.get("state")
    season_col = col_mapping.get("season")
    yield_col = col_mapping.get("yield", "predicted_yield")

    if year_col is None or year_col not in df.columns:
        raise KeyError("Year column is required for future predictions.")

    max_year = int(df[year_col].max())
    future_years = list(range(max_year + 1, max_year + 1 + years_ahead))

    # Determine the grouping columns that are available
    group_keys: List[str] = []
    for key, col in [("crop", crop_col), ("state", state_col), ("season", season_col)]:
        if col and col in df.columns:
            group_keys.append(key)

    group_cols = [col_mapping[k] for k in group_keys]

    if group_cols:
        unique_combos = df[group_cols].drop_duplicates()
    else:
        unique_combos = pd.DataFrame({"_dummy": [0]})

    future_rows: List[Dict[str, Any]] = []

    for _, combo in unique_combos.iterrows():
        # Subset of original data for this combination (to compute mean area, etc.)
        mask = pd.Series(True, index=df.index)
        for gc in group_cols:
            mask &= df[gc] == combo[gc]
        subset = df.loc[mask]

        # Mean area for this group (fallback to overall mean)
        mean_area = (
            subset[area_col].mean()
            if (area_col and area_col in df.columns)
            else 0
        )

        for yr in future_years:
            row: Dict[str, Any] = {}

            # --- numeric features ---
            if year_col and year_col in df.columns:
                row[year_col] = yr
            if area_col and area_col in df.columns:
                row[area_col] = mean_area

            # Optional numeric features: use group-level or global mean
            for opt_key in ["rainfall", "temperature"]:
                opt_col = col_mapping.get(opt_key)
                if opt_col and opt_col in df.columns:
                    row[opt_col] = (
                        subset[opt_col].mean()
                        if not subset[opt_col].isna().all()
                        else df[opt_col].mean()
                    )

            # --- categorical features (label-encoded) ---
            for key in group_keys:
                col = col_mapping[key]
                le = label_encoders.get(key)
                raw_value = combo[col]
                if le is not None:
                    # Encode with the fitted LabelEncoder
                    try:
                        row[col] = le.transform([str(raw_value)])[0]
                    except ValueError:
                        # Unseen label — assign -1
                        row[col] = -1
                else:
                    row[col] = raw_value

            # Store the original (human-readable) values for the output
            row["_year"] = yr
            for key in group_keys:
                row[f"_{key}"] = combo[col_mapping[key]]

            future_rows.append(row)

    if not future_rows:
        return pd.DataFrame()

    future_df = pd.DataFrame(future_rows)

    # Build feature matrix in the same column order the model was trained on
    feature_cols: List[str] = []
    for key in ["area", "year", "rainfall", "temperature"]:
        col = col_mapping.get(key)
        if col and col in future_df.columns:
            feature_cols.append(col)
    for key in ["crop", "state", "season"]:
        col = col_mapping.get(key)
        if col and col in future_df.columns:
            feature_cols.append(col)

    X_future = future_df[feature_cols].astype(float)
    predictions = model.predict(X_future)

    # Assemble a clean output DataFrame
    output = pd.DataFrame()
    output["year"] = future_df["_year"].values
    for key in group_keys:
        output[key] = future_df[f"_{key}"].values
    output["predicted_yield"] = np.round(predictions, 2)

    return output


# ---------------------------------------------------------------------------
# 5. Feature Importance
# ---------------------------------------------------------------------------

def get_feature_importance(
    model: Any,
    feature_names: List[str],
) -> Dict[str, float]:
    """Extract and rank feature importances from a trained model.

    Parameters
    ----------
    model : estimator
        A fitted ``RandomForestRegressor`` or ``LinearRegression`` model.
    feature_names : list[str]
        Feature names corresponding to columns in the training data.

    Returns
    -------
    dict[str, float]
        Feature names mapped to their importance scores, sorted in
        descending order.
    """
    if hasattr(model, "feature_importances_"):
        # Tree-based models (RandomForest, GradientBoosting, etc.)
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        # Linear models — use absolute coefficient values
        importances = np.abs(model.coef_)
    else:
        raise AttributeError(
            "Model does not expose feature_importances_ or coef_. "
            "Cannot extract feature importance."
        )

    if len(importances) != len(feature_names):
        raise ValueError(
            f"Length mismatch: {len(importances)} importances vs "
            f"{len(feature_names)} feature names."
        )

    importance_dict = dict(zip(feature_names, importances))

    # Sort descending by importance
    sorted_importance = dict(
        sorted(importance_dict.items(), key=lambda item: item[1], reverse=True)
    )

    return sorted_importance
