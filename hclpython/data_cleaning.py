"""
data_cleaning.py
================
Data cleaning module for the Crop Yield Trend Analysis Streamlit project.

Provides utilities to inspect, clean, and standardize agricultural datasets
before they are used for analysis and visualization. Each function is
designed to be used independently or composed together via `clean_dataset`.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Missing-value summary
# ---------------------------------------------------------------------------

def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of columns that contain missing values.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame to inspect.

    Returns
    -------
    pd.DataFrame
        A DataFrame with columns ``column``, ``missing_count``, and
        ``missing_percentage``, filtered to only those columns that have
        at least one missing value.  The rows are sorted in descending
        order of ``missing_count``.

    Raises
    ------
    TypeError
        If *df* is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100 if len(df) > 0 else missing_count * 0.0

    summary = pd.DataFrame({
        "column": missing_count.index,
        "missing_count": missing_count.values,
        "missing_percentage": missing_pct.values.round(2),
    })

    # Keep only columns with at least one missing value
    summary = summary[summary["missing_count"] > 0]
    summary = summary.sort_values("missing_count", ascending=False).reset_index(drop=True)
    return summary


# ---------------------------------------------------------------------------
# 2. Handle missing values
# ---------------------------------------------------------------------------

def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "auto",
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Fill or drop missing values in *df*.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame (will **not** be mutated).
    strategy : str, optional
        * ``'auto'`` (default) – fill numeric columns with the **median**
          and categorical/object columns with the **mode**.
        * ``'drop'`` – drop every row that contains at least one missing
          value.

    Returns
    -------
    cleaned_df : pd.DataFrame
        A copy of *df* with missing values handled.
    actions : dict[str, str]
        A mapping of ``{column_name: description_of_action}`` for each
        column that was affected.

    Raises
    ------
    TypeError
        If *df* is not a pandas DataFrame.
    ValueError
        If *strategy* is not one of ``'auto'`` or ``'drop'``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if strategy not in ("auto", "drop"):
        raise ValueError(f"strategy must be 'auto' or 'drop', got '{strategy}'.")

    cleaned_df = df.copy()
    actions: Dict[str, str] = {}

    if strategy == "drop":
        rows_before = len(cleaned_df)
        cleaned_df = cleaned_df.dropna()
        rows_dropped = rows_before - len(cleaned_df)
        actions["_global"] = f"Dropped {rows_dropped} row(s) containing missing values"
        return cleaned_df, actions

    # strategy == 'auto'
    for col in cleaned_df.columns:
        missing = cleaned_df[col].isnull().sum()
        if missing == 0:
            continue

        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
            fill_value = cleaned_df[col].median()
            cleaned_df[col] = cleaned_df[col].fillna(fill_value)
            actions[col] = f"Filled {missing} missing value(s) with median ({fill_value})"
        else:
            # Categorical / object – use mode (most frequent value)
            mode_series = cleaned_df[col].mode()
            if len(mode_series) > 0:
                fill_value = mode_series.iloc[0]
                cleaned_df[col] = cleaned_df[col].fillna(fill_value)
                actions[col] = f"Filled {missing} missing value(s) with mode ('{fill_value}')"
            else:
                actions[col] = f"{missing} missing value(s) – no mode available, left unchanged"

    return cleaned_df, actions


# ---------------------------------------------------------------------------
# 3. Remove duplicates
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows from *df*.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame (will **not** be mutated).

    Returns
    -------
    cleaned_df : pd.DataFrame
        A copy of *df* with duplicate rows removed, keeping the first
        occurrence.
    duplicates_removed : int
        The number of duplicate rows that were removed.

    Raises
    ------
    TypeError
        If *df* is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    duplicates_count = df.duplicated().sum()
    cleaned_df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return cleaned_df, int(duplicates_count)


# ---------------------------------------------------------------------------
# 4. Correct data types
# ---------------------------------------------------------------------------

def correct_data_types(
    df: pd.DataFrame,
    col_mapping: Dict[str, str],
) -> pd.DataFrame:
    """Convert columns to their expected data types based on *col_mapping*.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame (will **not** be mutated).
    col_mapping : dict[str, str]
        A mapping of ``{column_name: role}`` where *role* is one of:

        * ``'year'`` → converted to ``int`` (via nullable ``Int64``).
        * ``'production'``, ``'area'``, ``'yield'``, ``'rainfall'``,
          ``'temperature'`` → converted to ``float64``.

        Columns whose role is not in the list above are left untouched.

    Returns
    -------
    pd.DataFrame
        A copy of *df* with corrected data types.

    Raises
    ------
    TypeError
        If *df* is not a pandas DataFrame or *col_mapping* is not a dict.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if not isinstance(col_mapping, dict):
        raise TypeError(f"Expected a dict for col_mapping, got {type(col_mapping).__name__}.")

    corrected_df = df.copy()

    float_roles = {"production", "area", "yield", "rainfall", "temperature"}

    for col, role in col_mapping.items():
        if col not in corrected_df.columns:
            continue  # Skip columns that don't exist in the DataFrame

        role_lower = role.strip().lower()

        try:
            if role_lower == "year":
                # Convert to numeric first (coerce errors), then to nullable int
                corrected_df[col] = pd.to_numeric(corrected_df[col], errors="coerce")
                corrected_df[col] = corrected_df[col].astype("Int64")

            elif role_lower in float_roles:
                corrected_df[col] = pd.to_numeric(corrected_df[col], errors="coerce")
                corrected_df[col] = corrected_df[col].astype("float64")

        except Exception as exc:  # noqa: BLE001
            # Gracefully skip columns that cannot be converted
            print(f"Warning: Could not convert column '{col}' to {role_lower} – {exc}")

    return corrected_df


# ---------------------------------------------------------------------------
# 5. Standardize name columns
# ---------------------------------------------------------------------------

def standardize_names(
    df: pd.DataFrame,
    columns: List[str],
) -> pd.DataFrame:
    """Standardize string columns: strip whitespace, title-case, and
    collapse multiple spaces into a single space.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame (will **not** be mutated).
    columns : list[str]
        Column names to standardize.  Non-existent columns are silently
        skipped.

    Returns
    -------
    pd.DataFrame
        A copy of *df* with the specified columns standardized.

    Raises
    ------
    TypeError
        If *df* is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    standardized_df = df.copy()

    for col in columns:
        if col not in standardized_df.columns:
            continue

        if not pd.api.types.is_string_dtype(standardized_df[col]):
            # Attempt to cast to string; skip if it fails
            try:
                standardized_df[col] = standardized_df[col].astype(str)
            except Exception:
                continue

        standardized_df[col] = (
            standardized_df[col]
            .str.strip()                             # Remove leading/trailing whitespace
            .str.title()                              # Convert to Title Case
            .apply(lambda x: re.sub(r"\s+", " ", x)  # Collapse multiple spaces
                   if isinstance(x, str) else x)
        )

    return standardized_df


# ---------------------------------------------------------------------------
# 6. Orchestrator – clean the full dataset
# ---------------------------------------------------------------------------

def clean_dataset(
    df: pd.DataFrame,
    col_mapping: Dict[str, str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run all cleaning steps on *df* and return the cleaned DataFrame
    together with a comprehensive cleaning report.

    The pipeline executes the following steps in order:
        1. Compute a missing-value summary.
        2. Handle missing values (auto strategy).
        3. Remove duplicate rows.
        4. Correct data types according to *col_mapping*.
        5. Standardize name columns (crop, state, district).

    Parameters
    ----------
    df : pd.DataFrame
        The raw input DataFrame.
    col_mapping : dict[str, str]
        Column-to-role mapping passed to :func:`correct_data_types`.  It is
        also used to identify the ``'crop'``, ``'state'``, and
        ``'district'`` columns for name standardization.

    Returns
    -------
    cleaned_df : pd.DataFrame
        The fully cleaned DataFrame.
    cleaning_report : dict
        A dictionary with the following keys:

        * ``rows_before`` – number of rows in the original DataFrame.
        * ``rows_after`` – number of rows after cleaning.
        * ``missing_summary`` – DataFrame from :func:`get_missing_summary`.
        * ``missing_actions`` – dict from :func:`handle_missing_values`.
        * ``duplicates_removed`` – int from :func:`remove_duplicates`.
        * ``type_corrections`` – list of columns whose types were corrected.
        * ``standardizations`` – list of columns that were standardized.

    Raises
    ------
    TypeError
        If *df* is not a pandas DataFrame or *col_mapping* is not a dict.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if not isinstance(col_mapping, dict):
        raise TypeError(f"Expected a dict for col_mapping, got {type(col_mapping).__name__}.")

    rows_before = len(df)
    working_df = df.copy()

    # Step 1 – Missing-value summary (computed on the raw data)
    missing_summary = get_missing_summary(working_df)

    # Step 2 – Handle missing values
    working_df, missing_actions = handle_missing_values(working_df, strategy="auto")

    # Step 3 – Remove duplicates
    working_df, duplicates_removed = remove_duplicates(working_df)

    # Step 4 – Correct data types
    type_corrected_cols: List[str] = []
    float_roles = {"production", "area", "yield", "rainfall", "temperature"}
    for col, role in col_mapping.items():
        if col in working_df.columns and role.strip().lower() in (float_roles | {"year"}):
            type_corrected_cols.append(col)

    working_df = correct_data_types(working_df, col_mapping)

    # Step 5 – Standardize name columns (crop, state, district)
    name_roles = {"crop", "state", "district"}
    name_columns = [
        col for col, role in col_mapping.items()
        if role.strip().lower() in name_roles and col in working_df.columns
    ]
    working_df = standardize_names(working_df, name_columns)

    rows_after = len(working_df)

    cleaning_report: Dict[str, Any] = {
        "missing_summary": missing_summary,
        "missing_actions": missing_actions,
        "duplicates_removed": duplicates_removed,
        "type_corrections": type_corrected_cols,
        "standardizations": name_columns,
        "rows_before": rows_before,
        "rows_after": rows_after,
    }

    return working_df, cleaning_report
