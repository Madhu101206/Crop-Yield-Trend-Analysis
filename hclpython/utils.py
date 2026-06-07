"""
utils.py — Utilities module for Crop Yield Trend Analysis (Streamlit project).

Provides helper functions for:
  • Loading CSV / Excel data
  • Intelligent column detection via keyword matching
  • Yield computation when a yield column is absent
  • Summary statistics generation
  • Data filtering by crop, region, season, and year range
  • Automatic textual-insight generation
  • Region productivity classification (High / Medium / Low)
"""

from __future__ import annotations

import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------

def load_data(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read a CSV or Excel file into a pandas DataFrame.

    Parameters
    ----------
    uploaded_file : streamlit.UploadedFile or file-like
        The file object provided by ``st.file_uploader`` (or any file-like
        object whose ``.name`` attribute indicates the extension).

    Returns
    -------
    tuple[pd.DataFrame | None, str | None]
        ``(df, None)`` on success, or ``(None, error_message)`` on failure.
    """
    try:
        filename: str = getattr(uploaded_file, "name", "")
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        if ext == "csv":
            df = pd.read_csv(uploaded_file)
        elif ext in {"xls", "xlsx", "xlsm", "xlsb"}:
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        else:
            return None, (
                f"Unsupported file format '.{ext}'. "
                "Please upload a CSV or Excel file."
            )

        if df.empty:
            return None, "The uploaded file is empty — no data rows found."

        return df, None

    except pd.errors.EmptyDataError:
        return None, "The file appears to be empty or contains no parseable data."
    except pd.errors.ParserError as exc:
        return None, f"Failed to parse the file: {exc}"
    except Exception as exc:  # noqa: BLE001
        return None, f"An unexpected error occurred while reading the file: {exc}"


# ---------------------------------------------------------------------------
# 2. Intelligent Column Detection
# ---------------------------------------------------------------------------

# Mapping of logical names → keyword patterns (matched case-insensitively).
_COLUMN_KEYWORDS: Dict[str, List[str]] = {
    "crop":        ["crop", "product", "commodity"],
    "state":       ["state", "region", "province"],
    "district":    ["district", "county", "taluk"],
    "season":      ["season", "kharif", "rabi"],
    "year":        ["year", "annual", "crop_year"],
    "production":  ["production", "output", "produce"],
    "area":        ["area", "hectare", "cultivated", "acreage"],
    "yield":       ["yield"],
    "rainfall":    ["rain", "rainfall", "precipitation"],
    "temperature": ["temp", "temperature"],
}


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Detect logical column roles via keyword matching on column names.

    Each column name is checked (case-insensitively) against a curated set
    of keywords for each logical role.  The *first* matching column wins.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame whose columns will be inspected.

    Returns
    -------
    dict[str, str | None]
        Keys are logical names (``'crop'``, ``'state'``, ``'district'``,
        ``'season'``, ``'year'``, ``'production'``, ``'area'``, ``'yield'``,
        ``'rainfall'``, ``'temperature'``).  Values are the actual column
        names or ``None`` if no match was found.
    """
    col_mapping: Dict[str, Optional[str]] = {key: None for key in _COLUMN_KEYWORDS}
    columns_lower = {col: col.strip().lower() for col in df.columns}

    for logical_name, keywords in _COLUMN_KEYWORDS.items():
        for col, col_low in columns_lower.items():
            if any(kw in col_low for kw in keywords):
                col_mapping[logical_name] = col
                break  # first match wins for this logical name

    return col_mapping


# ---------------------------------------------------------------------------
# 3. Yield Computation
# ---------------------------------------------------------------------------

def compute_yield(
    df: pd.DataFrame,
    production_col: str,
    area_col: str,
) -> pd.DataFrame:
    """Compute yield as *production / area* and add a ``Computed_Yield`` column.

    Division-by-zero and missing values are handled gracefully — they result
    in ``NaN`` entries rather than exceptions.

    Parameters
    ----------
    df : pd.DataFrame
        The source DataFrame (will **not** be modified in place).
    production_col : str
        Name of the column holding production values.
    area_col : str
        Name of the column holding area values.

    Returns
    -------
    pd.DataFrame
        A copy of *df* with a new ``Computed_Yield`` column appended.
    """
    df = df.copy()
    try:
        production = pd.to_numeric(df[production_col], errors="coerce")
        area = pd.to_numeric(df[area_col], errors="coerce")
        df["Computed_Yield"] = production.div(area.replace(0, np.nan))
    except KeyError as exc:
        raise KeyError(
            f"Column not found in DataFrame: {exc}. "
            f"Available columns: {list(df.columns)}"
        ) from exc
    return df


# ---------------------------------------------------------------------------
# 4. Summary Statistics
# ---------------------------------------------------------------------------

def get_summary_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a dictionary of high-level summary statistics for *df*.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict
        Keys: ``num_rows``, ``num_cols``, ``column_names``, ``dtypes``,
        ``memory_usage``, ``missing_values``, ``duplicate_count``.
    """
    return {
        "num_rows": len(df),
        "num_cols": len(df.columns),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage": f"{df.memory_usage(deep=True).sum() / 1024:.2f} KB",
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_count": int(df.duplicated().sum()),
    }


# ---------------------------------------------------------------------------
# 5. Data Filtering
# ---------------------------------------------------------------------------

def filter_data(
    df: pd.DataFrame,
    col_mapping: Dict[str, Optional[str]],
    crop_filter: Optional[Union[str, Sequence[str]]] = None,
    region_filter: Optional[Union[str, Sequence[str]]] = None,
    season_filter: Optional[Union[str, Sequence[str]]] = None,
    year_range: Optional[Tuple[int, int]] = None,
) -> pd.DataFrame:
    """Apply filters to *df* based on the logical *col_mapping*.

    Any filter parameter that is ``None`` is silently skipped.  String
    filters may be a single value or a list/tuple of values.

    Parameters
    ----------
    df : pd.DataFrame
    col_mapping : dict
        Output of :func:`detect_columns`.
    crop_filter : str | list[str] | None
        Crop name(s) to keep.
    region_filter : str | list[str] | None
        State / region name(s) to keep.
    season_filter : str | list[str] | None
        Season name(s) to keep.
    year_range : tuple[int, int] | None
        ``(start_year, end_year)`` inclusive range.

    Returns
    -------
    pd.DataFrame
        Filtered copy of *df*.
    """
    filtered = df.copy()

    def _apply_isin_filter(
        frame: pd.DataFrame,
        logical_key: str,
        values: Optional[Union[str, Sequence[str]]],
    ) -> pd.DataFrame:
        col = col_mapping.get(logical_key)
        if col is None or values is None or col not in frame.columns:
            return frame
        if isinstance(values, str):
            values = [values]
        return frame[frame[col].isin(values)]

    filtered = _apply_isin_filter(filtered, "crop", crop_filter)
    filtered = _apply_isin_filter(filtered, "state", region_filter)
    filtered = _apply_isin_filter(filtered, "season", season_filter)

    # Year range filter
    year_col = col_mapping.get("year")
    if year_range is not None and year_col and year_col in filtered.columns:
        start_yr, end_yr = year_range
        year_numeric = pd.to_numeric(filtered[year_col], errors="coerce")
        filtered = filtered[(year_numeric >= start_yr) & (year_numeric <= end_yr)]

    return filtered.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Unique Values Helper
# ---------------------------------------------------------------------------

def get_unique_values(df: pd.DataFrame, column: str) -> List[Any]:
    """Return sorted unique values of *column*, excluding NaN.

    Parameters
    ----------
    df : pd.DataFrame
    column : str
        Column name.

    Returns
    -------
    list
        Sorted list of unique non-null values.
    """
    if column not in df.columns:
        return []
    unique_vals = df[column].dropna().unique()
    try:
        return sorted(unique_vals)
    except TypeError:
        # Fallback when mixed types prevent sorting
        return list(unique_vals)


# ---------------------------------------------------------------------------
# 7. Automatic Insight Generation
# ---------------------------------------------------------------------------

def generate_insights(
    df: pd.DataFrame,
    col_mapping: Dict[str, Optional[str]],
) -> List[str]:
    """Produce a list of human-readable textual insights about the data.

    Analyses performed (when the required columns are present):
      • Top-producing crops
      • Best-performing regions by average yield
      • Seasonal production patterns
      • Year-over-year yield trends

    Parameters
    ----------
    df : pd.DataFrame
    col_mapping : dict
        Output of :func:`detect_columns`.

    Returns
    -------
    list[str]
        Each element is a standalone insight sentence/paragraph.
    """
    insights: List[str] = []

    # Resolve the effective yield column
    yield_col = col_mapping.get("yield")
    if yield_col is None or yield_col not in df.columns:
        yield_col = "Computed_Yield" if "Computed_Yield" in df.columns else None

    prod_col = col_mapping.get("production")
    crop_col = col_mapping.get("crop")
    state_col = col_mapping.get("state")
    season_col = col_mapping.get("season")
    year_col = col_mapping.get("year")

    # --- Top crops by total production ---
    if crop_col and prod_col and crop_col in df.columns and prod_col in df.columns:
        try:
            prod_numeric = pd.to_numeric(df[prod_col], errors="coerce")
            top_crops = (
                prod_numeric.groupby(df[crop_col])
                .sum()
                .nlargest(5)
            )
            if not top_crops.empty:
                names = ", ".join(str(c) for c in top_crops.index)
                insights.append(
                    f"🌾 **Top 5 crops by total production**: {names}."
                )
        except Exception:
            pass

    # --- Best regions by average yield ---
    if state_col and yield_col and state_col in df.columns and yield_col in df.columns:
        try:
            yield_numeric = pd.to_numeric(df[yield_col], errors="coerce")
            best_regions = (
                yield_numeric.groupby(df[state_col])
                .mean()
                .nlargest(5)
            )
            if not best_regions.empty:
                lines = [
                    f"  • {region}: {avg_yield:,.2f}"
                    for region, avg_yield in best_regions.items()
                ]
                insights.append(
                    "📍 **Top 5 regions by average yield**:\n" + "\n".join(lines)
                )
        except Exception:
            pass

    # --- Seasonal patterns ---
    if season_col and prod_col and season_col in df.columns and prod_col in df.columns:
        try:
            prod_numeric = pd.to_numeric(df[prod_col], errors="coerce")
            season_prod = prod_numeric.groupby(df[season_col]).sum()
            if not season_prod.empty:
                best_season = season_prod.idxmax()
                insights.append(
                    f"🗓️ **Best season by total production**: {best_season} "
                    f"(total: {season_prod[best_season]:,.0f})."
                )
        except Exception:
            pass

    # --- Yield trend over years ---
    if year_col and yield_col and year_col in df.columns and yield_col in df.columns:
        try:
            temp = df[[year_col, yield_col]].copy()
            temp[year_col] = pd.to_numeric(temp[year_col], errors="coerce")
            temp[yield_col] = pd.to_numeric(temp[yield_col], errors="coerce")
            temp = temp.dropna()
            yearly_avg = temp.groupby(year_col)[yield_col].mean().sort_index()

            if len(yearly_avg) >= 2:
                first_year, last_year = yearly_avg.index[0], yearly_avg.index[-1]
                change = yearly_avg.iloc[-1] - yearly_avg.iloc[0]
                direction = "increased" if change > 0 else "decreased"
                insights.append(
                    f"📈 **Yield trend ({int(first_year)}–{int(last_year)})**: "
                    f"Average yield {direction} by {abs(change):,.2f} over the period."
                )
        except Exception:
            pass

    # --- Fallback ---
    if not insights:
        insights.append(
            "ℹ️ Not enough recognised columns to generate automatic insights. "
            "Please ensure the dataset contains crop, production, area/yield, "
            "region, season, and year columns."
        )

    return insights


# ---------------------------------------------------------------------------
# 8. Region Productivity Classification
# ---------------------------------------------------------------------------

def classify_regions(
    df: pd.DataFrame,
    col_mapping: Dict[str, Optional[str]],
) -> pd.DataFrame:
    """Classify regions into **High / Medium / Low** productivity tiers.

    Classification is based on average yield per region:
      • Top 33 % → *High*
      • Middle 33 % → *Medium*
      • Bottom 33 % → *Low*

    Parameters
    ----------
    df : pd.DataFrame
    col_mapping : dict
        Output of :func:`detect_columns`.

    Returns
    -------
    pd.DataFrame
        Columns: ``region``, ``avg_yield``, ``category``.
        Returns an empty DataFrame (with those columns) when the required
        columns are not present.
    """
    empty_result = pd.DataFrame(columns=["region", "avg_yield", "category"])

    # Determine region column (prefer state, fallback to district)
    region_col = col_mapping.get("state") or col_mapping.get("district")
    if region_col is None or region_col not in df.columns:
        return empty_result

    # Determine yield column
    yield_col = col_mapping.get("yield")
    if yield_col is None or yield_col not in df.columns:
        yield_col = "Computed_Yield" if "Computed_Yield" in df.columns else None
    if yield_col is None or yield_col not in df.columns:
        return empty_result

    try:
        yield_numeric = pd.to_numeric(df[yield_col], errors="coerce")
        region_yield = (
            yield_numeric.groupby(df[region_col])
            .mean()
            .dropna()
            .reset_index()
        )
        region_yield.columns = ["region", "avg_yield"]

        if region_yield.empty:
            return empty_result

        # Percentile-based classification
        q_low = region_yield["avg_yield"].quantile(1 / 3)
        q_high = region_yield["avg_yield"].quantile(2 / 3)

        region_yield["category"] = pd.cut(
            region_yield["avg_yield"],
            bins=[-np.inf, q_low, q_high, np.inf],
            labels=["Low", "Medium", "High"],
        )

        return region_yield.sort_values("avg_yield", ascending=False).reset_index(drop=True)

    except Exception:
        return empty_result
