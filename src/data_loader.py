"""Loading and light-weight schema profiling of raw tabular data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"}


def load_data(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read a tabular file into a DataFrame based on its extension."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}")

    if suffix == ".csv":
        df = pd.read_csv(path, **kwargs)
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t", **kwargs)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, **kwargs)
    elif suffix == ".json":
        df = pd.read_json(path, **kwargs)
    else:
        df = pd.read_parquet(path, **kwargs)

    logger.info("Loaded %s -> shape=%s", path.name, df.shape)
    return df


def is_text_dtype(series: pd.Series) -> bool:
    """True for text-like columns.

    pandas 2.x stores strings as `object`, pandas 3.x introduces a dedicated `str`
    dtype - this checks both so the pipeline behaves identically on either version.
    """
    return bool(
        pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    ) and not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_datetime64_any_dtype(series)


def text_columns(df: pd.DataFrame) -> List[str]:
    """All text-like column names in the frame."""
    return [c for c in df.columns if is_text_dtype(df[c])]


def split_column_types(
    df: pd.DataFrame, id_columns: List[str] | None = None
) -> Tuple[List[str], List[str], List[str]]:
    """Split columns into (numeric, categorical/text, datetime), excluding id columns."""
    id_columns = id_columns or []
    usable = [c for c in df.columns if c not in id_columns]

    numeric, categorical, datetime_cols = [], [], []
    for col in usable:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric.append(col)
        elif pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
        else:
            categorical.append(col)
    return numeric, categorical, datetime_cols


def coerce_obvious_types(df: pd.DataFrame) -> pd.DataFrame:
    """Best-effort conversion of object columns that are really numbers or dates.

    Only converts when >=90% of the non-null values parse successfully, so genuine
    text columns are left untouched.
    """
    out = df.copy()
    for col in out.columns:
        if not is_text_dtype(out[col]):
            continue

        non_null = out[col].dropna()
        if non_null.empty:
            continue

        as_num = pd.to_numeric(non_null, errors="coerce")
        if as_num.notna().mean() >= 0.9:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            continue

        if non_null.astype(str).str.contains(r"\d{4}-\d{2}-\d{2}|/", regex=True).mean() >= 0.9:
            as_dt = pd.to_datetime(non_null, errors="coerce", format="mixed")
            if as_dt.notna().mean() >= 0.9:
                out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed")
    return out


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column profile: dtype, missing %, unique count, sample values."""
    rows: List[Dict] = []
    n = len(df)
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "missing": missing,
                "missing_pct": round(100 * missing / n, 2) if n else 0.0,
                "unique": int(series.nunique(dropna=True)),
                "unique_pct": round(100 * series.nunique(dropna=True) / n, 2) if n else 0.0,
                "sample": ", ".join(map(str, series.dropna().unique()[:3])),
            }
        )
    return pd.DataFrame(rows)
