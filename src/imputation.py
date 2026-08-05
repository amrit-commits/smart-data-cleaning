"""Missing value imputation.

Numeric columns are filled with `sklearn.impute.KNNImputer`: for every row containing a
NaN, the k most similar complete rows are found using nan-aware euclidean distance and
the missing cell is filled with the (distance weighted) mean of those neighbours. This
preserves relationships between columns, unlike a global mean/median fill.

Because KNN is distance based, features are standard-scaled before imputation and the
scaling is inverted afterwards so the output stays in original units.

Categorical columns get a mode / constant fill, and an honest self-evaluation is run:
a fraction of *observed* values is masked, imputed, and scored with MAE / RMSE / R2 so
the quality of the imputation can actually be reported instead of assumed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import ImputationConfig
from .data_loader import is_text_dtype

logger = logging.getLogger(__name__)


@dataclass
class ImputationResult:
    data: pd.DataFrame
    missing_before: Dict[str, int]
    missing_after: Dict[str, int]
    dropped_columns: List[str] = field(default_factory=list)
    imputed_mask: Optional[pd.DataFrame] = None      # True where a value was filled in
    evaluation: Dict = field(default_factory=dict)

    @property
    def total_imputed(self) -> int:
        return int(sum(self.missing_before.values()) - sum(self.missing_after.values()))

    def summary(self) -> Dict:
        return {
            "cells_missing_before": int(sum(self.missing_before.values())),
            "cells_missing_after": int(sum(self.missing_after.values())),
            "cells_imputed": self.total_imputed,
            "dropped_columns": self.dropped_columns,
            "evaluation": self.evaluation,
        }


def _evaluate_knn(numeric_df: pd.DataFrame, cfg: ImputationConfig) -> Dict:
    """Mask a fraction of known values, impute them back, and score the reconstruction."""
    complete = numeric_df.dropna()

    # Corrupted sentinel values (age = 999, satisfaction = -5) are exactly what the
    # anomaly stage exists to catch. Scoring the imputer on its ability to reconstruct
    # them would be measuring the wrong thing, so the evaluation sample is restricted to
    # rows within 6 robust standard deviations on every feature. The count of rows
    # actually used is reported alongside the metrics so this is visible, not hidden.
    if not complete.empty:
        median = complete.median()
        mad = (complete - median).abs().median()
        scale = (mad * 1.4826).replace(0, np.nan).fillna(complete.std()).replace(0, 1.0)
        inlier_mask = (((complete - median) / scale).abs() < 6).all(axis=1)
        complete = complete[inlier_mask]

    if len(complete) < max(20, cfg.n_neighbors + 1) or complete.shape[1] == 0:
        return {}

    rng = np.random.default_rng(cfg.random_state)
    truth = complete.to_numpy(dtype=float)
    mask = rng.random(truth.shape) < cfg.eval_mask_fraction
    if not mask.any():
        return {}

    corrupted = truth.copy()
    corrupted[mask] = np.nan

    scaler = StandardScaler()
    scaled = scaler.fit_transform(corrupted)
    imputer = KNNImputer(n_neighbors=cfg.n_neighbors, weights=cfg.weights)
    filled = scaler.inverse_transform(imputer.fit_transform(scaled))

    # Per-column metrics. Columns live on wildly different scales (rupees vs a 1-10
    # score), so a single pooled RMSE is dominated by whichever column is biggest.
    # Scoring per column and macro-averaging keeps the number honest and comparable.
    per_column: Dict[str, Dict[str, float]] = {}
    scaled_errors: List[np.ndarray] = []
    r2_values: List[float] = []

    for j, col in enumerate(complete.columns):
        col_mask = mask[:, j]
        if col_mask.sum() < 5:
            continue
        y_true, y_pred = truth[col_mask, j], filled[col_mask, j]
        std = float(np.std(truth[:, j])) or 1.0

        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) or 1.0
        r2 = 1.0 - ss_res / ss_tot

        per_column[col] = {
            "masked": int(col_mask.sum()),
            "mae": round(float(np.mean(np.abs(y_true - y_pred))), 4),
            "rmse": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 4),
            "nrmse": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2)) / std), 4),
            "r2": round(r2, 4),
        }
        scaled_errors.append((y_true - y_pred) / std)
        r2_values.append(r2)

    if not per_column:
        return {}

    all_scaled = np.concatenate(scaled_errors)
    return {
        "eval_rows": int(len(complete)),
        "masked_cells": int(mask.sum()),
        "scaled_mae": round(float(np.mean(np.abs(all_scaled))), 4),
        "scaled_rmse": round(float(np.sqrt(np.mean(all_scaled ** 2))), 4),
        "macro_r2": round(float(np.mean(r2_values)), 4),
        "per_column": per_column,
    }


def impute_missing(
    df: pd.DataFrame,
    numeric_columns: List[str],
    categorical_columns: List[str],
    cfg: ImputationConfig | None = None,
) -> ImputationResult:
    """Fill missing values: KNN for numeric columns, mode/constant for categorical."""
    cfg = cfg or ImputationConfig()
    out = df.copy()
    missing_before = out.isna().sum().to_dict()

    # 1. drop columns that are too sparse to be salvageable
    dropped = [
        c for c in out.columns
        if len(out) and out[c].isna().mean() > cfg.missing_col_drop_threshold
    ]
    if dropped:
        logger.warning("Dropping %d column(s) above %.0f%% missing: %s",
                       len(dropped), cfg.missing_col_drop_threshold * 100, dropped)
        out = out.drop(columns=dropped)

    numeric_columns = [c for c in numeric_columns if c in out.columns]
    categorical_columns = [c for c in categorical_columns if c in out.columns]

    imputed_mask = out.isna()
    evaluation: Dict = {}

    # 2. numeric -> KNNImputer
    usable_numeric = [c for c in numeric_columns if out[c].notna().any()]
    if usable_numeric:
        numeric_df = out[usable_numeric].astype(float)

        if cfg.evaluate:
            evaluation = _evaluate_knn(numeric_df, cfg)

        n_neighbors = min(cfg.n_neighbors, max(1, len(numeric_df) - 1))
        if cfg.scale_before_impute:
            scaler = StandardScaler()
            scaled = scaler.fit_transform(numeric_df)
            filled = KNNImputer(n_neighbors=n_neighbors, weights=cfg.weights).fit_transform(scaled)
            filled = scaler.inverse_transform(filled)
        else:
            filled = KNNImputer(n_neighbors=n_neighbors, weights=cfg.weights).fit_transform(numeric_df)

        out[usable_numeric] = pd.DataFrame(filled, columns=usable_numeric, index=out.index)

        # integer columns should stay integers after imputation
        for col in usable_numeric:
            if pd.api.types.is_integer_dtype(df[col].dropna()):
                out[col] = out[col].round()

    # 3. categorical -> most frequent / constant
    usable_cat = [c for c in categorical_columns if out[c].notna().any()]
    if usable_cat:
        strategy = cfg.categorical_strategy
        simple = SimpleImputer(
            strategy=strategy,
            fill_value=cfg.categorical_fill_value if strategy == "constant" else None,
        )
        out[usable_cat] = simple.fit_transform(out[usable_cat].astype(object))

    # anything still empty (all-NaN columns) gets a constant
    still_missing = [c for c in out.columns if out[c].isna().any()]
    for col in still_missing:
        fill = cfg.categorical_fill_value if is_text_dtype(out[col]) else 0
        out[col] = out[col].fillna(fill)

    result = ImputationResult(
        data=out,
        missing_before=missing_before,
        missing_after=out.isna().sum().to_dict(),
        dropped_columns=dropped,
        imputed_mask=imputed_mask,
        evaluation=evaluation,
    )
    logger.info("Imputation -> %s", result.summary())
    return result
