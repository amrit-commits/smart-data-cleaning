"""End-to-end orchestration: profile -> deduplicate -> impute -> detect anomalies -> report."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .anomaly_detection import AnomalyResult, detect_anomalies
from .config import PipelineConfig
from .data_loader import (
    coerce_obvious_types,
    load_data,
    profile_columns,
    split_column_types,
    text_columns,
)
from .duplicate_detection import DuplicateResult, deduplicate, detect_duplicates
from .imputation import ImputationResult, impute_missing
from .quality_report import (
    compute_consistency,
    compute_quality_score,
    grade,
    save_html_report,
    save_json_report,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    raw: pd.DataFrame
    clean: pd.DataFrame
    profile: pd.DataFrame
    duplicates: DuplicateResult
    imputation: ImputationResult
    anomalies: AnomalyResult
    report: Dict = field(default_factory=dict)

    @property
    def anomaly_table(self) -> pd.DataFrame:
        """Flagged rows sorted by how anomalous they are."""
        mask = self.clean.get("is_anomaly")
        if mask is None:
            return pd.DataFrame()
        return (
            self.clean[mask.astype(bool)]
            .sort_values("anomaly_score", ascending=False)
            .reset_index(drop=True)
        )


class DataCleaningPipeline:
    """Runs the full cleaning + anomaly detection workflow over a DataFrame."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()

    # ---------------------------------------------------------------------------------
    def run(self, data: pd.DataFrame | str | Path, source_name: Optional[str] = None) -> PipelineOutput:
        cfg = self.config

        if isinstance(data, (str, Path)):
            source_name = source_name or str(data)
            df = load_data(data)
        else:
            source_name = source_name or "in-memory dataframe"
            df = data.copy()

        raw = df.copy()
        rows_in, cols_in = raw.shape
        cells_in = rows_in * cols_in
        missing_cells = int(raw.isna().sum().sum())

        # ---- 1. profile & type coercion -----------------------------------------------
        profile = profile_columns(raw)
        df = coerce_obvious_types(df)
        numeric_cols, categorical_cols, _ = split_column_types(df, cfg.id_columns)
        consistency = compute_consistency(df, text_columns(df))
        consistency_pct = consistency["consistency_pct"]

        # ---- 2. duplicates -------------------------------------------------------------
        dup_result = detect_duplicates(df, cfg.duplicates)
        df = deduplicate(
            df, dup_result,
            drop_exact=cfg.drop_exact_duplicates,
            drop_fuzzy=cfg.drop_fuzzy_duplicates,
        )

        # ---- 3. missing values ----------------------------------------------------------
        imp_result = impute_missing(df, numeric_cols, categorical_cols, cfg.imputation)
        df = imp_result.data
        numeric_cols = [c for c in numeric_cols if c in df.columns]

        # ---- 4. anomalies ----------------------------------------------------------------
        model_numeric = [c for c in numeric_cols if c not in cfg.id_columns]
        anom_result = detect_anomalies(df, model_numeric, cfg.anomaly)

        df = df.assign(
            anomaly_label=anom_result.labels,
            is_anomaly=anom_result.is_anomaly,
            anomaly_score=anom_result.anomaly_score,
            anomaly_reason=anom_result.reasons,
        )
        if cfg.remove_anomalies:
            df = df[~df["is_anomaly"]].drop(columns=["anomaly_label"])

        # ---- 5. report -------------------------------------------------------------------
        metrics = {
            "rows_in": rows_in,
            "cols_in": cols_in,
            "cells_in": cells_in,
            "rows_out": int(len(df)),
            "cols_out": int(df.shape[1]),
            "missing_cells": missing_cells,
            "missing_pct": round(100 * missing_cells / max(cells_in, 1), 3),
            "consistency_pct": round(consistency_pct, 2),
            "consistency_by_column": consistency["per_column"],
            **dup_result.summary(),
            **imp_result.summary(),
            **anom_result.summary(),
        }
        scores = compute_quality_score(metrics)

        report = {
            "source": source_name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "config": cfg.to_dict(),
            "metrics": metrics,
            "quality_score": scores,
            "grade": grade(scores["overall"]),
        }

        logger.info("Pipeline complete | score=%.2f (%s)", scores["overall"], report["grade"])

        return PipelineOutput(
            raw=raw,
            clean=df,
            profile=profile,
            duplicates=dup_result,
            imputation=imp_result,
            anomalies=anom_result,
            report=report,
        )

    # ---------------------------------------------------------------------------------
    def save_outputs(self, output: PipelineOutput, output_dir: str | Path | None = None) -> Dict[str, str]:
        """Write the cleaned dataset plus JSON and HTML quality reports to disk."""
        output_dir = Path(output_dir or self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        clean_path = output_dir / "cleaned_data.csv"
        output.clean.to_csv(clean_path, index=False)

        json_path = save_json_report(output.report, output_dir)

        anomaly_preview = output.anomaly_table.head(15)
        if not anomaly_preview.empty:
            keep = [c for c in ["anomaly_score", "anomaly_reason"] if c in anomaly_preview.columns]
            others = [c for c in anomaly_preview.columns
                      if c not in keep + ["anomaly_label", "is_anomaly"]][:6]
            anomaly_preview = anomaly_preview[keep + others]

        html_path = save_html_report(
            output.report,
            output.profile,
            anomaly_preview,
            output.duplicates.fuzzy_pairs.head(15),
            output_dir,
        )

        paths = {
            "cleaned_data": str(clean_path),
            "json_report": str(json_path),
            "html_report": str(html_path),
        }
        logger.info("Saved outputs: %s", paths)
        return paths


def run_pipeline(
    data: pd.DataFrame | str | Path,
    config: PipelineConfig | None = None,
    save: bool = True,
    output_dir: str | Path | None = None,
) -> PipelineOutput:
    """Convenience wrapper used by the CLI, the tests and the Streamlit app."""
    pipeline = DataCleaningPipeline(config)
    result = pipeline.run(data)
    if save:
        pipeline.save_outputs(result, output_dir)
    return result
