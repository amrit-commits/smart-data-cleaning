"""Smart Data Cleaning & Anomaly Detection System."""

from .anomaly_detection import AnomalyResult, detect_anomalies, evaluate_against_truth
from .config import AnomalyConfig, DuplicateConfig, ImputationConfig, PipelineConfig
from .data_loader import load_data, profile_columns, split_column_types
from .duplicate_detection import DuplicateResult, deduplicate, detect_duplicates, hash_rows
from .imputation import ImputationResult, impute_missing
from .pipeline import DataCleaningPipeline, PipelineOutput, run_pipeline
from .quality_report import compute_quality_score, grade

__version__ = "1.0.0"

__all__ = [
    "AnomalyConfig",
    "AnomalyResult",
    "DataCleaningPipeline",
    "DuplicateConfig",
    "DuplicateResult",
    "ImputationConfig",
    "ImputationResult",
    "PipelineConfig",
    "PipelineOutput",
    "compute_quality_score",
    "deduplicate",
    "detect_anomalies",
    "detect_duplicates",
    "evaluate_against_truth",
    "grade",
    "hash_rows",
    "impute_missing",
    "load_data",
    "profile_columns",
    "run_pipeline",
    "split_column_types",
]
