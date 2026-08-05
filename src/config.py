"""Central configuration for the Smart Data Cleaning & Anomaly Detection System."""

from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class DuplicateConfig:
    """Settings for exact (hash) + fuzzy (TF-IDF cosine) duplicate detection."""

    hash_algorithm: str = "md5"          # md5 | sha1 | sha256
    normalize_text: bool = True          # lowercase, strip, collapse whitespace before hashing
    fuzzy_enabled: bool = True
    similarity_threshold: float = 0.85   # cosine similarity above which two rows are "near duplicates"
    ngram_range: tuple = (2, 4)          # character n-grams -> robust to typos
    analyzer: str = "char_wb"
    max_features: int = 50_000
    top_k_neighbours: int = 5            # candidates compared per row (blocking for scalability)
    text_columns: Optional[List[str]] = None  # None -> auto-detect object/string columns


@dataclass
class ImputationConfig:
    """Settings for KNN-based missing value imputation."""

    n_neighbors: int = 5
    weights: str = "distance"            # uniform | distance
    scale_before_impute: bool = True     # KNN is distance based -> scaling matters
    categorical_strategy: str = "most_frequent"   # most_frequent | constant
    categorical_fill_value: str = "Unknown"
    missing_col_drop_threshold: float = 0.6       # drop columns with >60% missing
    evaluate: bool = True                # mask-and-score self evaluation (MAE / RMSE)
    eval_mask_fraction: float = 0.10
    random_state: int = 42


@dataclass
class AnomalyConfig:
    """Settings for Isolation Forest anomaly detection."""

    contamination: float = 0.02          # expected proportion of outliers
    n_estimators: int = 300
    max_samples: str = "auto"
    bootstrap: bool = False
    random_state: int = 42
    n_jobs: int = -1
    scale_features: bool = True
    top_reasons: int = 3                 # how many "why is this a anomaly" features to report


@dataclass
class PipelineConfig:
    """Top level config object passed around the pipeline."""

    duplicates: DuplicateConfig = field(default_factory=DuplicateConfig)
    imputation: ImputationConfig = field(default_factory=ImputationConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)

    drop_exact_duplicates: bool = True
    drop_fuzzy_duplicates: bool = True   # keeps the first record of every fuzzy cluster
    remove_anomalies: bool = False       # flag by default, don't silently delete rows
    output_dir: str = "reports"
    id_columns: List[str] = field(default_factory=list)  # excluded from modelling, kept in output

    def to_dict(self) -> dict:
        return asdict(self)
