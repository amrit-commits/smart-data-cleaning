"""Anomaly detection with Isolation Forest.

Isolation Forest builds an ensemble of random binary trees. At each node a random
feature and a random split value are chosen; points that get isolated in very few splits
are, by construction, the ones that sit far away from the bulk of the data. The average
path length across the forest becomes the anomaly score, so no labels and no distance
matrix are needed - it is O(n log n) and works well on the wide numeric tables you get
from raw operational data.

On top of the raw sklearn output this module adds:
  * a 0-100 `anomaly_score` that is easier to read than the signed decision function,
  * a per-row explanation (which features deviate most from the column median, in
    robust z-score terms), so a flagged record can actually be investigated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .config import AnomalyConfig

logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    labels: pd.Series          # 1 = normal, -1 = anomaly (sklearn convention)
    is_anomaly: pd.Series      # boolean
    decision_score: pd.Series  # raw decision_function, higher = more normal
    anomaly_score: pd.Series   # rescaled 0-100, higher = more anomalous
    reasons: pd.Series         # human readable explanation per flagged row
    feature_columns: List[str] = field(default_factory=list)
    n_anomalies: int = 0
    contamination: float = 0.0

    def summary(self) -> Dict:
        return {
            "n_anomalies": int(self.n_anomalies),
            "anomaly_rate_pct": round(100 * self.n_anomalies / max(len(self.labels), 1), 3),
            "contamination_setting": self.contamination,
            "features_used": self.feature_columns,
        }


def _robust_z(frame: pd.DataFrame) -> pd.DataFrame:
    """Median/MAD based z-score - resistant to the very outliers we are hunting."""
    median = frame.median()
    mad = (frame - median).abs().median()
    scale = (mad * 1.4826).replace(0, np.nan)
    scale = scale.fillna(frame.std().replace(0, np.nan)).fillna(1.0)
    return (frame - median) / scale


def _explain(frame: pd.DataFrame, flagged: pd.Index, top_k: int) -> pd.Series:
    """For each flagged row, name the features that deviate most from the column median."""
    reasons = pd.Series("", index=frame.index, dtype=object)
    if len(flagged) == 0 or frame.empty:
        return reasons

    z = _robust_z(frame)
    for idx in flagged:
        row = z.loc[idx].abs().sort_values(ascending=False).head(top_k)
        parts = [
            f"{col} ({frame.loc[idx, col]:.2f}, z={z.loc[idx, col]:+.1f})"
            for col in row.index
            if np.isfinite(z.loc[idx, col])
        ]
        reasons.loc[idx] = "; ".join(parts)
    return reasons


def detect_anomalies(
    df: pd.DataFrame,
    numeric_columns: List[str],
    cfg: AnomalyConfig | None = None,
) -> AnomalyResult:
    """Fit an Isolation Forest on the numeric columns and flag outlier rows."""
    cfg = cfg or AnomalyConfig()
    features = [c for c in numeric_columns if c in df.columns]

    if not features or len(df) < 10:
        zeros = pd.Series(0.0, index=df.index)
        return AnomalyResult(
            labels=pd.Series(1, index=df.index),
            is_anomaly=pd.Series(False, index=df.index),
            decision_score=zeros,
            anomaly_score=zeros,
            reasons=pd.Series("", index=df.index, dtype=object),
            feature_columns=features,
            n_anomalies=0,
            contamination=cfg.contamination,
        )

    X = df[features].astype(float)
    X = X.fillna(X.median())

    if cfg.scale_features:
        X_model = StandardScaler().fit_transform(X)
    else:
        X_model = X.to_numpy()

    model = IsolationForest(
        n_estimators=cfg.n_estimators,
        contamination=cfg.contamination,
        max_samples=cfg.max_samples,
        bootstrap=cfg.bootstrap,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )
    labels = model.fit_predict(X_model)
    decision = model.decision_function(X_model)

    # map decision function to an intuitive 0-100 "how weird is this row" score
    lo, hi = decision.min(), decision.max()
    span = (hi - lo) or 1.0
    anomaly_score = (hi - decision) / span * 100

    labels_s = pd.Series(labels, index=df.index, name="anomaly_label")
    is_anomaly = labels_s.eq(-1).rename("is_anomaly")
    reasons = _explain(X, df.index[is_anomaly], cfg.top_reasons)

    result = AnomalyResult(
        labels=labels_s,
        is_anomaly=is_anomaly,
        decision_score=pd.Series(decision, index=df.index, name="decision_score"),
        anomaly_score=pd.Series(anomaly_score, index=df.index, name="anomaly_score").round(2),
        reasons=reasons.rename("anomaly_reason"),
        feature_columns=features,
        n_anomalies=int(is_anomaly.sum()),
        contamination=cfg.contamination,
    )
    logger.info("Anomalies -> %s", result.summary())
    return result


def evaluate_against_truth(is_anomaly: pd.Series, truth: pd.Series) -> Dict[str, float]:
    """Precision / recall / F1 when ground-truth anomaly labels happen to be available."""
    pred = is_anomaly.astype(bool).to_numpy()
    true = truth.astype(bool).to_numpy()

    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
