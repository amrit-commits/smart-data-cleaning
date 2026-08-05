"""Tests for the Smart Data Cleaning & Anomaly Detection System.

Run with:  pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anomaly_detection import detect_anomalies, evaluate_against_truth  # noqa: E402
from src.config import AnomalyConfig, DuplicateConfig, ImputationConfig, PipelineConfig  # noqa: E402
from src.data_loader import coerce_obvious_types, profile_columns, split_column_types  # noqa: E402
from src.duplicate_detection import (  # noqa: E402
    UnionFind,
    deduplicate,
    detect_duplicates,
    hash_rows,
    normalize_value,
)
from src.imputation import impute_missing  # noqa: E402
from src.pipeline import DataCleaningPipeline  # noqa: E402
from src.quality_report import compute_consistency, compute_quality_score, grade  # noqa: E402


# ---------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------
@pytest.fixture
def small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["Rahul Sharma", "rahul sharma", "Rahul  Sharmaa", "Priya Nair", "Karan Mehta"],
            "email": [
                "rahul@gmail.com",
                "rahul@gmail.com",
                "rahul@gmial.com",
                "priya@yahoo.com",
                "karan@outlook.com",
            ],
            "spend": [1000.0, 1000.0, 1002.0, 850.0, 910.0],
        }
    )


@pytest.fixture
def numeric_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(50, 10, 200)
    return pd.DataFrame({"a": x, "b": 2 * x + rng.normal(0, 2, 200), "c": rng.normal(5, 1, 200)})


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def test_normalize_value_collapses_case_and_whitespace():
    assert normalize_value("  Delhi  ") == "delhi"
    assert normalize_value("DELHI") == "delhi"
    assert normalize_value("New   Delhi") == "new delhi"
    assert normalize_value(np.nan) == ""


def test_union_find_merges_transitively():
    uf = UnionFind(5)
    uf.union(0, 1)
    uf.union(1, 2)
    assert uf.find(0) == uf.find(2)
    assert uf.find(3) != uf.find(0)


# ---------------------------------------------------------------------------------------
# duplicates
# ---------------------------------------------------------------------------------------
def test_hashing_is_stable_and_case_insensitive():
    df = pd.DataFrame({"x": ["Delhi", " delhi "], "y": [1, 1]})
    hashes = hash_rows(df, normalize=True)
    assert hashes.iloc[0] == hashes.iloc[1]


def test_hashing_without_normalisation_separates_case():
    df = pd.DataFrame({"x": ["Delhi", "delhi"]})
    hashes = hash_rows(df, normalize=False)
    assert hashes.iloc[0] != hashes.iloc[1]


def test_exact_duplicate_detected(small_df):
    result = detect_duplicates(small_df, DuplicateConfig(fuzzy_enabled=False))
    # rows 0 and 1 differ only in casing -> exact after normalisation
    assert result.n_exact_duplicates == 1
    assert result.exact_groups == 1


def test_fuzzy_duplicate_detected(small_df):
    cfg = DuplicateConfig(similarity_threshold=0.7)
    result = detect_duplicates(small_df, cfg)
    assert result.n_fuzzy_duplicates >= 1
    assert not result.fuzzy_pairs.empty
    assert result.fuzzy_pairs["similarity"].max() <= 1.0


def test_distinct_rows_are_not_flagged():
    df = pd.DataFrame(
        {"name": ["Alpha Corp", "Zeta Industries", "Mango Foods"],
         "email": ["a@a.com", "z@z.com", "m@m.com"]}
    )
    result = detect_duplicates(df, DuplicateConfig(similarity_threshold=0.85))
    assert result.n_exact_duplicates == 0
    assert result.n_fuzzy_duplicates == 0


def test_deduplicate_keeps_first_of_each_group(small_df):
    result = detect_duplicates(small_df, DuplicateConfig(similarity_threshold=0.7))
    cleaned = deduplicate(small_df, result)
    assert len(cleaned) < len(small_df)
    assert cleaned.index.is_unique


# ---------------------------------------------------------------------------------------
# imputation
# ---------------------------------------------------------------------------------------
def test_knn_imputation_fills_everything(numeric_df):
    df = numeric_df.copy()
    df.loc[df.sample(30, random_state=1).index, "a"] = np.nan
    result = impute_missing(df, ["a", "b", "c"], [], ImputationConfig())
    assert result.data.isna().sum().sum() == 0
    assert result.total_imputed == 30


def test_knn_beats_mean_fill_on_correlated_data(numeric_df):
    """With b ~ 2a, KNN should reconstruct masked values better than a mean fill."""
    df = numeric_df.copy()
    idx = df.sample(40, random_state=2).index
    truth = df.loc[idx, "a"].to_numpy()
    df.loc[idx, "a"] = np.nan

    knn = impute_missing(df, ["a", "b", "c"], [], ImputationConfig()).data.loc[idx, "a"].to_numpy()
    mean_fill = np.full_like(truth, df["a"].mean())

    assert np.mean(np.abs(knn - truth)) < np.mean(np.abs(mean_fill - truth))


def test_categorical_imputation_uses_mode():
    df = pd.DataFrame({"plan": ["Basic", "Basic", "Basic", None], "n": [1.0, 2.0, 3.0, 4.0]})
    result = impute_missing(df, ["n"], ["plan"], ImputationConfig())
    assert result.data["plan"].iloc[3] == "Basic"


def test_sparse_columns_are_dropped():
    df = pd.DataFrame({"good": range(10), "bad": [1] + [np.nan] * 9})
    result = impute_missing(df, ["good", "bad"], [], ImputationConfig(missing_col_drop_threshold=0.6))
    assert "bad" in result.dropped_columns
    assert "bad" not in result.data.columns


def test_imputation_evaluation_reports_metrics(numeric_df):
    df = numeric_df.copy()
    df.loc[df.sample(20, random_state=3).index, "b"] = np.nan
    result = impute_missing(df, ["a", "b", "c"], [], ImputationConfig(evaluate=True))
    assert "macro_r2" in result.evaluation
    assert result.evaluation["masked_cells"] > 0


# ---------------------------------------------------------------------------------------
# anomalies
# ---------------------------------------------------------------------------------------
def test_isolation_forest_flags_injected_outliers():
    rng = np.random.default_rng(7)
    normal = rng.normal(100, 5, 300)
    df = pd.DataFrame({"value": np.concatenate([normal, [5000, 6000, -4000]]),
                       "other": rng.normal(10, 1, 303)})
    truth = pd.Series([False] * 300 + [True] * 3)

    result = detect_anomalies(df, ["value", "other"], AnomalyConfig(contamination=0.02))
    scores = evaluate_against_truth(result.is_anomaly, truth)
    assert scores["recall"] == 1.0


def test_anomaly_score_is_bounded_and_ordered():
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"v": np.concatenate([rng.normal(0, 1, 200), [50.0]])})
    result = detect_anomalies(df, ["v"], AnomalyConfig(contamination=0.01))
    assert result.anomaly_score.between(0, 100).all()
    assert result.anomaly_score.idxmax() == 200  # the injected outlier is the weirdest row


def test_anomaly_reasons_are_populated_for_flagged_rows():
    rng = np.random.default_rng(13)
    df = pd.DataFrame({"v": np.concatenate([rng.normal(0, 1, 200), [80.0]]),
                       "w": rng.normal(0, 1, 201)})
    result = detect_anomalies(df, ["v", "w"], AnomalyConfig(contamination=0.01))
    flagged = result.reasons[result.is_anomaly]
    assert (flagged.str.len() > 0).all()


def test_tiny_dataset_is_handled_gracefully():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0]})
    result = detect_anomalies(df, ["v"], AnomalyConfig())
    assert result.n_anomalies == 0


# ---------------------------------------------------------------------------------------
# loader / report
# ---------------------------------------------------------------------------------------
def test_type_coercion_converts_numeric_strings():
    df = pd.DataFrame({"n": ["1", "2", "3", "4"], "t": ["a", "b", "c", "d"]})
    out = coerce_obvious_types(df)
    assert pd.api.types.is_numeric_dtype(out["n"])
    assert not pd.api.types.is_numeric_dtype(out["t"])


def test_split_column_types_respects_id_columns():
    df = pd.DataFrame({"id": [1, 2], "num": [1.0, 2.0], "txt": ["a", "b"]})
    numeric, categorical, _ = split_column_types(df, id_columns=["id"])
    assert numeric == ["num"] and categorical == ["txt"]


def test_profile_reports_missing_percentage():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0]})
    profile = profile_columns(df)
    assert profile.loc[0, "missing"] == 1
    assert profile.loc[0, "missing_pct"] == 25.0


def test_consistency_penalises_mixed_casing():
    clean = pd.DataFrame({"city": ["Delhi", "Delhi", "Delhi", "Delhi"]})
    dirty = pd.DataFrame({"city": ["Delhi", "DELHI", " delhi ", "Delhi"]})
    assert compute_consistency(clean, ["city"])["consistency_pct"] == 100.0
    assert compute_consistency(dirty, ["city"])["consistency_pct"] < 100.0


def test_quality_score_perfect_data():
    metrics = {"rows_in": 100, "cells_in": 1000, "missing_cells": 0,
               "exact_duplicate_rows": 0, "fuzzy_duplicate_rows": 0,
               "n_anomalies": 0, "consistency_pct": 100.0}
    scores = compute_quality_score(metrics)
    assert scores["overall"] == 100.0
    assert grade(scores["overall"]).startswith("A")


def test_quality_score_drops_with_issues():
    metrics = {"rows_in": 100, "cells_in": 1000, "missing_cells": 300,
               "exact_duplicate_rows": 20, "fuzzy_duplicate_rows": 10,
               "n_anomalies": 15, "consistency_pct": 70.0}
    scores = compute_quality_score(metrics)
    assert scores["overall"] < 80


# ---------------------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------------------
def test_full_pipeline_end_to_end(tmp_path):
    rng = np.random.default_rng(21)
    n = 300
    base = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(n)],
            "city": rng.choice(["Delhi", "Mumbai", "Pune"], n),
            "spend": rng.normal(1000, 150, n).round(2),
            "visits": rng.integers(1, 20, n),
        }
    )
    base = pd.concat([base, base.head(10)], ignore_index=True)          # exact duplicates
    base.loc[base.sample(20, random_state=5).index, "spend"] = np.nan   # missing values
    base.loc[0, "spend"] = 99_999.0                                     # anomaly

    pipeline = DataCleaningPipeline(PipelineConfig(id_columns=["customer_id"]))
    result = pipeline.run(base, source_name="test")

    assert result.clean.isna().sum().sum() == 0
    assert len(result.clean) < len(base)
    assert "anomaly_score" in result.clean.columns
    assert 0 <= result.report["quality_score"]["overall"] <= 100

    paths = pipeline.save_outputs(result, tmp_path)
    for path in paths.values():
        assert Path(path).exists() and Path(path).stat().st_size > 0


def test_pipeline_can_keep_duplicates_and_remove_anomalies():
    rng = np.random.default_rng(23)
    df = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200)})
    df.loc[0, "a"] = 100.0

    cfg = PipelineConfig(drop_exact_duplicates=False, drop_fuzzy_duplicates=False,
                         remove_anomalies=True)
    result = DataCleaningPipeline(cfg).run(df)
    assert not result.clean["is_anomaly"].any()
