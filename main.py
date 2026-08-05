"""Command line interface for the Smart Data Cleaning & Anomaly Detection System.

Examples
--------
    python main.py --input data/raw/messy_customers.csv
    python main.py --input data.csv --contamination 0.05 --similarity 0.90 --neighbors 7
    python main.py --input data.csv --id-columns customer_id --no-drop-fuzzy
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.anomaly_detection import evaluate_against_truth
from src.config import PipelineConfig
from src.pipeline import DataCleaningPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Clean a tabular dataset and flag anomalies.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", "-i", required=True, help="Path to csv/xlsx/json/parquet input")
    p.add_argument("--output-dir", "-o", default="reports", help="Where to write outputs")
    p.add_argument("--id-columns", nargs="*", default=[], help="Columns to exclude from modelling")

    p.add_argument("--similarity", type=float, default=0.85, help="Fuzzy duplicate cosine threshold")
    p.add_argument("--top-k", type=int, default=5, help="Neighbours compared per row in fuzzy search")
    p.add_argument("--no-fuzzy", action="store_true", help="Disable fuzzy duplicate detection")
    p.add_argument("--no-drop-exact", action="store_true", help="Flag exact duplicates but keep them")
    p.add_argument("--no-drop-fuzzy", action="store_true", help="Flag fuzzy duplicates but keep them")

    p.add_argument("--neighbors", type=int, default=5, help="k for the KNN imputer")
    p.add_argument("--no-impute-eval", action="store_true", help="Skip mask-and-score evaluation")

    p.add_argument("--contamination", type=float, default=0.02, help="Expected anomaly rate")
    p.add_argument("--n-estimators", type=int, default=300, help="Trees in the Isolation Forest")
    p.add_argument("--remove-anomalies", action="store_true", help="Drop flagged rows from output")

    p.add_argument("--truth-file", help="Optional CSV with an is_true_anomaly column for scoring")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = PipelineConfig()
    cfg.id_columns = list(args.id_columns)
    cfg.output_dir = args.output_dir
    cfg.duplicates.similarity_threshold = args.similarity
    cfg.duplicates.top_k_neighbours = args.top_k
    cfg.duplicates.fuzzy_enabled = not args.no_fuzzy
    cfg.drop_exact_duplicates = not args.no_drop_exact
    cfg.drop_fuzzy_duplicates = not args.no_drop_fuzzy
    cfg.imputation.n_neighbors = args.neighbors
    cfg.imputation.evaluate = not args.no_impute_eval
    cfg.anomaly.contamination = args.contamination
    cfg.anomaly.n_estimators = args.n_estimators
    cfg.remove_anomalies = args.remove_anomalies

    pipeline = DataCleaningPipeline(cfg)
    result = pipeline.run(args.input)
    paths = pipeline.save_outputs(result, args.output_dir)

    m, s = result.report["metrics"], result.report["quality_score"]

    print("\n" + "=" * 64)
    print(" SMART DATA CLEANING & ANOMALY DETECTION - SUMMARY")
    print("=" * 64)
    print(f" Source                : {result.report['source']}")
    print(f" Rows in / out         : {m['rows_in']} -> {m['rows_out']}")
    print(f" Exact duplicates      : {m['exact_duplicate_rows']} rows in {m['exact_duplicate_groups']} groups")
    print(f" Fuzzy duplicates      : {m['fuzzy_duplicate_rows']} rows in {m['fuzzy_clusters']} clusters")
    print(f" Missing cells         : {m['missing_cells']} ({m['missing_pct']}%)")
    print(f" Cells imputed         : {m['cells_imputed']}")
    if m.get("evaluation"):
        e = m["evaluation"]
        print(f" Imputation quality    : scaled MAE={e.get('scaled_mae')} sd  "
              f"scaled RMSE={e.get('scaled_rmse')} sd  macro R2={e.get('macro_r2')}")
    print(f" Anomalies flagged     : {m['n_anomalies']} ({m['anomaly_rate_pct']}%)")
    print("-" * 64)
    print(f" Completeness          : {s['completeness']}")
    print(f" Uniqueness            : {s['uniqueness']}")
    print(f" Validity              : {s['validity']}")
    print(f" Consistency           : {s['consistency']}")
    print(f" OVERALL QUALITY SCORE : {s['overall']} / 100  ({result.report['grade']})")
    print("=" * 64)

    if args.truth_file and Path(args.truth_file).exists():
        truth = pd.read_csv(args.truth_file)["is_true_anomaly"]
        truth = truth.reindex(result.clean.index).fillna(False)
        scores = evaluate_against_truth(result.clean["is_anomaly"], truth)
        print(" Validation vs injected ground truth")
        print(f"   precision={scores['precision']}  recall={scores['recall']}  f1={scores['f1']}")
        print("=" * 64)

    for label, path in paths.items():
        print(f" {label:<14}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
