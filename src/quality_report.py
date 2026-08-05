"""Data quality scoring and report generation (JSON + standalone HTML)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd

_WS_RE = re.compile(r"\s+")


def _casing(value: str) -> str:
    if value.isupper():
        return "upper"
    if value.islower():
        return "lower"
    if value.istitle():
        return "title"
    return "mixed"


def compute_consistency(df: pd.DataFrame, text_cols: list[str]) -> Dict:
    """Measure formatting consistency of text columns.

    A cell is "consistent" when it needs no whitespace clean-up (no leading/trailing or
    doubled spaces) and its casing matches the dominant casing style of its column.
    This catches the classic dirty-data pattern of ' delhi ', 'DELHI' and 'Delhi'
    living in the same column.
    """
    if not text_cols:
        return {"consistency_pct": 100.0, "per_column": {}}

    per_column: Dict[str, float] = {}
    good_cells = total_cells = 0

    for col in text_cols:
        values = df[col].dropna().astype(str)
        if values.empty:
            continue

        whitespace_ok = values.eq(values.map(lambda v: _WS_RE.sub(" ", v).strip()))
        styles = values.map(_casing)
        dominant = styles.mode()
        casing_ok = styles.eq(dominant.iloc[0]) if not dominant.empty else styles.eq(styles)

        ok = whitespace_ok & casing_ok
        per_column[col] = round(100 * float(ok.mean()), 2)
        good_cells += int(ok.sum())
        total_cells += int(len(values))

    pct = 100 * good_cells / total_cells if total_cells else 100.0
    return {"consistency_pct": round(pct, 2), "per_column": per_column}


# --------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------
def compute_quality_score(metrics: Dict) -> Dict[str, float]:
    """Blend four dimensions into a single 0-100 data quality score.

    completeness : share of non-missing cells in the raw data
    uniqueness   : share of rows that are not exact/near duplicates
    validity     : share of rows not flagged as anomalous
    consistency  : share of columns whose dtype could be inferred cleanly
    """
    rows = max(metrics.get("rows_in", 0), 1)
    cells = max(metrics.get("cells_in", 1), 1)

    completeness = 100 * (1 - metrics.get("missing_cells", 0) / cells)
    duplicates = metrics.get("exact_duplicate_rows", 0) + metrics.get("fuzzy_duplicate_rows", 0)
    uniqueness = 100 * (1 - duplicates / rows)
    validity = 100 * (1 - metrics.get("n_anomalies", 0) / rows)
    consistency = metrics.get("consistency_pct", 100.0)

    overall = 0.35 * completeness + 0.30 * uniqueness + 0.25 * validity + 0.10 * consistency

    return {
        "completeness": round(max(completeness, 0), 2),
        "uniqueness": round(max(uniqueness, 0), 2),
        "validity": round(max(validity, 0), 2),
        "consistency": round(max(consistency, 0), 2),
        "overall": round(max(overall, 0), 2),
    }


def grade(score: float) -> str:
    if score >= 90:
        return "A - Production ready"
    if score >= 80:
        return "B - Minor issues"
    if score >= 70:
        return "C - Needs attention"
    if score >= 60:
        return "D - Poor"
    return "F - Unusable as-is"


# --------------------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------------------
def save_json_report(report: Dict, output_dir: str | Path, filename: str = "quality_report.json") -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename

    def default(obj):
        if isinstance(obj, (pd.Timestamp, datetime)):
            return obj.isoformat()
        if hasattr(obj, "item"):
            return obj.item()
        return str(obj)

    path.write_text(json.dumps(report, indent=2, default=default))
    return path


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Data Quality Report</title>
<style>
  :root {{ --ink:#12181f; --muted:#6b7785; --line:#e4e8ee; --accent:#2f6fed; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:40px 24px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",
         Roboto,Helvetica,Arial,sans-serif; color:var(--ink); background:#f7f9fc; }}
  .wrap {{ max-width:960px; margin:0 auto; }}
  h1 {{ font-size:26px; margin:0 0 4px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:28px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:14px;
            margin-bottom:28px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
  .card .label {{ font-size:11px; letter-spacing:.06em; text-transform:uppercase;
                  color:var(--muted); margin-bottom:6px; }}
  .card .value {{ font-size:24px; font-weight:600; }}
  .score {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .score .label {{ color:#cfe0ff; }}
  h2 {{ font-size:16px; margin:30px 0 10px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid var(--line);
           border-radius:10px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:9px 12px; text-align:left; border-bottom:1px solid var(--line); }}
  th {{ background:#eef2f8; font-weight:600; font-size:12px; }}
  tr:last-child td {{ border-bottom:none; }}
  .bar {{ height:7px; background:#e8edf5; border-radius:4px; overflow:hidden; margin-top:8px; }}
  .bar > span {{ display:block; height:100%; background:var(--accent); }}
  footer {{ margin-top:34px; color:var(--muted); font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Data Quality Report</h1>
  <div class="sub">{source} &middot; generated {generated_at}</div>

  <div class="cards">
    <div class="card score">
      <div class="label">Overall score</div>
      <div class="value">{overall} / 100</div>
      <div class="bar"><span style="width:{overall}%"></span></div>
      <div style="font-size:12px;margin-top:8px;">{grade}</div>
    </div>
    <div class="card"><div class="label">Rows in / out</div><div class="value">{rows_in} &rarr; {rows_out}</div></div>
    <div class="card"><div class="label">Duplicates removed</div><div class="value">{duplicates}</div></div>
    <div class="card"><div class="label">Cells imputed</div><div class="value">{imputed}</div></div>
    <div class="card"><div class="label">Anomalies flagged</div><div class="value">{anomalies}</div></div>
  </div>

  <h2>Quality dimensions</h2>
  {dimension_table}

  <h2>Column profile (raw data)</h2>
  {profile_table}

  <h2>Top anomalies</h2>
  {anomaly_table}

  <h2>Top fuzzy duplicate pairs</h2>
  {fuzzy_table}

  <footer>Smart Data Cleaning &amp; Anomaly Detection System &middot; hashing + TF-IDF cosine
  similarity &middot; KNN Imputer &middot; Isolation Forest</footer>
</div>
</body>
</html>"""


def _table(df: pd.DataFrame, empty_msg: str = "Nothing to report.") -> str:
    if df is None or df.empty:
        return f'<p style="color:#6b7785;font-size:13px;">{empty_msg}</p>'
    return df.to_html(index=False, border=0, escape=True, na_rep="")


def save_html_report(
    report: Dict,
    profile: pd.DataFrame,
    anomalies: pd.DataFrame,
    fuzzy_pairs: pd.DataFrame,
    output_dir: str | Path,
    filename: str = "quality_report.html",
) -> Path:
    """Render a standalone HTML report - no external assets, safe to commit or email."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename

    scores = report.get("quality_score", {})
    metrics = report.get("metrics", {})

    dims = pd.DataFrame(
        [
            {"dimension": k.title(), "score": v, "weight": w}
            for (k, v), w in zip(
                [(k, v) for k, v in scores.items() if k != "overall"],
                ["35%", "30%", "25%", "10%"],
            )
        ]
    )

    html = _HTML_TEMPLATE.format(
        source=report.get("source", "in-memory dataframe"),
        generated_at=report.get("generated_at", datetime.now().isoformat(timespec="seconds")),
        overall=scores.get("overall", 0),
        grade=grade(scores.get("overall", 0)),
        rows_in=metrics.get("rows_in", 0),
        rows_out=metrics.get("rows_out", 0),
        duplicates=metrics.get("exact_duplicate_rows", 0) + metrics.get("fuzzy_duplicate_rows", 0),
        imputed=metrics.get("cells_imputed", 0),
        anomalies=metrics.get("n_anomalies", 0),
        dimension_table=_table(dims),
        profile_table=_table(profile),
        anomaly_table=_table(anomalies, "No anomalies detected."),
        fuzzy_table=_table(fuzzy_pairs, "No fuzzy duplicate pairs above the threshold."),
    )
    path.write_text(html)
    return path
