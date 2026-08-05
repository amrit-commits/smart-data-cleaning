"""Streamlit dashboard for the Smart Data Cleaning & Anomaly Detection System.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PipelineConfig
from src.data_loader import load_data
from src.pipeline import DataCleaningPipeline
from src.quality_report import grade, save_html_report

SAMPLE_PATH = Path("data/raw/messy_customers.csv")

INK = "#12191C"
PINE = "#0E4F4A"
OCHRE = "#C98A00"
ALERT = "#B3372C"
MIST = "#EEF2F1"

st.set_page_config(page_title="Data Quality Console", page_icon="\u25a3", layout="wide")

st.markdown(
    f"""
    <style>
      html, body, [class*="css"] {{ color: {INK}; }}
      .stApp {{ background: #FBFCFC; }}
      h1, h2, h3 {{ letter-spacing: -0.01em; }}
      .readout {{
        font-family: ui-monospace, "JetBrains Mono", "SFMono-Regular", Menlo, monospace;
      }}
      .panel {{
        border: 1px solid #DCE4E2; border-radius: 6px; padding: 14px 16px; background: #fff;
      }}
      .panel .k {{ font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
                   color: #6B7A78; }}
      .panel .v {{ font-size: 26px; font-weight: 600; font-family: ui-monospace,
                   "JetBrains Mono", Menlo, monospace; }}
      .rule {{ height: 6px; background: {MIST}; border-radius: 3px; margin-top: 6px; }}
      .rule > span {{ display: block; height: 100%; border-radius: 3px; }}
      .dim {{ display: flex; justify-content: space-between; font-size: 13px;
              margin-top: 12px; }}
      .stTabs [data-baseweb="tab"] {{ font-size: 14px; }}
      footer, #MainMenu {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_pipeline_cached(df: pd.DataFrame, settings: dict, source: str):
    cfg = PipelineConfig()
    cfg.id_columns = settings["id_columns"]
    cfg.duplicates.similarity_threshold = settings["similarity"]
    cfg.duplicates.top_k_neighbours = settings["top_k"]
    cfg.duplicates.fuzzy_enabled = settings["fuzzy_enabled"]
    cfg.drop_exact_duplicates = settings["drop_exact"]
    cfg.drop_fuzzy_duplicates = settings["drop_fuzzy"]
    cfg.imputation.n_neighbors = settings["neighbors"]
    cfg.anomaly.contamination = settings["contamination"]
    cfg.anomaly.n_estimators = settings["n_estimators"]
    cfg.remove_anomalies = settings["remove_anomalies"]

    pipeline = DataCleaningPipeline(cfg)
    return pipeline.run(df, source_name=source)


def panel(label: str, value, caption: str = "") -> str:
    tail = f'<div class="k" style="margin-top:6px">{caption}</div>' if caption else ""
    return f'<div class="panel"><div class="k">{label}</div><div class="v">{value}</div>{tail}</div>'


def dimension_rules(scores: dict) -> str:
    rows = []
    for key, weight in zip(["completeness", "uniqueness", "validity", "consistency"],
                           ["35%", "30%", "25%", "10%"]):
        value = scores.get(key, 0)
        colour = PINE if value >= 90 else OCHRE if value >= 75 else ALERT
        rows.append(
            f'<div class="dim"><span>{key.title()} '
            f'<span style="color:#8A9694">weight {weight}</span></span>'
            f'<span class="readout">{value:.1f}</span></div>'
            f'<div class="rule"><span style="width:{min(value,100)}%;background:{colour}"></span></div>'
        )
    return "".join(rows)


# ---------------------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------------------
st.sidebar.title("Data Quality Console")
st.sidebar.caption("Hashing + TF-IDF cosine \u00b7 KNN Imputer \u00b7 Isolation Forest")

uploaded = st.sidebar.file_uploader("Upload a dataset", type=["csv", "xlsx", "json"])

source_df = None
source_name = ""
if uploaded is not None:
    source_name = uploaded.name
    if uploaded.name.endswith(".csv"):
        source_df = pd.read_csv(uploaded)
    elif uploaded.name.endswith(".xlsx"):
        source_df = pd.read_excel(uploaded)
    else:
        source_df = pd.read_json(uploaded)
elif SAMPLE_PATH.exists():
    source_name = f"{SAMPLE_PATH.name} (sample)"
    source_df = load_data(SAMPLE_PATH)

if source_df is None:
    st.info(
        "Upload a CSV, Excel or JSON file to begin. "
        "To load the bundled demo dataset, run `python scripts/generate_sample_data.py` first."
    )
    st.stop()

st.sidebar.divider()
id_columns = st.sidebar.multiselect(
    "ID columns (kept, but excluded from modelling)",
    options=list(source_df.columns),
    default=[c for c in source_df.columns if c.lower().endswith("_id")][:1],
)

st.sidebar.subheader("Duplicates")
fuzzy_enabled = st.sidebar.toggle("Fuzzy matching", value=True)
similarity = st.sidebar.slider("Cosine similarity threshold", 0.60, 0.99, 0.85, 0.01)
top_k = st.sidebar.slider("Neighbours compared per row", 2, 20, 5)
drop_exact = st.sidebar.checkbox("Remove exact duplicates", value=True)
drop_fuzzy = st.sidebar.checkbox("Remove near duplicates", value=True)

st.sidebar.subheader("Missing values")
neighbors = st.sidebar.slider("KNN imputer neighbours (k)", 2, 20, 5)

st.sidebar.subheader("Anomalies")
contamination = st.sidebar.slider("Expected anomaly rate", 0.005, 0.15, 0.02, 0.005)
n_estimators = st.sidebar.select_slider("Trees in the forest", [100, 200, 300, 500], value=300)
remove_anomalies = st.sidebar.checkbox("Remove flagged rows from output", value=False)

settings = {
    "id_columns": id_columns,
    "similarity": similarity,
    "top_k": top_k,
    "fuzzy_enabled": fuzzy_enabled,
    "drop_exact": drop_exact,
    "drop_fuzzy": drop_fuzzy,
    "neighbors": neighbors,
    "contamination": contamination,
    "n_estimators": n_estimators,
    "remove_anomalies": remove_anomalies,
}

with st.spinner("Running the pipeline..."):
    result = run_pipeline_cached(source_df, settings, source_name)

m = result.report["metrics"]
s = result.report["quality_score"]

# ---------------------------------------------------------------------------------------
# header
# ---------------------------------------------------------------------------------------
st.title("Data quality console")
st.caption(f"{source_name} \u00b7 {m['rows_in']:,} rows \u00b7 {m['cols_in']} columns")

left, right = st.columns([1, 2])
with left:
    colour = PINE if s["overall"] >= 90 else OCHRE if s["overall"] >= 75 else ALERT
    st.markdown(
        f"""<div class="panel">
              <div class="k">Overall quality score</div>
              <div class="v" style="font-size:44px;color:{colour}">{s['overall']:.1f}</div>
              <div class="rule"><span style="width:{s['overall']}%;background:{colour}"></span></div>
              <div class="k" style="margin-top:10px">{grade(s['overall'])}</div>
            </div>""",
        unsafe_allow_html=True,
    )
with right:
    st.markdown(f'<div class="panel">{dimension_rules(s)}</div>', unsafe_allow_html=True)

st.write("")
cols = st.columns(5)
cards = [
    ("Rows retained", f"{m['rows_out']:,}", f"from {m['rows_in']:,}"),
    ("Exact duplicates", m["exact_duplicate_rows"], f"{m['exact_duplicate_groups']} groups"),
    ("Near duplicates", m["fuzzy_duplicate_rows"], f"{m['fuzzy_clusters']} clusters"),
    ("Cells imputed", f"{m['cells_imputed']:,}", f"{m['missing_pct']}% were missing"),
    ("Anomalies", m["n_anomalies"], f"{m['anomaly_rate_pct']}% of rows"),
]
for col, (label, value, caption) in zip(cols, cards):
    col.markdown(panel(label, value, caption), unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------------------
# tabs
# ---------------------------------------------------------------------------------------
tab_profile, tab_dupes, tab_missing, tab_anoms, tab_export = st.tabs(
    ["Column profile", "Duplicates", "Missing values", "Anomalies", "Export"]
)

# --- profile ---------------------------------------------------------------------------
with tab_profile:
    st.subheader("Raw column profile")
    profile = result.profile
    st.dataframe(profile, width="stretch", hide_index=True)

    fig = px.bar(
        profile.sort_values("missing_pct", ascending=False),
        x="missing_pct", y="column", orientation="h",
        labels={"missing_pct": "Missing %", "column": ""},
        color_discrete_sequence=[PINE],
    )
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Formatting consistency by column")
    consistency = m.get("consistency_by_column", {})
    if consistency:
        cdf = pd.DataFrame(sorted(consistency.items()), columns=["column", "consistent %"])
        st.dataframe(cdf, width="stretch", hide_index=True)
    else:
        st.caption("No text columns to check.")

# --- duplicates ------------------------------------------------------------------------
with tab_dupes:
    c1, c2 = st.columns(2)
    c1.metric("Exact duplicate rows", m["exact_duplicate_rows"])
    c2.metric("Near duplicate rows", m["fuzzy_duplicate_rows"])

    st.caption(
        "Exact duplicates are found by hashing each normalised row (case, punctuation and "
        "whitespace folded). Near duplicates are found by character n-gram TF-IDF plus "
        "cosine similarity, so typos and reordered spacing still match."
    )

    pairs = result.duplicates.fuzzy_pairs
    if pairs.empty:
        st.info("No pairs above the current similarity threshold.")
    else:
        st.subheader("Similarity distribution")
        fig = px.histogram(pairs, x="similarity", nbins=30,
                           color_discrete_sequence=[PINE],
                           labels={"similarity": "Cosine similarity"})
        fig.add_vline(x=similarity, line_dash="dash", line_color=ALERT)
        fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Matched pairs")
        st.dataframe(pairs.head(200), width="stretch", hide_index=True)

        st.subheader("Inspect a pair")
        choice = st.selectbox(
            "Pair", options=pairs.head(50).index,
            format_func=lambda i: f"rows {pairs.loc[i,'index_a']} \u2194 "
                                  f"{pairs.loc[i,'index_b']}  (sim {pairs.loc[i,'similarity']})",
        )
        a, b = int(pairs.loc[choice, "index_a"]), int(pairs.loc[choice, "index_b"])
        comparison = result.raw.loc[[a, b]].T.astype(str)
        comparison.columns = [f"row {a}", f"row {b}"]
        comparison["differs"] = comparison.iloc[:, 0] != comparison.iloc[:, 1]
        st.dataframe(comparison, width="stretch")

# --- missing values --------------------------------------------------------------------
with tab_missing:
    before = pd.Series(result.imputation.missing_before, name="before")
    after = pd.Series(result.imputation.missing_after, name="after")
    comp = pd.concat([before, after], axis=1).fillna(0).reset_index(names="column")
    comp = comp[comp["before"] > 0]

    if comp.empty:
        st.success("No missing values in this dataset.")
    else:
        fig = go.Figure()
        fig.add_bar(x=comp["column"], y=comp["before"], name="Before", marker_color=OCHRE)
        fig.add_bar(x=comp["column"], y=comp["after"], name="After", marker_color=PINE)
        fig.update_layout(barmode="group", height=340, plot_bgcolor="white",
                          margin=dict(l=0, r=0, t=10, b=0),
                          yaxis_title="Missing cells")
        st.plotly_chart(fig, width="stretch")

    if result.imputation.dropped_columns:
        st.warning(
            "Dropped as too sparse to impute: " + ", ".join(result.imputation.dropped_columns)
        )

    evaluation = result.imputation.evaluation
    if evaluation:
        st.subheader("How good is the imputation?")
        st.caption(
            f"A random {int(100 * 0.10)}% of *known* values were hidden, imputed, and compared "
            f"against the truth on {evaluation['eval_rows']:,} uncorrupted rows. "
            "Errors are shown in standard deviations so columns on different scales are comparable."
        )
        e1, e2, e3 = st.columns(3)
        e1.metric("Scaled MAE", f"{evaluation['scaled_mae']} sd")
        e2.metric("Scaled RMSE", f"{evaluation['scaled_rmse']} sd")
        e3.metric("Macro R\u00b2", evaluation["macro_r2"])

        per_col = pd.DataFrame(evaluation["per_column"]).T.reset_index(names="column")
        st.dataframe(per_col, width="stretch", hide_index=True)
        st.caption(
            "A negative R\u00b2 means the column carries no signal the other columns can predict, "
            "so KNN cannot beat a plain mean fill for it \u2014 useful to know before trusting it."
        )

# --- anomalies --------------------------------------------------------------------------
with tab_anoms:
    st.caption(
        "Isolation Forest scores each row by how few random splits it takes to isolate it. "
        "Rows that separate quickly sit far from the bulk of the data."
    )

    clean = result.clean
    numeric_cols = result.anomalies.feature_columns

    if not numeric_cols:
        st.info("No numeric columns available for anomaly detection.")
    else:
        c1, c2 = st.columns(2)
        x_axis = c1.selectbox("X axis", numeric_cols, index=0)
        y_axis = c2.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols) - 1))

        plot_df = clean.assign(status=clean["is_anomaly"].map({True: "Anomaly", False: "Normal"}))
        fig = px.scatter(
            plot_df, x=x_axis, y=y_axis, color="status",
            color_discrete_map={"Normal": "#9DB3AF", "Anomaly": ALERT},
            hover_data=["anomaly_score"], opacity=0.75,
        )
        fig.update_layout(height=430, plot_bgcolor="white", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

        fig2 = px.histogram(clean, x="anomaly_score", nbins=50,
                            color_discrete_sequence=[PINE],
                            labels={"anomaly_score": "Anomaly score (0-100)"})
        fig2.update_layout(height=260, plot_bgcolor="white", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig2, width="stretch")

        st.subheader("Flagged rows")
        table = result.anomaly_table
        if table.empty:
            st.success("Nothing flagged at the current threshold.")
        else:
            front = [c for c in ["anomaly_score", "anomaly_reason"] if c in table.columns]
            rest = [c for c in table.columns if c not in front + ["anomaly_label", "is_anomaly"]]
            st.dataframe(table[front + rest].head(200), width="stretch", hide_index=True)
            st.caption("`anomaly_reason` lists the features furthest from the column median, "
                       "in robust z-score units, so a flagged row can be investigated.")

# --- export -----------------------------------------------------------------------------
with tab_export:
    st.subheader("Take the results with you")

    csv_bytes = result.clean.to_csv(index=False).encode()
    st.download_button("Download cleaned dataset (CSV)", csv_bytes,
                       file_name="cleaned_data.csv", mime="text/csv")

    import json

    json_bytes = json.dumps(result.report, indent=2, default=str).encode()
    st.download_button("Download quality report (JSON)", json_bytes,
                       file_name="quality_report.json", mime="application/json")

    tmp_dir = Path(".streamlit_tmp")
    html_path = save_html_report(
        result.report, result.profile,
        result.anomaly_table.head(15), result.duplicates.fuzzy_pairs.head(15),
        tmp_dir,
    )
    st.download_button("Download quality report (HTML)", html_path.read_bytes(),
                       file_name="quality_report.html", mime="text/html")

    st.subheader("Cleaned data preview")
    st.dataframe(result.clean.head(100), width="stretch", hide_index=True)

    with st.expander("Run configuration"):
        st.json(result.report["config"])
