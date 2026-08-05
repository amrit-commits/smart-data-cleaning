"""Exact and fuzzy duplicate detection.

Two complementary strategies:

1. **Exact duplicates** - every row is normalised (lowercase, trimmed, whitespace
   collapsed) and hashed with MD5/SHA. Rows sharing a hash are byte-identical after
   normalisation. Hashing gives O(n) detection instead of O(n^2) pairwise comparison.

2. **Fuzzy / near duplicates** - the text columns of every row are concatenated into a
   single string, vectorised with character n-gram TF-IDF and compared with cosine
   similarity. "Rahul Sharma, rahul@gmail.com" and "Rahul  Sharmaa, rahul@gmial.com"
   hash differently but sit at ~0.9 cosine similarity, so they get caught here.

   To keep this scalable we do not build the full n x n similarity matrix. Instead a
   sparse `NearestNeighbors` index retrieves the top-k most similar rows per record
   (blocking), and only those candidate pairs are scored. Connected pairs are then
   merged into clusters with a union-find structure.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from .config import DuplicateConfig
from .data_loader import text_columns as get_text_columns

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s@.]")


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def normalize_value(value) -> str:
    """Lower-case, strip punctuation noise and collapse whitespace."""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = _PUNCT_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def build_row_strings(
    df: pd.DataFrame, columns: List[str], normalize: bool = True
) -> pd.Series:
    """Concatenate the given columns of each row into one string."""
    if not columns:
        columns = list(df.columns)

    frame = df[columns].astype(object)
    if normalize:
        frame = frame.map(normalize_value)
    else:
        frame = frame.map(lambda v: "" if pd.isna(v) else str(v))
    return frame.agg(" | ".join, axis=1)


class UnionFind:
    """Minimal union-find (disjoint set) used to merge duplicate pairs into clusters."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path compression
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# --------------------------------------------------------------------------------------
# results container
# --------------------------------------------------------------------------------------
@dataclass
class DuplicateResult:
    row_hash: pd.Series
    exact_group: pd.Series                 # group id, -1 when the row is unique
    fuzzy_group: pd.Series                 # cluster id, -1 when the row has no near-dup
    fuzzy_pairs: pd.DataFrame              # index_a, index_b, similarity
    n_exact_duplicates: int = 0            # redundant rows (group size - 1 summed)
    n_fuzzy_duplicates: int = 0
    exact_groups: int = 0
    fuzzy_clusters: int = 0
    columns_used: List[str] = field(default_factory=list)

    def summary(self) -> Dict:
        return {
            "exact_duplicate_rows": int(self.n_exact_duplicates),
            "exact_duplicate_groups": int(self.exact_groups),
            "fuzzy_duplicate_rows": int(self.n_fuzzy_duplicates),
            "fuzzy_clusters": int(self.fuzzy_clusters),
            "columns_used": self.columns_used,
        }


# --------------------------------------------------------------------------------------
# exact duplicates via hashing
# --------------------------------------------------------------------------------------
def hash_rows(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    algorithm: str = "md5",
    normalize: bool = True,
) -> pd.Series:
    """Return a hash digest per row of the (normalised) selected columns."""
    columns = columns or list(df.columns)
    row_strings = build_row_strings(df, columns, normalize=normalize)
    hasher = getattr(hashlib, algorithm)
    return row_strings.map(lambda s: hasher(s.encode("utf-8")).hexdigest())


def find_exact_duplicates(row_hash: pd.Series) -> Tuple[pd.Series, int, int]:
    """Group rows by hash. Returns (group_ids, n_redundant_rows, n_groups)."""
    counts = row_hash.value_counts()
    dup_hashes = counts[counts > 1]

    mapping = {h: i for i, h in enumerate(dup_hashes.index)}
    groups = row_hash.map(mapping).fillna(-1).astype(int)

    n_redundant = int((dup_hashes - 1).sum())
    return groups, n_redundant, int(len(dup_hashes))


# --------------------------------------------------------------------------------------
# fuzzy duplicates via TF-IDF + cosine similarity
# --------------------------------------------------------------------------------------
def find_fuzzy_duplicates(
    df: pd.DataFrame,
    columns: List[str],
    cfg: DuplicateConfig,
) -> Tuple[pd.Series, pd.DataFrame, int, int]:
    """TF-IDF char-ngram vectorisation + cosine kNN search for near duplicate rows."""
    n = len(df)
    empty_pairs = pd.DataFrame(columns=["index_a", "index_b", "similarity"])
    if n < 2 or not columns:
        return pd.Series([-1] * n, index=df.index), empty_pairs, 0, 0

    corpus = build_row_strings(df, columns, normalize=True).tolist()
    if all(not text.strip() for text in corpus):
        return pd.Series([-1] * n, index=df.index), empty_pairs, 0, 0

    vectorizer = TfidfVectorizer(
        analyzer=cfg.analyzer,
        ngram_range=cfg.ngram_range,
        max_features=cfg.max_features,
        min_df=1,
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(corpus)
    logger.info("TF-IDF matrix: %s x %s", *tfidf.shape)

    # blocking: only compare each row against its top-k nearest neighbours
    k = min(cfg.top_k_neighbours + 1, n)
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    nn.fit(tfidf)
    distances, indices = nn.kneighbors(tfidf)

    uf = UnionFind(n)
    pairs: List[Tuple[int, int, float]] = []
    seen: set[Tuple[int, int]] = set()

    for i in range(n):
        for dist, j in zip(distances[i], indices[i]):
            if i == j:
                continue
            similarity = 1.0 - float(dist)
            if similarity < cfg.similarity_threshold:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((key[0], key[1], round(similarity, 4)))
            uf.union(i, j)

    # roots that contain more than one member become clusters
    roots = np.array([uf.find(i) for i in range(n)])
    root_counts = pd.Series(roots).value_counts()
    dup_roots = root_counts[root_counts > 1]
    root_to_cluster = {r: c for c, r in enumerate(dup_roots.index)}

    cluster_ids = pd.Series(
        [root_to_cluster.get(r, -1) for r in roots], index=df.index, dtype=int
    )
    n_redundant = int((dup_roots - 1).sum())

    pair_df = pd.DataFrame(pairs, columns=["index_a", "index_b", "similarity"])
    if not pair_df.empty:
        positions = {pos: label for pos, label in enumerate(df.index)}
        pair_df["index_a"] = pair_df["index_a"].map(positions)
        pair_df["index_b"] = pair_df["index_b"].map(positions)
        pair_df = pair_df.sort_values("similarity", ascending=False).reset_index(drop=True)

    return cluster_ids, pair_df, n_redundant, int(len(dup_roots))


# --------------------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------------------
def detect_duplicates(
    df: pd.DataFrame,
    cfg: DuplicateConfig | None = None,
    text_columns: Optional[List[str]] = None,
) -> DuplicateResult:
    """Run exact + fuzzy duplicate detection over a DataFrame."""
    cfg = cfg or DuplicateConfig()

    columns = text_columns or cfg.text_columns
    if not columns:
        columns = get_text_columns(df)
    if not columns:  # purely numeric table -> fall back to all columns
        columns = list(df.columns)

    row_hash = hash_rows(df, columns=list(df.columns), algorithm=cfg.hash_algorithm,
                         normalize=cfg.normalize_text)
    exact_group, n_exact, n_exact_groups = find_exact_duplicates(row_hash)

    if cfg.fuzzy_enabled:
        # rows already flagged as exact copies are excluded so the fuzzy pass reports
        # only the *additional* near-duplicates it discovers
        redundant = df.index[row_hash.duplicated(keep="first").to_numpy()]
        subset = df.drop(index=redundant)
        sub_clusters, pairs, n_fuzzy, n_clusters = find_fuzzy_duplicates(subset, columns, cfg)
        fuzzy_group = pd.Series(-1, index=df.index, dtype=int)
        fuzzy_group.loc[sub_clusters.index] = sub_clusters.values
    else:
        fuzzy_group = pd.Series(-1, index=df.index, dtype=int)
        pairs = pd.DataFrame(columns=["index_a", "index_b", "similarity"])
        n_fuzzy = n_clusters = 0

    result = DuplicateResult(
        row_hash=row_hash,
        exact_group=exact_group,
        fuzzy_group=fuzzy_group,
        fuzzy_pairs=pairs,
        n_exact_duplicates=n_exact,
        n_fuzzy_duplicates=n_fuzzy,
        exact_groups=n_exact_groups,
        fuzzy_clusters=n_clusters,
        columns_used=list(columns),
    )
    logger.info("Duplicates -> %s", result.summary())
    return result


def deduplicate(
    df: pd.DataFrame,
    result: DuplicateResult,
    drop_exact: bool = True,
    drop_fuzzy: bool = True,
) -> pd.DataFrame:
    """Keep the first record of every duplicate group / fuzzy cluster."""
    out = df.copy()
    drop_idx: set = set()

    if drop_exact:
        mask = result.exact_group != -1
        for _, group in out[mask].groupby(result.exact_group[mask]):
            drop_idx.update(group.index[1:])

    if drop_fuzzy:
        mask = result.fuzzy_group != -1
        for _, group in out[mask].groupby(result.fuzzy_group[mask]):
            drop_idx.update(group.index[1:])

    return out.drop(index=list(drop_idx))
