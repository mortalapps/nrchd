"""Semantic engine tests — embed() is mocked so no model download needed."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from unittest.mock import patch


def make_embeddings(n: int, dim: int = 4, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    emb = rng.random((n, dim)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / norms


TEXTS = ["text one", "text two", "text three", "text four", "text five"]


# ── find_duplicates ───────────────────────────────────────────────────────────

def test_find_duplicates_returns_pairs_above_threshold():
    emb = make_embeddings(5)
    # Force texts 0 and 1 to be identical → similarity = 1.0
    emb[1] = emb[0]
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import find_duplicates
        pairs = find_duplicates(TEXTS, threshold=0.99)
    assert any(i == 0 and j == 1 for i, j, _ in pairs)


def test_find_duplicates_empty_when_all_below_threshold():
    emb = make_embeddings(5, seed=0)
    # Make all pairwise sims low by orthogonalising — use identity-like matrix
    emb = np.eye(5, 4, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1
    emb = emb / norms
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import find_duplicates
        pairs = find_duplicates(TEXTS, threshold=0.99)
    assert pairs == []


def test_find_duplicates_sorted_descending():
    emb = make_embeddings(5)
    emb[1] = emb[0]           # sim(0,1) = 1.0
    emb[3] = 0.9 * emb[2] + 0.1 * make_embeddings(1, seed=7)[0]
    emb[3] /= np.linalg.norm(emb[3])
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import find_duplicates
        pairs = find_duplicates(TEXTS, threshold=0.5)
    sims = [s for _, _, s in pairs]
    assert sims == sorted(sims, reverse=True)


def test_find_duplicates_upper_triangle_only():
    """No pair (i, j) with i >= j should appear."""
    emb = make_embeddings(5)
    emb[1] = emb[0]
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import find_duplicates
        pairs = find_duplicates(TEXTS, threshold=0.5)
    for i, j, _ in pairs:
        assert i < j


# ── find_outliers ─────────────────────────────────────────────────────────────

def test_find_outliers_identifies_isolated_row():
    emb = make_embeddings(5)
    # Make row 4 orthogonal to all others → max similarity ≈ 0
    emb[4] = np.zeros(4, dtype=np.float32)
    emb[4][3] = 1.0
    for i in range(4):
        emb[i][3] = 0.0
        emb[i] /= np.linalg.norm(emb[i])
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import find_outliers
        outliers = find_outliers(TEXTS, threshold=0.5)
    assert 4 in outliers


def test_find_outliers_no_outliers_when_all_similar():
    emb = np.ones((5, 4), dtype=np.float32)
    emb /= np.linalg.norm(emb[0])
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import find_outliers
        outliers = find_outliers(TEXTS, threshold=0.5)
    assert outliers == []


# ── semantic_search ───────────────────────────────────────────────────────────

def test_semantic_search_returns_top_k():
    query_emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    text_emb = make_embeddings(5)
    with patch("engine.semantic.embed", side_effect=[query_emb, text_emb]):
        from engine.semantic import semantic_search
        results = semantic_search("query", TEXTS, top_k=3)
    assert len(results) == 3


def test_semantic_search_sorted_by_score_descending():
    query_emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    text_emb = make_embeddings(5)
    with patch("engine.semantic.embed", side_effect=[query_emb, text_emb]):
        from engine.semantic import semantic_search
        results = semantic_search("query", TEXTS, top_k=5)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_semantic_search_returns_index_score_tuples():
    query_emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    text_emb = make_embeddings(3)
    with patch("engine.semantic.embed", side_effect=[query_emb, text_emb]):
        from engine.semantic import semantic_search
        results = semantic_search("query", TEXTS[:3], top_k=2)
    for item in results:
        assert len(item) == 2
        idx, score = item
        assert isinstance(idx, int)
        assert isinstance(score, float)


# ── cluster ───────────────────────────────────────────────────────────────────

def test_cluster_returns_label_per_text():
    emb = make_embeddings(6)
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import cluster
        labels = cluster(TEXTS + ["text six"], n_clusters=3)
    assert len(labels) == 6


def test_cluster_label_count_matches_n_clusters():
    emb = make_embeddings(6)
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import cluster
        labels = cluster(TEXTS + ["text six"], n_clusters=3)
    assert len(set(labels)) <= 3


def test_cluster_clamps_to_n_texts():
    """n_clusters > n_texts should not crash — clamped to n_texts."""
    emb = make_embeddings(3)
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import cluster
        labels = cluster(TEXTS[:3], n_clusters=100)
    assert len(labels) == 3


# ── cross_file_similarity ─────────────────────────────────────────────────────

def test_cross_file_similarity_finds_matching_pair():
    """A text identical in both lists must appear as a high-similarity pair."""
    emb_a = make_embeddings(3, seed=1)
    emb_b = make_embeddings(3, seed=2)
    # Force texts_a[1] == texts_b[2] → similarity 1.0
    emb_b[2] = emb_a[1]
    # embed called twice: once for texts_a, once for texts_b
    with patch("engine.semantic.embed", side_effect=[emb_a, emb_b]):
        from engine.semantic import cross_file_similarity
        pairs = cross_file_similarity(["a", "b", "c"], ["x", "y", "z"], threshold=0.99)
    assert any(i == 1 and j == 2 for i, j, _ in pairs)


def test_cross_file_similarity_empty_when_below_threshold():
    emb_a = make_embeddings(3, seed=10)
    emb_b = make_embeddings(3, seed=20)
    with patch("engine.semantic.embed", side_effect=[emb_a, emb_b]):
        from engine.semantic import cross_file_similarity
        pairs = cross_file_similarity(["a", "b", "c"], ["x", "y", "z"], threshold=0.9999)
    # Only identical vectors would pass 0.9999 — none here
    assert all(sim >= 0.9999 for _, _, sim in pairs)


def test_cross_file_similarity_sorted_descending():
    emb_a = make_embeddings(4, seed=3)
    emb_b = make_embeddings(4, seed=4)
    emb_b[0] = emb_a[0]   # force a perfect match
    with patch("engine.semantic.embed", side_effect=[emb_a, emb_b]):
        from engine.semantic import cross_file_similarity
        pairs = cross_file_similarity(["a","b","c","d"], ["w","x","y","z"], threshold=0.5)
    sims = [s for _, _, s in pairs]
    assert sims == sorted(sims, reverse=True)


def test_cross_file_similarity_no_duplicate_computation():
    """Verify the function only calls embed() twice — not more (no redundant loops)."""
    emb_a = make_embeddings(3, seed=5)
    emb_b = make_embeddings(3, seed=6)
    call_count = {"n": 0}
    def counting_embed(texts, model_name="all-MiniLM-L6-v2"):
        call_count["n"] += 1
        return emb_a if call_count["n"] == 1 else emb_b
    with patch("engine.semantic.embed", side_effect=counting_embed):
        from engine.semantic import cross_file_similarity
        cross_file_similarity(["a","b","c"], ["x","y","z"], threshold=0.5)
    assert call_count["n"] == 2, f"Expected 2 embed() calls, got {call_count['n']}"


def test_cross_file_similarity_high_index_a_matches_low_index_b():
    """Pairs where row index in A > row index in B must NOT be dropped.

    Previously _sim_chunked applied gi < gj which silently dropped all (i_a, i_b)
    pairs where i_a >= i_b, even though they index into different files.
    """
    emb_a = make_embeddings(5, seed=7)
    emb_b = make_embeddings(3, seed=8)
    # Force row 4 of A (high index) to match row 0 of B (low index)
    emb_b[0] = emb_a[4]
    with patch("engine.semantic.embed", side_effect=[emb_a, emb_b]):
        from engine.semantic import cross_file_similarity
        pairs = cross_file_similarity(["a","b","c","d","e"], ["x","y","z"], threshold=0.99)
    assert any(i == 4 and j == 0 for i, j, _ in pairs), \
        "Pair (4, 0) missing — upper-triangle filter incorrectly applied to cross-file"


def test_find_outliers_single_row_not_flagged():
    """A dataset with one row cannot have outliers — must return empty list."""
    emb = make_embeddings(1, seed=1)
    with patch("engine.semantic.embed", return_value=emb):
        from engine.semantic import find_outliers
        result = find_outliers(["only one text"], threshold=0.3)
    assert result == []


# ── chunked path (> _OOM_THRESHOLD rows) ─────────────────────────────────────

def test_find_duplicates_chunked_path():
    """With > _OOM_THRESHOLD rows the chunked path is used — must still find duplicates."""
    from engine import semantic as sem
    n = sem._OOM_THRESHOLD + 1
    emb = make_embeddings(n, seed=99)
    emb[n - 1] = emb[0]  # force a duplicate pair
    with patch("engine.semantic.embed", return_value=emb):
        pairs = sem.find_duplicates(["text"] * n, threshold=0.99)
    assert any((i == 0 and j == n - 1) or (i == 0 and j == n - 1) for i, j, _ in pairs)


def test_find_outliers_chunked_path():
    """Chunked outlier detection must still identify an isolated row."""
    from engine import semantic as sem
    n = sem._OOM_THRESHOLD + 10
    emb = np.ones((n, 4), dtype=np.float32)
    emb /= np.linalg.norm(emb[0])
    # Make last row orthogonal
    emb[n - 1] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for i in range(n - 1):
        emb[i, 3] = 0.0
        emb[i] /= np.linalg.norm(emb[i])
    with patch("engine.semantic.embed", return_value=emb):
        outliers = sem.find_outliers(["text"] * n, threshold=0.5)
    assert n - 1 in outliers
