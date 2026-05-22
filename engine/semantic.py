"""Sentence Transformer engine — dedup, cluster, outlier detection, semantic search."""

from __future__ import annotations

import threading
import numpy as np

_model_cache: dict[str, object] = {}
_model_lock = threading.Lock()
_CHUNK_SIZE = 2000  # rows per block for O(n²) protection
_OOM_THRESHOLD = 5000  # warn / switch to chunked above this


def _get_model(model_name: str = "all-MiniLM-L6-v2"):
    if model_name not in _model_cache:
        with _model_lock:
            if model_name not in _model_cache:  # double-checked inside lock
                from sentence_transformers import SentenceTransformer
                _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def embed(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    model = _get_model(model_name)
    return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)


def _sim_chunked(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    threshold: float,
    upper_triangle: bool = True,
) -> list[tuple[int, int, float]]:
    """Compare two embedding matrices in blocks to avoid one giant n×n allocation.

    upper_triangle=True (default): only emit pairs where gi < gj — used for
    self-similarity so each pair appears once.  Set False for cross-file comparisons
    where gi and gj index into different namespaces and the filter has no meaning.
    """
    pairs = []
    for i_start in range(0, len(emb_a), _CHUNK_SIZE):
        i_end = min(i_start + _CHUNK_SIZE, len(emb_a))
        for j_start in range(0, len(emb_b), _CHUNK_SIZE):
            j_end = min(j_start + _CHUNK_SIZE, len(emb_b))
            block = emb_a[i_start:i_end] @ emb_b[j_start:j_end].T
            rows_idx, cols_idx = np.where(block >= threshold)
            for r, c in zip(rows_idx, cols_idx):
                gi, gj = int(i_start + r), int(j_start + c)
                if upper_triangle and gi >= gj:
                    continue
                pairs.append((gi, gj, float(block[r, c])))
    return pairs


def find_duplicates(
    texts: list[str],
    threshold: float = 0.98,
    model_name: str = "all-MiniLM-L6-v2",
) -> list[tuple[int, int, float]]:
    """Return (i, j, similarity) pairs where similarity >= threshold, sorted descending."""
    embeddings = embed(texts, model_name)
    n = len(texts)

    if n <= _OOM_THRESHOLD:
        sim = embeddings @ embeddings.T
        rows_idx, cols_idx = np.where(sim >= threshold)
        pairs = [
            (int(i), int(j), float(sim[i, j]))
            for i, j in zip(rows_idx, cols_idx)
            if i < j
        ]
    else:
        pairs = _sim_chunked(embeddings, embeddings, threshold)

    return sorted(pairs, key=lambda x: -x[2])


def cluster(
    texts: list[str],
    n_clusters: int = 10,
    method: str = "kmeans",
    model_name: str = "all-MiniLM-L6-v2",
) -> list[int]:
    """Return cluster label per text."""
    from sklearn.cluster import KMeans, AgglomerativeClustering

    embeddings = embed(texts, model_name)
    n_clusters = min(n_clusters, len(texts))

    if method == "agglomerative":
        model = AgglomerativeClustering(n_clusters=n_clusters)
    else:
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")

    return model.fit_predict(embeddings).tolist()


def find_outliers(
    texts: list[str],
    threshold: float = 0.3,
    model_name: str = "all-MiniLM-L6-v2",
) -> list[int]:
    """Return indices of rows whose max similarity to any other row < threshold."""
    n = len(texts)
    if n <= 1:
        return []
    embeddings = embed(texts, model_name)

    if n <= _OOM_THRESHOLD:
        sim = embeddings @ embeddings.T
        np.fill_diagonal(sim, 0.0)
        max_sims = sim.max(axis=1)
    else:
        max_sims = np.zeros(n, dtype=np.float32)
        for i_start in range(0, n, _CHUNK_SIZE):
            i_end = min(i_start + _CHUNK_SIZE, n)
            for j_start in range(0, n, _CHUNK_SIZE):
                j_end = min(j_start + _CHUNK_SIZE, n)
                block = embeddings[i_start:i_end] @ embeddings[j_start:j_end].T
                if i_start == j_start:
                    np.fill_diagonal(block, 0.0)
                block_max = block.max(axis=1)
                max_sims[i_start:i_end] = np.maximum(max_sims[i_start:i_end], block_max)

    return [i for i, s in enumerate(max_sims) if s < threshold]


def semantic_search(
    query: str,
    texts: list[str],
    top_k: int = 10,
    model_name: str = "all-MiniLM-L6-v2",
) -> list[tuple[int, float]]:
    """Return (index, score) pairs for top_k most similar texts to query."""
    q_emb = embed([query], model_name)[0]
    t_emb = embed(texts, model_name)
    scores = (t_emb @ q_emb).tolist()
    ranked = sorted(enumerate(scores), key=lambda x: -x[1])
    return ranked[:top_k]


def cross_file_similarity(
    texts_a: list[str],
    texts_b: list[str],
    threshold: float = 0.95,
    model_name: str = "all-MiniLM-L6-v2",
) -> list[tuple[int, int, float]]:
    """Return (i_a, i_b, similarity) for pairs above threshold across two lists."""
    emb_a = embed(texts_a, model_name)
    emb_b = embed(texts_b, model_name)
    # Cross-file: gi indexes into texts_a, gj into texts_b — different namespaces,
    # so the upper-triangle filter (gi < gj) must be disabled.
    return sorted(_sim_chunked(emb_a, emb_b, threshold, upper_triangle=False), key=lambda x: -x[2])
