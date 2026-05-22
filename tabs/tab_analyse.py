"""Tab 2 — Analyse: dedup, cluster, outlier detection (local, no API)."""

import streamlit as st
import pandas as pd

_OOM_THRESHOLD = 5000


def _large_dataset_warning(n: int, operation: str):
    if n > _OOM_THRESHOLD:
        st.warning(
            f"⚠️ **{n:,} rows** — {operation} uses an O(n²) similarity matrix. "
            f"Datasets above {_OOM_THRESHOLD:,} rows switch to chunked comparison (slower but safe). "
            "Expect several minutes for very large files."
        )


def render():
    st.header("Clean data")
    st.caption("Run local analysis using Sentence Transformers — no API calls needed.")

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        st.info("Upload a CSV in the **Data** tab first.")
        return

    cols = list(df.columns)
    text_col = st.selectbox("Text column to analyse", options=cols, key="analyse_text_col")
    model_name = st.selectbox(
        "Embedding model",
        ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "paraphrase-multilingual-MiniLM-L12-v2"],
        help="all-MiniLM-L6-v2 is fast and works well for most cases."
    )

    texts = df[text_col].fillna("").astype(str).tolist()

    st.divider()

    # ── Deduplication ─────────────────────────────────────────────────────
    st.subheader("Semantic Deduplication")
    st.caption(
        "Threshold guide: **0.99** cosmetic only · **0.98** same question rewording · "
        "**0.95** borderline · **0.93** keep (genuinely different)"
    )
    threshold = st.slider("Similarity threshold", 0.80, 1.00, 0.98, 0.01)

    if st.button("Find Duplicates", key="btn_dedup"):
        _large_dataset_warning(len(texts), "deduplication")
        with st.spinner("Embedding and comparing..."):
            from engine.semantic import find_duplicates
            pairs = find_duplicates(texts, threshold=threshold, model_name=model_name)

        if not pairs:
            st.success(f"No duplicates found above {threshold:.2f} threshold.")
        else:
            st.warning(f"Found **{len(pairs)}** duplicate pairs.")
            rows = []
            for i, j, sim in pairs[:200]:
                rows.append({
                    "Row A": i,
                    "Row B": j,
                    "Similarity": f"{sim:.4f}",
                    "Text A": texts[i][:120],
                    "Text B": texts[j][:120],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            if st.button("Remove duplicates and download clean CSV"):
                # Collect all "right-side" indices from every pair — these are the
                # duplicates to remove.  This handles transitive chains (A~B, B~C)
                # correctly without requiring a full union-find: if B is a dup of A
                # and C is a dup of B, both B and C appear as j-values in pairs and
                # are excluded, regardless of whether A~C exceeds the threshold.
                duplicates = {j for _, j, _ in pairs}
                keep = [i for i in range(len(texts)) if i not in duplicates]
                clean_df = df.iloc[keep].reset_index(drop=True)
                st.download_button(
                    "Download clean CSV",
                    clean_df.to_csv(index=False).encode(),
                    file_name="deduplicated.csv",
                    mime="text/csv"
                )

    st.divider()

    # ── Clustering ────────────────────────────────────────────────────────
    st.subheader("Clustering")
    c1, c2 = st.columns(2)
    n_clusters = c1.number_input("Number of clusters", min_value=2, max_value=50, value=10)
    method = c2.selectbox("Method", ["kmeans", "agglomerative"])

    if st.button("Cluster Rows", key="btn_cluster"):
        with st.spinner("Clustering..."):
            from engine.semantic import cluster
            labels = cluster(texts, n_clusters=int(n_clusters), method=method, model_name=model_name)

        result_df = df.copy()
        result_df["cluster"] = labels
        st.success(f"Clustered into {n_clusters} groups.")

        for cid in sorted(set(labels)):
            group = result_df[result_df["cluster"] == cid]
            with st.expander(f"Cluster {cid} ({len(group)} rows)"):
                st.dataframe(group[[text_col]].head(10), use_container_width=True)

    st.divider()

    # ── Outlier Detection ─────────────────────────────────────────────────
    st.subheader("Outlier Detection")
    outlier_threshold = st.slider("Max-similarity threshold (below = outlier)", 0.1, 0.6, 0.3, 0.05)

    if st.button("Find Outliers", key="btn_outliers"):
        _large_dataset_warning(len(texts), "outlier detection")
        with st.spinner("Computing..."):
            from engine.semantic import find_outliers
            indices = find_outliers(texts, threshold=outlier_threshold, model_name=model_name)

        if not indices:
            st.success("No outliers found.")
        else:
            st.warning(f"Found **{len(indices)}** outlier rows.")
            st.dataframe(df.iloc[indices][[text_col]].head(50), use_container_width=True)

    st.divider()

    # ── Semantic Search ───────────────────────────────────────────────────
    st.subheader("Semantic Search")
    query = st.text_input("Search query", placeholder="e.g. explain gradient descent")
    top_k = st.slider("Top K results", 1, 20, 10)

    if st.button("Search", key="btn_search") and query:
        with st.spinner("Searching..."):
            from engine.semantic import semantic_search
            results = semantic_search(query, texts, top_k=top_k, model_name=model_name)

        rows = [{"Row": i, "Score": f"{s:.4f}", "Text": texts[i][:200]} for i, s in results]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.divider()

    # ── Cross-file Similarity ─────────────────────────────────────────────
    st.subheader("Cross-file Similarity")
    st.caption(
        "Find rows in a second CSV that are semantically similar to rows in the current file. "
        "Useful for detecting overlap between two datasets."
    )
    second_file = st.file_uploader("Upload second CSV", type=["csv"], key="cross_file_upload")
    if second_file:
        try:
            df_b = pd.read_csv(second_file)
            st.success(f"Loaded **{second_file.name}** — {len(df_b):,} rows × {len(df_b.columns)} columns")
            text_col_b = st.selectbox("Text column (second file)", list(df_b.columns), key="cross_text_col_b")
            cross_threshold = st.slider("Similarity threshold", 0.70, 1.00, 0.90, 0.01, key="cross_threshold")

            if st.button("Find Cross-file Matches", key="btn_cross"):
                texts_b = df_b[text_col_b].fillna("").astype(str).tolist()
                _large_dataset_warning(max(len(texts), len(texts_b)), "cross-file similarity")
                with st.spinner("Embedding and comparing..."):
                    from engine.semantic import cross_file_similarity
                    pairs = cross_file_similarity(texts, texts_b, threshold=cross_threshold, model_name=model_name)

                if not pairs:
                    st.success(f"No matches found above {cross_threshold:.2f} threshold.")
                else:
                    st.warning(f"Found **{len(pairs)}** matching pairs.")
                    rows_out = []
                    for i, j, sim in pairs[:200]:
                        rows_out.append({
                            "Row A (this file)": i,
                            "Row B (second file)": j,
                            "Similarity": f"{sim:.4f}",
                            "Text A": texts[i][:100],
                            "Text B": texts_b[j][:100],
                        })
                    st.dataframe(pd.DataFrame(rows_out), use_container_width=True)
                    st.download_button(
                        "Download matches CSV",
                        pd.DataFrame(rows_out).to_csv(index=False).encode(),
                        file_name="cross_file_matches.csv",
                        mime="text/csv",
                    )
        except Exception as e:
            st.error(f"Could not read second CSV: {e}")
