"""Tab 6 — Results: summary stats, filterable output, download."""

import json
import streamlit as st
import pandas as pd
from pathlib import Path


def render():
    st.header("Results")

    result_df: pd.DataFrame | None = st.session_state.get("run_result")

    # Use the path from the last run if available; fall back to default
    output_path = Path(st.session_state.get("last_output_path", "outputs/output.csv"))
    if result_df is None and output_path.exists():
        try:
            result_df = pd.read_csv(output_path)
        except Exception:
            pass

    if result_df is None:
        st.info("No results yet — run the pipeline in the **Run** tab.")
        outputs = list(Path("outputs").glob("*.csv")) if Path("outputs").exists() else []
        if outputs:
            st.divider()
            st.subheader("Existing outputs")
            selected = st.selectbox("Load file", [f.name for f in outputs])
            if st.button("Load"):
                result_df = pd.read_csv(Path("outputs") / selected)
                st.session_state["run_result"] = result_df
                st.rerun()
        return

    # ── Prominent failure banners ─────────────────────────────────────────
    failed_path = output_path.with_suffix(".failed.json")
    if failed_path.exists():
        try:
            with open(failed_path) as f:
                failed = json.load(f)
            st.warning(
                f"⚠️ **{len(failed)} batch(es) failed** and rows were marked `_nrchd_failed=True`. "
                "Re-run the pipeline to retry them automatically."
            )
            with st.expander("Show failure details"):
                for i, entry in enumerate(failed[:5]):
                    st.caption(f"**Error {i+1}:** `{entry.get('error', 'unknown')}`")
        except Exception:
            pass

    if "_nrchd_coerce_errors" in result_df.columns:
        bad = result_df["_nrchd_coerce_errors"].dropna()
        bad = bad[bad.astype(str).str.strip() != ""]
        if not bad.empty:
            all_fields = sorted({f for row in bad for f in row.split(",")})
            st.warning(
                f"⚠️ **Type coercion errors** in {len(bad)} row(s). "
                f"Fields affected: `{'`, `'.join(all_fields)}`. "
                "These fields were set to null — check your schema types."
            )

    schema: dict = st.session_state.get("task_schema", {})
    output_cols = list(schema.keys())
    all_cols = list(result_df.columns)

    # ── Summary stats ─────────────────────────────────────────────────────
    st.subheader("Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total rows", f"{len(result_df):,}")
    c2.metric("Output columns", len(output_cols))

    n_failed_rows = 0
    if "_nrchd_failed" in result_df.columns:
        n_failed_rows = int(result_df["_nrchd_failed"].astype(str).str.lower().eq("true").sum())
    c3.metric("Failed rows", n_failed_rows,
              delta=f"{n_failed_rows} need re-run" if n_failed_rows else None,
              delta_color="inverse" if n_failed_rows else "off")

    # Per-output-column stats — unified bool detection and counting
    if output_cols:
        st.subheader("Output Field Stats")
        stat_rows = []
        for col in output_cols:
            if col not in result_df.columns:
                continue
            series = result_df[col]
            null_count = int(series.isna().sum())
            stat_row: dict = {"field": col, "null_count": null_count}

            # Unified bool check: normalise everything to lowercase strings first
            lower_vals = series.dropna().astype(str).str.strip().str.lower().unique()
            is_bool = set(lower_vals).issubset({"true", "false", "1", "0", "yes", "no"})
            if is_bool:
                true_count = int(series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"}).sum())
                false_count = int(len(series) - null_count - true_count)
                stat_row["true"] = true_count
                stat_row["false"] = false_count

            stat_rows.append(stat_row)
        if stat_rows:
            st.dataframe(pd.DataFrame(stat_rows), use_container_width=True)

    st.divider()

    # ── Filters ───────────────────────────────────────────────────────────
    st.subheader("Filter & Browse")
    show_cols = st.multiselect("Columns to show", all_cols, default=all_cols[:8])

    filter_col = st.selectbox("Filter by column", ["(none)"] + output_cols)
    filtered = result_df.copy()
    if filter_col != "(none)" and filter_col in result_df.columns:
        unique_vals = result_df[filter_col].dropna().unique().tolist()
        chosen_vals = st.multiselect("Values to include", unique_vals, default=unique_vals)
        filtered = filtered[filtered[filter_col].isin(chosen_vals)]

    st.caption(f"Showing {len(filtered):,} rows")
    st.dataframe(filtered[show_cols] if show_cols else filtered, use_container_width=True)

    st.divider()

    # ── Semantic search within results ────────────────────────────────────
    st.subheader("Semantic Search in Results")
    search_cols = [c for c in all_cols if result_df[c].dtype == object]
    if search_cols:
        s1, s2, s3 = st.columns([4, 2, 1])
        search_query = s1.text_input("Search query", placeholder="e.g. refund policy", label_visibility="collapsed")
        search_col = s2.selectbox("Column to search", search_cols, label_visibility="collapsed")
        search_k = s3.number_input("Top K", 1, 50, 10, label_visibility="collapsed")
        if st.button("Search", key="results_search") and search_query:
            with st.spinner("Embedding and searching..."):
                from engine.semantic import semantic_search
                texts_to_search = result_df[search_col].fillna("").astype(str).tolist()
                hits = semantic_search(search_query, texts_to_search, top_k=int(search_k))
            hit_rows = [{"Row": i, "Score": f"{s:.4f}", search_col: texts_to_search[i][:200]} for i, s in hits]
            st.dataframe(pd.DataFrame(hit_rows), use_container_width=True)
    else:
        st.caption("No text columns available for semantic search.")

    st.divider()

    # ── Download ──────────────────────────────────────────────────────────
    st.subheader("Download")
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download full output (CSV)",
        result_df.to_csv(index=False).encode(),
        file_name="nrchd_output.csv",
        mime="text/csv",
    )
    c2.download_button(
        "Download filtered view (CSV)",
        filtered.to_csv(index=False).encode(),
        file_name="nrchd_filtered.csv",
        mime="text/csv",
    )

    # Extra downloads: failed rows and clean rows
    if "_nrchd_failed" in result_df.columns:
        failed_rows = result_df[result_df["_nrchd_failed"].astype(str).str.lower().eq("true")]
        clean_rows = result_df[~result_df["_nrchd_failed"].astype(str).str.lower().eq("true")]
        c3, c4 = st.columns(2)
        if not failed_rows.empty:
            c3.download_button(
                f"Download failed rows only ({len(failed_rows):,})",
                failed_rows.to_csv(index=False).encode(),
                file_name="nrchd_failed.csv",
                mime="text/csv",
            )
        if not clean_rows.empty:
            c4.download_button(
                f"Download successful rows only ({len(clean_rows):,})",
                clean_rows.to_csv(index=False).encode(),
                file_name="nrchd_clean.csv",
                mime="text/csv",
            )
