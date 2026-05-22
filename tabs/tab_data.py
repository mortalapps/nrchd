"""Tab 1 — Data: upload, preview, column role mapping, row filtering."""

import streamlit as st
import pandas as pd


def _paginated_df(source_df: pd.DataFrame, key: str, page_size: int = 20):
    total = len(source_df)
    total_pages = max(1, (total + page_size - 1) // page_size)
    page_key = f"_page_{key}"
    if page_key not in st.session_state:
        st.session_state[page_key] = 0

    page = st.session_state[page_key]

    c1, c2, c3, c4, info = st.columns([1, 1, 1, 1, 8])
    if c1.button("⏮", key=f"{key}_first", help="First page"):
        st.session_state[page_key] = 0
        page = 0
    if c2.button("◀", key=f"{key}_prev", help="Previous page"):
        st.session_state[page_key] = max(0, page - 1)
        page = st.session_state[page_key]
    if c3.button("▶", key=f"{key}_next", help="Next page"):
        st.session_state[page_key] = min(total_pages - 1, page + 1)
        page = st.session_state[page_key]
    if c4.button("⏭", key=f"{key}_last", help="Last page"):
        st.session_state[page_key] = total_pages - 1
        page = st.session_state[page_key]
    info.caption(f"Page {page + 1} of {total_pages}  ·  rows {page*page_size + 1}–{min((page+1)*page_size, total)} of {total:,}")

    st.dataframe(source_df.iloc[page * page_size:(page + 1) * page_size], use_container_width=True)


def render():
    st.header("Input data")
    st.caption("Upload a CSV and configure which columns to use.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"], key="csv_upload")
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.session_state["df"] = df
            st.session_state["csv_name"] = uploaded.name
            # Clear any previously injected synthetic ID so stale state doesn't carry over
            st.session_state.pop("_nrchd_id_injected", None)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            return

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        st.info("Upload a CSV file to get started.")
        return

    st.success(f"Loaded **{st.session_state.get('csv_name', 'file.csv')}** — {len(df):,} rows × {len(df.columns)} columns")

    with st.expander("Preview", expanded=True):
        _paginated_df(df, key="main_preview", page_size=20)

    st.divider()

    # ── Column role mapping ───────────────────────────────────────────────
    st.subheader("Column Roles")
    st.caption("Select which column uniquely identifies each row (used for resumability).")
    SYNTHETIC_ID = "_nrchd_id"
    cols = list(df.columns)
    id_col = st.selectbox(
        "ID column",
        options=["(none — use row index)"] + cols,
        index=0,
        help="Used only for resumability. Choose 'none' if no unique ID column exists."
    )

    if id_col == "(none — use row index)":
        if SYNTHETIC_ID not in df.columns:
            df.insert(0, SYNTHETIC_ID, range(len(df)))
            st.session_state["df"] = df
        id_col = SYNTHETIC_ID
        st.info("Using row index as internal ID. This column won't be sent to the LLM.")
    elif df[id_col].nunique() < len(df):
        st.warning(
            f"⚠️ Column `{id_col}` has duplicate values. "
            "Rows with the same ID will be skipped on re-runs — consider using '(none — use row index)' instead."
        )

    st.session_state["id_column"] = id_col

    # ── Column visibility ─────────────────────────────────────────────────
    st.subheader("Columns to Include in Prompts")
    st.caption("Uncheck columns you don't want sent to the LLM (e.g. internal IDs, metadata).")
    all_cols = [c for c in df.columns if c != SYNTHETIC_ID]
    default_excluded = {id_col}
    include_cols = []
    cols_per_row = 3
    col_groups = [all_cols[i:i+cols_per_row] for i in range(0, len(all_cols), cols_per_row)]
    for group in col_groups:
        ui_cols = st.columns(cols_per_row)
        for col_widget, col_name in zip(ui_cols, group):
            checked = col_widget.checkbox(col_name, value=(col_name not in default_excluded), key=f"col_include_{col_name}")
            if checked:
                include_cols.append(col_name)
    st.session_state["include_columns"] = include_cols

    st.divider()

    # ── Row filtering ─────────────────────────────────────────────────────
    st.subheader("Row Filtering")
    st.caption("Process a subset of rows (useful for testing or re-running failed batches).")
    filter_mode = st.radio(
        "Filter mode",
        ["All rows", "First N rows", "Custom range", "Column value"],
        horizontal=True,
    )

    if filter_mode == "First N rows":
        n = st.number_input("Number of rows", min_value=1, max_value=len(df), value=min(10, len(df)))
        st.session_state["filtered_df"] = df.head(int(n))
    elif filter_mode == "Custom range":
        c1, c2 = st.columns(2)
        start = c1.number_input("Start row (0-indexed)", min_value=0, max_value=len(df)-1, value=0)
        end = c2.number_input("End row (exclusive)", min_value=1, max_value=len(df), value=min(100, len(df)))
        st.session_state["filtered_df"] = df.iloc[int(start):int(end)]
    elif filter_mode == "Column value":
        fc1, fc2 = st.columns(2)
        filter_col = fc1.selectbox("Filter column", cols, key="filter_col_select")
        unique_vals = df[filter_col].dropna().unique().tolist()
        filter_vals = fc2.multiselect("Include values", unique_vals, default=unique_vals[:1] if unique_vals else [])
        if filter_vals:
            st.session_state["filtered_df"] = df[df[filter_col].isin(filter_vals)]
        else:
            st.session_state["filtered_df"] = df
    else:
        st.session_state["filtered_df"] = df

    filtered: pd.DataFrame = st.session_state.get("filtered_df", df)
    st.caption(f"**{len(filtered):,}** rows will be processed.")
    if filter_mode != "All rows" and len(filtered) < len(df):
        with st.expander("Preview filtered rows"):
            _paginated_df(filtered, key="filtered_preview", page_size=20)
