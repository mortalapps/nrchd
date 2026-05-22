"""Tab 5 — Run: real-time progress, stop support, batch status."""

import asyncio
import concurrent.futures
import threading
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from engine.utils import sanitize_output_name as _sanitize_output_name


def render():
    st.header("Run")
    st.caption("Execute the enrichment pipeline on your data.")

    # ── Pre-flight checks ─────────────────────────────────────────────────
    _fdf = st.session_state.get("filtered_df")
    df: pd.DataFrame | None = _fdf if _fdf is not None else st.session_state.get("df")
    schema: dict = st.session_state.get("task_schema", {})
    prompt_template: str = st.session_state.get("task_prompt", "")
    system_prompt: str = st.session_state.get("task_system", "")
    id_column: str = st.session_state.get("id_column", "")
    include_cols: list = st.session_state.get("include_columns", [])
    provider: str = st.session_state.get("llm_family", "Anthropic")

    issues = []
    if df is None:
        issues.append("No CSV loaded — go to **Data** tab.")
    if not schema:
        issues.append("No output schema defined — go to **Task** tab.")
    if not prompt_template:
        issues.append("No prompt template — go to **Task** tab.")
    if not id_column:
        issues.append("No ID column selected — go to **Data** tab.")

    if issues:
        for issue in issues:
            st.warning(issue)
        return

    # ── Run config summary ────────────────────────────────────────────────
    run_kb = st.session_state.get("run_kb")

    col1, col2 = st.columns(2)
    col1.metric("Rows to process", f"{len(df):,}")
    col2.metric("Knowledge base", run_kb or "None")

    # ── LLM Provider & Model ──────────────────────────────────────────────
    from engine.llm_clients import LLMClient, PROVIDER_FAMILIES, DEFAULT_MODELS, list_models
    from tabs.tab_knowledge import _load_config, _save_config

    st.subheader("LLM Provider & Model")
    _cfg = _load_config()

    _p_col, _m_col, _r_col = st.columns([3, 5, 1])

    # ── Family selector ───────────────────────────────────────────────────
    _saved_family = _cfg.get("llm_family", "Anthropic")
    if _saved_family not in PROVIDER_FAMILIES:
        _saved_family = "Anthropic"
    _sel_family = _p_col.selectbox(
        "Provider", PROVIDER_FAMILIES,
        index=PROVIDER_FAMILIES.index(st.session_state.get("llm_family", _saved_family)),
        key="llm_family",
    )

    # Reset model cache when family changes
    if st.session_state.get("_prev_family") != _sel_family:
        st.session_state.pop("llm_models_cache", None)
        st.session_state["_prev_family"] = _sel_family

    # ── Refresh button ────────────────────────────────────────────────────
    if _r_col.button("↻", help="Fetch latest models from provider", key="_refresh_models"):
        with st.spinner("Fetching models…"):
            fetched = list_models(_sel_family)
        if fetched:
            st.session_state["llm_models_cache"] = fetched
            st.success(f"Found {len(fetched)} models.")
        else:
            st.warning("Could not fetch models — check your API key. Showing defaults.")

    # ── Model selector ────────────────────────────────────────────────────
    _available = st.session_state.get("llm_models_cache", DEFAULT_MODELS.get(_sel_family, []))
    _saved_model = _cfg.get("llm_model", _available[0] if _available else "")
    _default_model = _saved_model if _saved_model in _available else (_available[0] if _available else "")
    _sel_model = _m_col.selectbox(
        "Model", _available,
        index=_available.index(_default_model) if _default_model in _available else 0,
        key="llm_model",
    )

    # Persist selections
    _changed = _cfg.get("llm_family") != _sel_family or _cfg.get("llm_model") != _sel_model
    if _changed:
        _cfg["llm_family"] = _sel_family
        _cfg["llm_model"] = _sel_model
        _save_config(_cfg)

    # Key validation
    _client_check = LLMClient(_sel_family, _sel_model)
    _ok, _err = _client_check.validate_key()
    if _ok:
        st.success("API key found ✓")
    else:
        st.warning(_err)

    # ── Run Settings ──────────────────────────────────────────────────────
    st.subheader("Run Settings")
    _c1, _c2, _c3, _c4 = st.columns(4)
    _c1.number_input("Batch size", min_value=1, max_value=500, value=100, key="batch_size")
    _c2.number_input("Max concurrent calls", min_value=1, max_value=20, value=10, key="max_concurrent")
    _c3.number_input("Max calls/min", min_value=1, max_value=60, value=10, key="max_per_minute")
    _c4.number_input("Call timeout (s)", min_value=10, max_value=600, value=120, key="call_timeout",
                     help="Seconds to wait for each LLM API call before timing out and retrying.")

    with st.expander("Advanced"):
        st.slider(
            "Temperature",
            min_value=0.0, max_value=1.0,
            value=0.0, step=0.05,
            key="temperature",
            help="0 = deterministic (recommended for structured output). Higher = more creative but less reliable JSON.",
        )

    st.divider()

    raw_name = st.text_input("Output filename", value="output.csv")
    output_name = _sanitize_output_name(raw_name)
    if not output_name:
        st.error("Invalid filename.")
        return
    if output_name != raw_name:
        st.caption(f"Filename sanitized to: `{output_name}`")

    output_path = Path("outputs") / output_name
    output_path.parent.mkdir(exist_ok=True)

    st.divider()

    # ── Test on 3 rows ────────────────────────────────────────────────────
    st.subheader("Test on 3 Rows")
    st.caption("Verify your prompt and schema work correctly before running on the full dataset.")

    _t_include = st.session_state.get("include_columns", list(df.columns))
    _t_sample = df[[c for c in _t_include if c in df.columns]].head(3)

    with st.expander("Sample rows that will be sent"):
        st.dataframe(_t_sample, use_container_width=True)

    if st.button("▷ Run test (3 rows)", disabled=not schema):
        import asyncio as _asyncio
        from engine.llm_clients import LLMClient as _LLMClient
        from engine.response_parser import parse_json_response as _parse, validate_row as _validate

        _t_family = st.session_state.get("llm_family", "Anthropic")
        _t_model  = st.session_state.get("llm_model", DEFAULT_MODELS["Anthropic"][0])
        _t_client = _LLMClient(_t_family, _t_model)
        _ok, _err = _t_client.validate_key()
        if not _ok:
            st.error(_err)
        else:
            _t_rows = _t_sample.to_dict(orient="records")
            _t_prompt = prompt_template.replace("{rows}", __import__("json").dumps(_t_rows, indent=2)).replace("{context}", "")
            if _t_rows:
                for _col, _val in _t_rows[0].items():
                    _t_prompt = _t_prompt.replace(f"{{{_col}}}", str(_val) if _val is not None else "")
            with st.spinner("Calling LLM…"):
                try:
                    _raw = _asyncio.run(_t_client.complete(_t_prompt, system=system_prompt))
                    _parsed = _parse(_raw)
                    _schema_types = {k: v["type"] for k, v in schema.items()}
                    _validated = [_validate(r, _schema_types) for r in _parsed]
                    st.success("Test passed!")
                    st.dataframe(__import__("pandas").DataFrame(_validated), use_container_width=True)
                    with st.expander("Raw LLM output"):
                        st.code(_raw[:2000], language="json")
                except Exception as _e:
                    st.error(f"Test failed: {_e}")

    st.divider()

    # ── Run controls ──────────────────────────────────────────────────────
    run_state = st.session_state.get("run_state", "idle")

    if run_state == "idle":
        if st.button("▶ Start Run", type="primary"):
            st.session_state["run_state"] = "running"
            st.session_state["run_progress"] = 0
            st.session_state["run_total"] = len(df)
            st.session_state["run_log"] = []
            st.session_state["stop_event"] = threading.Event()
            st.rerun()

    elif run_state == "running":
        stop_event: threading.Event = st.session_state["stop_event"]

        c1, c2 = st.columns([4, 1])
        c1.info("Running… this tab will update when the run completes.")
        if c2.button("⏹ Stop"):
            stop_event.set()
            st.session_state["run_state"] = "idle"
            st.rerun()

        progress_bar = st.progress(0, text="Starting…")
        log_area = st.empty()

        from engine.llm_clients import LLMClient
        from engine.batch_runner import run_batch
        from engine.rag import RAGRetriever

        _provider   = st.session_state.get("llm_family", "Anthropic")
        _model      = st.session_state.get("llm_model", DEFAULT_MODELS["Anthropic"][0])
        _batch_size = int(st.session_state.get("batch_size", 100))
        _max_conc   = int(st.session_state.get("max_concurrent", 10))
        _max_rpm    = int(st.session_state.get("max_per_minute", 10))
        _timeout    = int(st.session_state.get("call_timeout", 120))
        _temp       = float(st.session_state.get("temperature", 0.0))

        client = LLMClient(_provider, _model)
        rag = RAGRetriever(run_kb) if run_kb else None

        schema_types = {k: v["type"] for k, v in schema.items()}
        SYNTHETIC_ID = "_nrchd_id"
        prompt_cols = [c for c in (include_cols or list(df.columns)) if c != SYNTHETIC_ID]
        cols_to_send = list(dict.fromkeys([id_column] + prompt_cols))
        run_df = df[cols_to_send].copy()

        log_lines: list[str] = []

        def on_progress(done, total, msg):
            log_lines.append(f"[{time.strftime('%H:%M:%S')}] {msg} ({done}/{total})")
            try:
                pct = done / total if total else 0
                progress_bar.progress(min(pct, 1.0), text=f"{done}/{total} rows — {msg}")
                log_area.text("\n".join(log_lines[-20:]))
            except BaseException:
                # Streamlit raises StopException/RerunException (BaseException subclasses)
                # from background threads — swallow here so the runner isn't interrupted.
                pass

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    asyncio.run,
                    run_batch(
                        df=run_df,
                        id_column=id_column,
                        prompt_template=prompt_template,
                        output_schema=schema_types,
                        output_path=output_path,
                        client=client,
                        system_prompt=system_prompt,
                        batch_size=_batch_size,
                        max_concurrent=_max_conc,
                        max_calls_per_minute=_max_rpm,
                        call_timeout=_timeout,
                        temperature=_temp,
                        rag_retriever=rag,
                        stop_event=stop_event,
                        progress_callback=on_progress,
                    )
                )
                result = future.result()

            st.session_state["run_result"] = result
            st.session_state["run_state"] = "done"
            st.session_state["last_output_path"] = str(output_path)
            st.rerun()
        except Exception as e:
            st.error(f"Run failed: {e}")
            st.session_state["run_state"] = "idle"

    elif run_state == "done":
        st.success(f"Run complete! Output saved to `{output_path}`.")
        if st.button("Start new run"):
            st.session_state["run_state"] = "idle"
            st.rerun()
