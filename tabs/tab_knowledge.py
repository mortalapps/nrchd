"""Tab 3 — Knowledge: RAG ingest, chunking, retrieval testing."""

import json
import streamlit as st
import tempfile
from pathlib import Path

_CONFIG_PATH = Path("outputs/.nrchd_config.json")


def _load_config() -> dict:
    if _CONFIG_PATH.exists():
        try:
            return json.loads(_CONFIG_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_config(data: dict):
    _CONFIG_PATH.parent.mkdir(exist_ok=True)
    _CONFIG_PATH.write_text(json.dumps(data))


def render():
    st.header("Add Knowledge")
    st.caption("Upload documents to ground LLM responses in your own data.")

    from engine.rag import list_knowledge_bases, ingest, delete_knowledge_base, RAGRetriever

    # ── Existing knowledge bases ──────────────────────────────────────────
    existing = list_knowledge_bases()
    if existing:
        st.subheader("Existing Knowledge Bases")
        for kb in existing:
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"📚 **{kb}**")
            if c2.button("Delete", key=f"del_{kb}"):
                delete_knowledge_base(kb)
                st.rerun()

    st.divider()

    # ── Create / add to knowledge base ───────────────────────────────────
    st.subheader("Ingest Documents")

    kb_name = st.text_input("Knowledge base name", placeholder="e.g. my-product-docs")
    uploaded_files = st.file_uploader(
        "Upload files (PDF, TXT, MD, DOCX, CSV)",
        type=["pdf", "txt", "md", "docx", "csv"],
        accept_multiple_files=True
    )

    c1, c2, c3 = st.columns(3)
    strategy = c1.selectbox("Chunking strategy", ["paragraph", "sentence", "fixed"])
    chunk_size = c2.number_input("Fixed chunk size (words)", 100, 2000, 500, disabled=(strategy != "fixed"))
    model_name = c3.selectbox("Embedding model", ["all-MiniLM-L6-v2", "all-mpnet-base-v2"], key="kb_model")

    if st.button("Ingest", disabled=not (kb_name and uploaded_files)):
        progress = st.progress(0, text="Ingesting...")
        status = st.empty()

        def on_progress(i, total, fname):
            progress.progress((i + 1) / total, text=f"Processing {fname}...")
            status.caption(f"File {i+1}/{total}: {fname}")

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for f in uploaded_files:
                # Sanitize filename — strip directory components from browser-supplied name
                safe_name = Path(f.name).name
                p = Path(tmp) / safe_name
                p.write_bytes(f.read())
                paths.append(p)

            try:
                n, warning = ingest(
                    name=kb_name,
                    file_paths=paths,
                    strategy=strategy,
                    chunk_size=int(chunk_size),
                    model_name=model_name,
                    progress_callback=on_progress,
                )
                progress.progress(1.0, text="Done!")
                if warning:
                    st.warning(warning)
                st.success(f"Added **{n:,}** new chunks to knowledge base **{kb_name}**.")
                st.session_state["active_kb"] = kb_name
            except Exception as e:
                st.error(f"Ingest failed: {e}")

    st.divider()

    # ── Test retrieval ────────────────────────────────────────────────────
    st.subheader("Test Retrieval")

    all_kbs = list_knowledge_bases()
    if not all_kbs:
        st.info("No knowledge bases yet — ingest some documents above.")
        return

    test_kb = st.selectbox("Knowledge base", all_kbs, key="test_kb")
    test_query = st.text_input("Sample query", placeholder="e.g. what is the return policy?")
    top_k = st.slider("Top K chunks", 1, 10, 3)

    if st.button("Retrieve", disabled=not test_query):
        retriever = RAGRetriever(test_kb, top_k=top_k)
        results = retriever.test_retrieval(test_query)
        for r in results:
            sim_label = f"similarity {r['similarity']:.4f}" if r.get("similarity") is not None else ""
            with st.expander(f"Chunk {r['chunk']}  {sim_label}"):
                st.text(r["text"])

    st.divider()

    # ── KB selection for Run tab — persisted to disk ──────────────────────
    st.subheader("Use in Run Tab")
    cfg = _load_config()
    saved_kb = cfg.get("run_kb")
    default_idx = (["(none)"] + all_kbs).index(saved_kb) if saved_kb in all_kbs else 0

    selected_kb = st.selectbox(
        "Knowledge base to use in Run tab",
        ["(none)"] + all_kbs,
        index=default_idx,
        key="run_kb_select"
    )
    run_kb = selected_kb if selected_kb != "(none)" else None
    st.session_state["run_kb"] = run_kb

    # Persist selection so it survives page refresh
    if run_kb != saved_kb:
        cfg["run_kb"] = run_kb
        _save_config(cfg)
