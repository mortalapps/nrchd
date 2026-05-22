"""RAG engine tests — chunking and file reading, no ChromaDB required."""

import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from engine.rag import _chunk_text, _read_file


# ── _chunk_text: paragraph ────────────────────────────────────────────────────

def test_chunk_paragraph_splits_on_double_newline():
    text = "This is the first paragraph with enough content.\n\nThis is the second paragraph with enough content.\n\nThis is the third paragraph with enough content."
    chunks = _chunk_text(text, "paragraph")
    assert len(chunks) == 3
    assert "first paragraph" in chunks[0]
    assert "second paragraph" in chunks[1]


def test_chunk_paragraph_filters_short():
    text = "Hi\n\nThis is a longer paragraph that exceeds the minimum length."
    chunks = _chunk_text(text, "paragraph")
    assert all(len(c) > 20 for c in chunks)
    assert not any(c == "Hi" for c in chunks)


def test_chunk_paragraph_single_block():
    text = "Just one block with no double newlines at all."
    chunks = _chunk_text(text, "paragraph")
    assert len(chunks) == 1


# ── _chunk_text: sentence ─────────────────────────────────────────────────────

def test_chunk_sentence_splits_on_period():
    text = "This is a sufficiently long first sentence. This is a sufficiently long second sentence. This is a sufficiently long third sentence."
    chunks = _chunk_text(text, "sentence")
    assert len(chunks) >= 2


def test_chunk_sentence_splits_on_question_mark():
    text = "Is this question long enough to pass the filter? This statement is definitely longer than twenty characters. And this one too."
    chunks = _chunk_text(text, "sentence")
    assert len(chunks) >= 2


def test_chunk_sentence_filters_short():
    text = "Ok. This sentence is definitely longer than twenty characters."
    chunks = _chunk_text(text, "sentence")
    assert all(len(c) > 20 for c in chunks)


# ── _chunk_text: fixed ────────────────────────────────────────────────────────

def test_chunk_fixed_produces_correct_word_count():
    words = ["word"] * 50
    text = " ".join(words)
    chunks = _chunk_text(text, "fixed", chunk_size=10)
    assert len(chunks) == 5
    for chunk in chunks:
        assert len(chunk.split()) == 10


def test_chunk_fixed_last_chunk_smaller():
    words = ["word"] * 25
    text = " ".join(words)
    chunks = _chunk_text(text, "fixed", chunk_size=10)
    assert len(chunks) == 3  # 10 + 10 + 5
    assert len(chunks[-1].split()) == 5


def test_chunk_fixed_filters_short():
    text = "a b"  # too few words to form a meaningful chunk
    chunks = _chunk_text(text, "fixed", chunk_size=10)
    assert chunks == []  # "a b" is 3 chars, < 20


# ── _chunk_text: general ──────────────────────────────────────────────────────

def test_chunk_empty_text():
    assert _chunk_text("", "paragraph") == []
    assert _chunk_text("", "sentence") == []
    assert _chunk_text("", "fixed") == []


def test_chunk_all_strategies_filter_under_20_chars():
    short = "Hi there.\n\nYes.\n\nNo."
    for strategy in ["paragraph", "sentence", "fixed"]:
        chunks = _chunk_text(short, strategy)
        assert all(len(c) > 20 for c in chunks), f"Strategy {strategy} returned short chunk"


# ── _read_file: txt ───────────────────────────────────────────────────────────

def test_read_file_txt():
    with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as f:
        f.write("Hello from a text file.\nLine two.")
        tmp = Path(f.name)
    try:
        text = _read_file(tmp)
        assert "Hello from a text file." in text
        assert "Line two." in text
    finally:
        tmp.unlink()


def test_read_file_md():
    with tempfile.NamedTemporaryFile(suffix=".md", mode="w", delete=False) as f:
        f.write("# Heading\n\nSome content.")
        tmp = Path(f.name)
    try:
        text = _read_file(tmp)
        assert "Heading" in text
    finally:
        tmp.unlink()


def test_read_file_unknown_extension_returns_empty():
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
        tmp = Path(f.name)
    try:
        text = _read_file(tmp)
        assert text == ""
    finally:
        tmp.unlink()


def test_read_file_csv():
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
        f.write("col1,col2\nval1,val2\nval3,val4\n")
        tmp = Path(f.name)
    try:
        text = _read_file(tmp)
        assert "col1" in text
        assert "val1" in text
    finally:
        tmp.unlink()


# ── RAGRetriever.retrieve_for_batch top_k safety ──────────────────────────────

def test_retrieve_for_batch_does_not_mutate_top_k():
    """retrieve_for_batch must not modify self.top_k — it's shared across async tasks."""
    import asyncio
    from unittest.mock import MagicMock

    from engine.rag import RAGRetriever

    mock_collection = MagicMock()
    mock_collection.query.return_value = {"documents": [["chunk1", "chunk2", "chunk3"]]}
    import numpy as np
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3, 0.4]])

    retriever = RAGRetriever.__new__(RAGRetriever)
    retriever.kb_name = "test_kb"
    retriever.top_k = 3
    retriever._model = None
    retriever._collection = None
    retriever._get_model = MagicMock(return_value=mock_model)
    retriever._get_collection = MagicMock(return_value=mock_collection)

    original_top_k = retriever.top_k
    rows = [{"q": "question one"}, {"q": "question two"}, {"q": "question three"}]
    asyncio.run(retriever.retrieve_for_batch(rows))

    assert retriever.top_k == original_top_k, \
        f"top_k was mutated: expected {original_top_k}, got {retriever.top_k}"


# ── RAGRetriever.retrieve_with_scores ────────────────────────────────────────

def test_retrieve_with_scores_returns_similarity():
    """retrieve_with_scores must return dicts with a 'similarity' key derived from distance."""
    import numpy as np
    from unittest.mock import MagicMock
    from engine.rag import RAGRetriever

    mock_collection = MagicMock()
    # ChromaDB returns cosine distance; 0.5 distance → similarity 0.75
    mock_collection.query.return_value = {
        "documents": [["chunk A", "chunk B"]],
        "distances": [[0.5, 1.0]],
    }
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3, 0.4]])

    retriever = RAGRetriever.__new__(RAGRetriever)
    retriever.kb_name = "kb"
    retriever.top_k = 2
    retriever._model = None
    retriever._collection = None
    retriever._init_lock = __import__("threading").Lock()
    retriever._get_model = MagicMock(return_value=mock_model)
    retriever._get_collection = MagicMock(return_value=mock_collection)

    results = retriever.retrieve_with_scores("test query")
    assert len(results) == 2
    assert results[0]["similarity"] == round(1 - 0.5 / 2, 4)  # 0.75
    assert results[1]["similarity"] == round(1 - 1.0 / 2, 4)  # 0.5
    assert results[0]["text"] == "chunk A"


# ── batch_runner temperature passthrough ──────────────────────────────────────

def test_run_batch_passes_temperature_to_client():
    """run_batch must forward the temperature parameter to client.complete."""
    import asyncio
    import pandas as pd
    from pathlib import Path
    from unittest.mock import MagicMock, AsyncMock, patch

    mock_client = MagicMock()
    captured = {}

    async def fake_complete(prompt, system="", max_tokens=4096, temperature=0.0):
        captured["temperature"] = temperature
        return '[{"label": "ok"}]'

    mock_client.complete = fake_complete

    df = pd.DataFrame({"id": [1], "text": ["hello"]})

    with patch("engine.batch_runner._append_atomic"):
        asyncio.run(
            __import__("engine.batch_runner", fromlist=["run_batch"]).run_batch(
                df=df,
                id_column="id",
                prompt_template="analyse: {rows}",
                output_schema={"label": "string"},
                output_path=Path("/tmp/nrchd_test_temp.csv"),
                client=mock_client,
                temperature=0.7,
            )
        )

    assert captured.get("temperature") == 0.7, f"Expected 0.7, got {captured.get('temperature')}"


# ── sanitize_output_name (engine.utils) ──────────────────────────────────────

def test_sanitize_output_name_strips_traversal():
    from engine.utils import sanitize_output_name
    assert sanitize_output_name("../../.env") == ".env.csv"
    assert sanitize_output_name("../../../etc/passwd") == "passwd.csv"


def test_sanitize_output_name_appends_csv():
    from engine.utils import sanitize_output_name
    assert sanitize_output_name("results") == "results.csv"


def test_sanitize_output_name_keeps_valid_csv():
    from engine.utils import sanitize_output_name
    assert sanitize_output_name("output.csv") == "output.csv"
    assert sanitize_output_name("my_results_2024.csv") == "my_results_2024.csv"


def test_sanitize_output_name_empty_returns_none():
    from engine.utils import sanitize_output_name
    assert sanitize_output_name("") is None
    assert sanitize_output_name("/") is None
