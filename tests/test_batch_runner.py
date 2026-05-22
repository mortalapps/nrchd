import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
from engine.batch_runner import _append_atomic, _get_processed_ids, _build_prompt


# ── _append_atomic ────────────────────────────────────────────────────────────

def test_append_atomic_creates_file(tmp_path):
    out = tmp_path / "out.csv"
    df = pd.DataFrame([{"id": "1", "val": "a", "_nrchd_failed": False}])
    _append_atomic(df, out)
    assert out.exists()
    result = pd.read_csv(out)
    assert len(result) == 1
    assert result["id"].iloc[0] == 1 or str(result["id"].iloc[0]) == "1"


def test_append_atomic_two_batches(tmp_path):
    out = tmp_path / "out.csv"
    df1 = pd.DataFrame([{"id": "1", "val": "a", "_nrchd_failed": False}])
    df2 = pd.DataFrame([{"id": "2", "val": "b", "_nrchd_failed": False}])
    _append_atomic(df1, out)
    _append_atomic(df2, out)
    result = pd.read_csv(out)
    assert len(result) == 2
    assert set(result["id"].astype(str)) == {"1", "2"}


def test_append_atomic_preserves_columns(tmp_path):
    out = tmp_path / "out.csv"
    df = pd.DataFrame([{"id": "1", "question": "What is ML?", "is_valid": True, "_nrchd_failed": False}])
    _append_atomic(df, out)
    result = pd.read_csv(out)
    assert "question" in result.columns
    assert "is_valid" in result.columns


def test_append_atomic_no_partial_on_double_write(tmp_path):
    """Second append must not duplicate data from first."""
    out = tmp_path / "out.csv"
    df = pd.DataFrame([{"id": "1", "_nrchd_failed": False}])
    _append_atomic(df, out)
    _append_atomic(df, out)  # same data — should now have 2 rows total (not deduplicated by this function)
    result = pd.read_csv(out)
    assert len(result) == 2  # append semantics, not upsert


# ── _get_processed_ids ────────────────────────────────────────────────────────

def test_get_processed_ids_missing_file(tmp_path):
    out = tmp_path / "does_not_exist.csv"
    ids = _get_processed_ids(out, "id")
    assert ids == set()


def test_get_processed_ids_basic(tmp_path):
    out = tmp_path / "out.csv"
    df = pd.DataFrame([
        {"id": "1", "_nrchd_failed": False},
        {"id": "2", "_nrchd_failed": False},
    ])
    _append_atomic(df, out)
    ids = _get_processed_ids(out, "id")
    assert ids == {"1", "2"}


def test_get_processed_ids_excludes_failed(tmp_path):
    out = tmp_path / "out.csv"
    df = pd.DataFrame([
        {"id": "1", "_nrchd_failed": False},
        {"id": "2", "_nrchd_failed": True},   # failed — must be retried
        {"id": "3", "_nrchd_failed": False},
    ])
    _append_atomic(df, out)
    ids = _get_processed_ids(out, "id")
    assert "2" not in ids
    assert {"1", "3"}.issubset(ids)


def test_get_processed_ids_no_failed_column(tmp_path):
    """Files written before _nrchd_failed column was added should still work."""
    out = tmp_path / "out.csv"
    df = pd.DataFrame([{"id": "1"}, {"id": "2"}])
    df.to_csv(out, index=False)
    ids = _get_processed_ids(out, "id")
    assert ids == {"1", "2"}


# ── _build_prompt ─────────────────────────────────────────────────────────────

def test_build_prompt_replaces_rows():
    rows = [{"question": "What is ML?"}]
    template = "Process these rows: {rows}"
    result = _build_prompt(template, rows)
    assert json.dumps(rows, ensure_ascii=False, indent=2) in result


def test_build_prompt_replaces_context_with_empty_when_none():
    template = "Context: {context}\nRows: {rows}"
    result = _build_prompt(template, [], context_chunks=None)
    assert "Context: \n" in result


def test_build_prompt_replaces_context_with_chunks():
    chunks = ["chunk one", "chunk two"]
    template = "Context: {context}"
    result = _build_prompt(template, [], context_chunks=chunks)
    assert "chunk one\n\nchunk two" in result


def test_build_prompt_no_leftover_placeholders():
    template = "Rows: {rows} Context: {context}"
    result = _build_prompt(template, [{"a": 1}], context_chunks=["ctx"])
    assert "{rows}" not in result
    assert "{context}" not in result
