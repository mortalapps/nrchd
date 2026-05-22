"""RAG engine — ChromaDB ingest, chunking, and per-row retrieval."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Literal

import chromadb
from chromadb.config import Settings


_CHROMA_DIR = Path(__file__).parent.parent / "knowledge_bases"


def _get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(
        path=str(_CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False)
    )


def list_knowledge_bases() -> list[str]:
    client = _get_client()
    return [c.name for c in client.list_collections()]


def delete_knowledge_base(name: str):
    client = _get_client()
    client.delete_collection(name)


def _chunk_text(
    text: str,
    strategy: Literal["fixed", "paragraph", "sentence"],
    chunk_size: int = 500,
) -> list[str]:
    if strategy == "paragraph":
        chunks = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    elif strategy == "sentence":
        chunks = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    else:
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunks.append(" ".join(words[i : i + chunk_size]))
    return [c for c in chunks if len(c) > 20]


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    elif suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".csv":
        import pandas as pd
        df = pd.read_csv(path)
        return df.to_string(index=False)
    return ""


def ingest(
    name: str,
    file_paths: list[Path],
    strategy: Literal["fixed", "paragraph", "sentence"] = "paragraph",
    chunk_size: int = 500,
    model_name: str = "all-MiniLM-L6-v2",
    progress_callback=None,
) -> tuple[int, str | None]:
    """
    Ingest files into a named ChromaDB collection.
    Returns (chunks_added, warning_message | None).
    Skips chunks whose IDs already exist to prevent duplicates on re-ingest.
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)

    client = _get_client()
    requested_metadata = {"hnsw:space": "cosine"}
    collection = client.get_or_create_collection(name=name, metadata=requested_metadata)

    # Warn if existing collection has different metadata
    warning: str | None = None
    existing_meta = collection.metadata or {}
    if existing_meta != requested_metadata:
        warning = (
            f"Knowledge base '{name}' already exists with metadata {existing_meta}. "
            f"Requested {requested_metadata}. Existing settings will be used."
        )

    total_added = 0
    for file_idx, path in enumerate(file_paths):
        if progress_callback:
            progress_callback(file_idx, len(file_paths), path.name)
        text = _read_file(path)
        chunks = _chunk_text(text, strategy, chunk_size)
        if not chunks:
            continue

        ids = [f"{path.stem}_{file_idx}_{j}" for j in range(len(chunks))]

        # Skip IDs that already exist — prevents duplicate chunks on re-ingest
        existing = collection.get(ids=ids, include=[])
        existing_ids = set(existing["ids"]) if existing["ids"] else set()
        new_mask = [i for i, id_ in enumerate(ids) if id_ not in existing_ids]

        if not new_mask:
            continue

        new_chunks = [chunks[i] for i in new_mask]
        new_ids = [ids[i] for i in new_mask]
        new_meta = [{"source": path.name, "chunk": i} for i in new_mask]
        embeddings = model.encode(new_chunks, normalize_embeddings=True).tolist()

        collection.add(
            ids=new_ids,
            embeddings=embeddings,
            documents=new_chunks,
            metadatas=new_meta,
        )
        total_added += len(new_chunks)

    return total_added, warning


class RAGRetriever:
    def __init__(self, kb_name: str, top_k: int = 3, model_name: str = "all-MiniLM-L6-v2"):
        self.kb_name = kb_name
        self.top_k = top_k
        self.model_name = model_name
        self._collection = None
        self._model = None
        self._init_lock = threading.Lock()

    def _get_collection(self):
        if self._collection is None:
            with self._init_lock:
                if self._collection is None:
                    client = _get_client()
                    self._collection = client.get_collection(self.kb_name)
        return self._collection

    def _get_model(self):
        if self._model is None:
            with self._init_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def retrieve(self, query: str) -> list[str]:
        model = self._get_model()
        q_emb = model.encode([query], normalize_embeddings=True).tolist()
        results = self._get_collection().query(
            query_embeddings=q_emb,
            n_results=self.top_k,
            include=["documents"]
        )
        return results["documents"][0] if results["documents"] else []

    async def retrieve_for_batch(self, rows: list[dict]) -> list[str]:
        """
        Build a combined query from first, middle, and last rows to cover the
        batch's topic range — not just row[0].
        """
        if not rows:
            return []
        indices = sorted({0, len(rows) // 2, len(rows) - 1})
        seen: set[str] = set()
        parts: list[str] = []
        for idx in indices:
            part = " ".join(str(v) for v in list(rows[idx].values())[:3]).strip()
            if part and part not in seen:
                parts.append(part)
                seen.add(part)
        query = " ".join(parts)
        # Use a local top_k — never mutate self.top_k (RAGRetriever may be shared
        # across concurrent async tasks and mutation would cause a race condition).
        effective_top_k = min(self.top_k * len(parts), self.top_k + 6)
        model = self._get_model()
        q_emb = model.encode([query], normalize_embeddings=True).tolist()
        results = self._get_collection().query(
            query_embeddings=q_emb,
            n_results=effective_top_k,
            include=["documents"]
        )
        return results["documents"][0] if results["documents"] else []

    def retrieve_with_scores(self, query: str) -> list[dict]:
        """Return chunks with cosine similarity scores for display."""
        model = self._get_model()
        q_emb = model.encode([query], normalize_embeddings=True).tolist()
        results = self._get_collection().query(
            query_embeddings=q_emb,
            n_results=self.top_k,
            include=["documents", "distances"],
        )
        docs = results["documents"][0] if results["documents"] else []
        # ChromaDB returns cosine *distance* (0=identical, 2=opposite). Convert to similarity.
        dists = results["distances"][0] if results.get("distances") else [None] * len(docs)
        return [
            {"chunk": i + 1, "text": doc, "similarity": round(1 - d / 2, 4) if d is not None else None}
            for i, (doc, d) in enumerate(zip(docs, dists))
        ]

    def test_retrieval(self, query: str) -> list[dict]:
        return self.retrieve_with_scores(query)
