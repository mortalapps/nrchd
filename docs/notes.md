# nrchd — Notes & Decisions Log

## Origin
Built out of a question bank validation workflow (AI/ML MCQ exam prep).
Generalised into a reusable tool after realising the infrastructure
(batching, rate limiting, parallel calls, resumability) was task-agnostic.

## Key decisions made

### Framework: Streamlit
- Python-only, no frontend knowledge needed
- Handles file upload, live progress, sidebar natively
- Runs locally with `streamlit run app.py`
- Limitation: layout less flexible than React — acceptable for now
- If packaging as native .app later: migrate to FastAPI + React inside Tauri

### Dependency management: uv (not pip/poetry/conda)
- Fastest Python package manager (Rust-based)
- Handles venv + deps in one tool
- CPU-only PyTorch via index override — critical (saves 1.8GB)
- Lockfile ensures reproducibility across machines

### LLM response parsing strategy
- LLM output is never fully predictable — always extract JSON defensively
- Strip markdown fences, scan backwards for valid JSON array boundary
- Handles trailing commentary (seen in practice with claude -p output)
- On parse failure: flag row, write blanks, log to .failed.json, continue

### Semantic deduplication threshold learnings (from actual use)
- 0.99: only cosmetic differences
- 0.98: same question, minor rewording — remove
- 0.97: very close rewording — remove
- 0.95: clearly similar but subtly different angle — borderline
- 0.93 and below: genuinely different questions on same topic — keep

### Rate limiting approach: sliding window (not token bucket)
- Token bucket refills continuously — can burst at window boundaries
- Sliding window tracks actual timestamps — no burst possible
- Max 10 calls per 60s = at most 10 in any rolling 60-second window

### Resumability: append mode + ID tracking
- After each batch, append results to output CSV immediately
- On re-run, read output CSV, collect processed IDs, skip them
- Simple, crash-safe, no separate state file needed

### RAG vector store: ChromaDB (preferred over FAISS)
- ChromaDB: persistent, named collections, metadata support, no server needed
- FAISS: faster for very large corpora, but no persistence out of the box
- ChromaDB is the right default for this use case (moderate-size KBs)

### CPU-only PyTorch rationale
- Most users don't have NVIDIA GPU
- sentence-transformers on CPU is fast enough for this use case
- GPU PyTorch is 2GB+ download, CPU is ~200MB
- Apple Silicon (M1/M2/M3) uses MPS not CUDA anyway

## Open questions / future decisions

- Should the output schema support array types (e.g. tags: string[])?
  → Probably yes, store as semicolon-separated in CSV
  
- Should clustering use UMAP for visualisation?
  → UMAP is a heavy dep, make it optional (lazy import with install prompt)

- Should we support streaming LLM responses for the test-3-rows mode?
  → Nice to have — user sees output forming in real time
  
- Groq free tier rate limits?
  → 30 req/min on free tier for Llama 3.1 70B — adjust default rate limiter

- Should templates be stored in the repo or in user's home dir?
  → Repo for built-ins, ~/.nrchd/templates/ for user-created ones

## Inspirations / comparable tools
- LM Studio: local model management, native app feel
- AnythingLLM: RAG for documents, local-first
- Argilla / Label Studio: data labelling + LLM annotation
- Humanloop / PromptLayer: prompt management and evaluation
- This tool sits between all of them but focused on CSV-in, CSV-out

## First use case: AI/ML Question Bank Validation

### Files processed
- qb12_addon_with_flags.csv (9,674 rows, 12 sub_areas)
- qb12_update_latest_29-04_deduped.csv (9,066 rows after 0.95 semantic dedup)

### Semantic dedup passes on question bank
- Pass 1 (>= 0.98): 202 removed → 9,472 rows
- Pass 2 (>= 0.95 on deduped): 406 removed → 9,066 rows
- Total removed: 608 (6.3%)
- Validation: 0 column mismatches, 0 data loss

### LLM evaluation findings
- Batch 1 (rows 1–100): 100/100 correct
- Batch 2 (rows 101–200): 99/100 answers, 99/100 explanations
  - Q139 flagged: explanation claims "L stands for Norm" — wrong, L comes from Lebesgue spaces
- Random 50-sample (full file): 50/50 correct
- Random 20-sample (deduped file): 20/20 correct

### Length bias analysis (question bank specific)
- 82.7% of correct answers are strictly longest option — strong bias
- Decided NOT to split into usual/assisted pools
- Rationale: learning app, not exam — bias doesn't matter for self-study
- Full 9,066 pool used as-is
