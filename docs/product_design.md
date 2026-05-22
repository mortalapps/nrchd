# nrchd — Product Design

## What it is

A local-first, generic LLM enrichment pipeline for any CSV file.
Not tied to any specific use case — user defines the task, the tool handles the infrastructure.

> "Give me any CSV, tell me what you want to know or generate per row,
>  and I'll run it through an LLM at scale and give you back an enriched CSV."

---

## Core Layers (3 complementary engines)

### 1. Sentence Transformers — understand & clean (free, local, fast)
- Semantic deduplication (adjustable threshold)
- Clustering (auto or user-defined N)
- Outlier detection
- Cross-file similarity (two CSVs)
- Semantic search within file
- Post-LLM semantic validation (check output hasn't drifted from input)
- Models: all-MiniLM-L6-v2 (installed), all-mpnet-base-v2, nomic-embed-text (Ollama), OpenAI/Cohere embeddings (API)

### 2. RAG — ground responses in your knowledge (local, free)
- User provides files/folder as knowledge base (PDF, TXT, MD, DOCX, CSV)
- Documents chunked (fixed / paragraph / sentence), embedded, stored in ChromaDB
- Per-row: relevant chunks retrieved and injected into LLM prompt as {context}
- Index persisted on disk — rebuilt only when KB changes
- Multiple named knowledge bases — switch per task
- Test retrieval on sample rows before full run

### 3. LLM Enrichment — reason, validate, generate (API or local)
- Any CSV column(s) → prompt template → structured output
- Fully configurable: user writes the prompt, defines output schema
- Batch processing: 100 rows per API call
- Parallel calls with rate limiting
- Supported backends: Claude API, OpenAI, Groq, Ollama (local)
- Resumable: skips already-processed rows on re-run
- Retry with exponential backoff on failures

---

## Use Cases (not exhaustive)

| Input CSV | Knowledge Base | Task | Output |
|-----------|---------------|------|--------|
| Question bank | Textbook / lecture notes | Validate answers | answer_correct, explanation_correct, hint |
| Product reviews | Product specs / known issues | Analyse sentiment | sentiment, main_issue, suggested_response |
| Support tickets | Company policy docs | Categorise & reply | category, priority, draft_reply |
| Legal clauses | Regulation PDFs | Flag risk | risk_flag, plain_english, severity |
| Research abstracts | Domain taxonomy | Tag topics | tags, novelty_score, one_liner |
| Employee surveys | HR policy docs | Categorise | theme, policy_reference, action |
| Job descriptions | Skills ontology | Enrich | skills[], seniority, remote_flag |

---

## Full Pipeline Flow

```
CSV rows
    ↓
[1. Sentence Transformers] — optional pre-processing
    Dedup → cluster → filter → outlier removal
    ↓
Cleaned, structured row subset
    ↓
[2. RAG retrieval] — optional, per task
    Query built from row columns → top-K chunks from KB
    ↓
Row + grounded context
    ↓
[3. LLM]
    Prompt = template + row data + {context}
    ↓
Structured output validated against schema
    ↓
[4. Semantic validation] — optional post-processing
    Check LLM output vs original for semantic drift
    ↓
Enriched CSV output
```

---

## Key Abstractions

### Column Mapping
User maps CSV columns to roles (question, option_a, answer, etc.)
Auto-detected via fuzzy match on column names — user confirms or overrides.

### Prompt Template
Free-text with `{column_name}` placeholders. Example:
```
Use this reference material:
{context}

Evaluate this question:
Question: {question_text}
Option A: {option_a}
...
Correct answer: {correct_option}

Return JSON with: answer_correct (bool), explanation_correct (bool),
tightened_answer (string), hint (string)
```

### Output Schema
User defines expected output fields:
- field name, type (bool / string / int / float), description
- System validates and coerces LLM response against schema
- Flags mismatches rather than silently failing

### Task Templates
Saved task definitions (prompt + schema + column mapping hints).
Shipped with built-ins, user can create and save their own.
Stored as JSON files in `/templates/`.

---

## UI Design (Streamlit)

### Layout
```
┌─────────────────────────────────────────────────────┐
│  SIDEBAR — always visible                           │
│  Model: [Claude ▼] [OpenAI ▼] [Groq ▼] [Ollama ▼] │
│  API Key / Ollama URL                               │
│  Batch: 100   Parallel: 10   Per min: 10            │
│  Retries: 3                                         │
└─────────────────────────────────────────────────────┘

TABS:
[ 1. Data ] [ 2. Analyse ] [ 3. Knowledge ] [ 4. Task ] [ 5. Run ] [ 6. Results ]
```

### Tab 1 — Data
- Drag-and-drop CSV upload
- Auto-preview with column types
- Column role mapping (dropdowns, auto-detected)
- Optional row filter (run only on subset matching a condition)
- Preview first 5 rows after mapping

### Tab 2 — Analyse (Sentence Transformers)
- Select text column to embed
- Select embedding model
- Feature checkboxes: dedup, cluster, outlier detection, cross-file similarity
- Threshold sliders, cluster count
- Runs locally — no API, fast
- Output feeds into Tab 4 (run LLM only on filtered subset)

### Tab 3 — Knowledge Base (RAG)
- Upload files or select folder
- Chunking settings (size, overlap, strategy)
- Build Index button with progress
- Retrieval settings: query columns, top-K chunks, min similarity
- Test retrieval on sample row (shows chunks retrieved + similarity scores)
- Multiple named KBs — switch per task

### Tab 4 — Task
- Prompt template editor with {column} autocomplete
- Output schema builder (add fields dynamically)
- "Test on 3 rows" — mini batch, shows raw response + parsed output side by side
- Save / load task templates
- Expandable advanced: edit system prompt, temperature, response format

### Tab 5 — Run
```
Overall:  ████████████░░░  62% (62/97 batches)   ETA: ~4 min

┌──────┬──────────┬─────────┬──────────┬──────────┐
│Batch │  Status  │ Records │ Pass (%) │ Time (s) │
├──────┼──────────┼─────────┼──────────┼──────────┤
│  1   │    ✓     │   100   │  99.0%   │   8.2s   │
│  2   │    ✓     │   100   │  98.0%   │   9.1s   │
│  3   │    ✗     │   100   │    —     │  failed  │
│  4   │    ⟳     │   100   │    —     │  running │
└──────┴──────────┴─────────┴──────────┴──────────┘

[ Pause ]  [ Stop & Save Partial ]
```
- Checkpoint after every batch — crash-safe
- Failed batches logged to `.failed.json` for re-run

### Tab 6 — Results
- Summary stats (processed, pass rate, failed batches)
- Interactive table preview — filterable by any output field
- Download: full CSV / failed rows / flagged rows only
- Semantic search within results

### First-run experience (no config)
```
⚠ No API key found.
Add ANTHROPIC_API_KEY to your .env file, or use Ollama (no key needed).
[How to set up]
```

---

## LLM Backends

| Backend | Key needed | Quality | Speed |
|---------|-----------|---------|-------|
| Claude Haiku | Yes (Anthropic) | Very good | Fast |
| Claude Sonnet | Yes (Anthropic) | Excellent | Medium |
| GPT-4o-mini | Yes (OpenAI) | Good | Fast |
| Groq (Llama 3.1 70B) | Yes (free tier) | Good | Very fast |
| Ollama (local) | No | Varies by model | Depends on hardware |

## Embedding Backends

| Model | Runs on | Speed | Quality |
|-------|---------|-------|---------|
| all-MiniLM-L6-v2 | Local | Fast | Good |
| all-mpnet-base-v2 | Local | Medium | Better |
| nomic-embed-text | Ollama | Fast | Good |
| text-embedding-3-small | OpenAI API | Fast | Very good |

---

## Error Handling

- Retry up to 3x with exponential backoff on API errors
- Failed batches written to `.failed.json` — re-runnable independently
- Schema mismatch: flag row, write blank values, continue
- Response parser: handles JSON, markdown-wrapped JSON, trailing commentary
- Partial results saved after every batch — crash-safe
