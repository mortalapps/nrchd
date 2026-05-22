# nrchd — GitHub Distribution Plan

## Distribution approach: GitHub repo + uv

Target: any developer clones the repo and runs in under 5 minutes.
No packaging, no installer, no binary — just git clone + one command.

---

## User journey

```bash
git clone https://github.com/<user>/nrchd
cd nrchd
make setup        # creates venv, installs deps, copies .env.example → .env
# Edit .env — add API key(s)
make run          # opens browser at localhost:8501
```

Alternative (Docker):
```bash
docker compose up
# opens browser at localhost:8501
```

Updating:
```bash
make update       # git pull + uv sync
```

---

## Dependency management: uv

- Written in Rust, 10–100x faster than pip
- Handles venv creation automatically
- `uv.lock` lockfile = exact same versions for every user
- CPU-only PyTorch configured in pyproject.toml (~200MB vs 2GB GPU build)
- Fallback `requirements.txt` kept for pip users

Install uv (one-time, any OS):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Key files

### .env.example (committed — never .env itself)
```bash
# Copy to .env and fill in your values
# cp .env.example .env

ANTHROPIC_API_KEY=
OPENAI_API_KEY=
GROQ_API_KEY=
OLLAMA_BASE_URL=http://localhost:11434

DEFAULT_BATCH_SIZE=100
DEFAULT_MAX_CONCURRENT=10
DEFAULT_MAX_PER_MINUTE=10
```

### Makefile
```makefile
setup:
    cp -n .env.example .env || true
    uv sync

run:
    uv run streamlit run app.py

run-docker:
    docker compose up

update:
    git pull && uv sync

clean:
    rm -rf .venv knowledge_bases/ outputs/
```

### pyproject.toml (key bits)
```toml
[project]
requires-python = ">=3.10"
dependencies = [
    "streamlit>=1.32",
    "anthropic>=0.25",
    "sentence-transformers>=2.7",
    "chromadb>=0.4",
    "torch>=2.2",
    "httpx>=0.27",
    "pandas>=2.0",
    "python-dotenv>=1.0",
    "pymupdf>=1.24",
    "python-docx>=1.1",
    "faiss-cpu>=1.8",
    "groq>=0.5",
]

[tool.uv.sources]
torch = { index = "pytorch-cpu" }   # forces CPU-only — saves ~1.8GB

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
```

### .gitignore (critical entries)
```
.env
.venv/
knowledge_bases/
outputs/
__pycache__/
*.pyc
.DS_Store
*.db
*.chroma
```

---

## README structure

1. One-line description
2. Screenshot / GIF of UI (most important for GitHub discoverability)
3. Features list (bullet points)
4. Prerequisites (Python 3.10+, uv, optional Ollama)
5. Setup — 4 lines, copy-pasteable
6. Docker alternative
7. Built-in templates overview
8. How to add your own template
9. Supported models table
10. Contributing

---

## GitHub repo hygiene

### Releases + tags
- Tag each stable version: v0.1.0, v0.2.0
- Users can pin to a tag: `git checkout v0.1.0`
- GitHub Releases page with changelog per version

### GitHub Actions (lightweight CI)
- Trigger: push to main, PRs
- Steps: uv sync → import check → optional: run on sample CSV
- Does NOT need full test suite initially — just catches broken deps

### Topics (for discoverability)
llm, csv, streamlit, rag, sentence-transformers, ollama, anthropic, data-enrichment, local-ai

### Issue template
```markdown
**OS:** macOS / Linux / Windows
**Python version:**
**uv version:**
**Model being used:**
**Error message:**
**Steps to reproduce:**
```

### CONTRIBUTING.md
- How to add a new LLM client (implement the Protocol)
- How to add a new built-in template (JSON format)
- How to add a new semantic feature
- How to add a new document ingester

---

## Future packaging (when ready to go beyond GitHub)

| Target audience | Approach |
|----------------|---------|
| Developers | GitHub + uv (current plan) |
| Technical Mac users | Homebrew tap |
| Non-technical Mac users | Tauri + bundled Python backend → .dmg |
| Enterprise / IT-managed | Docker image on private registry |

Tauri path when ready:
- Streamlit → FastAPI + React/Vue (for proper native feel in Tauri webview)
- GitHub Actions build pipeline for universal binary (Intel + Apple Silicon)
- Apple Developer account for code signing ($99/yr)
- Auto-updater built into Tauri

Not needed now — get the product working first.
