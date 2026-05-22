.PHONY: setup run test update clean distclean

setup:
	@echo "Installing uv..."
	@curl -LsSf https://astral.sh/uv/install.sh | sh 2>/dev/null || echo "uv already installed"
	@echo "Installing dependencies..."
	PATH="$$HOME/.local/bin:$$PATH" uv sync --extra dev
	@if [ ! -f .env ]; then cp .env.example .env; echo "Created .env — add your API keys before running"; fi
	@echo "\nSetup complete. Run 'make run' to start."

run:
	uv run streamlit run nrchd/app.py

test:
	uv run pytest tests/ -v

update:
	uv sync --upgrade --extra dev

clean:
	rm -rf outputs/*.csv outputs/*.json __pycache__ .streamlit/cache
	@echo "Cleaned outputs and caches. Knowledge bases preserved."

distclean: clean
	@echo "WARNING: This will permanently delete all ingested knowledge bases."
	@echo "Press Ctrl+C within 5 seconds to abort..."
	@sleep 5
	rm -rf knowledge_bases/*
	@echo "Knowledge bases deleted."
