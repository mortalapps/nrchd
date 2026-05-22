"""nrchd CLI entry point — sets up working directory and launches Streamlit."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    pkg = Path(__file__).parent
    os.environ["NRCHD_ASSETS"] = str(pkg)

    # Create user-data directories in cwd
    Path("outputs").mkdir(exist_ok=True)
    Path("knowledge_bases").mkdir(exist_ok=True)

    # Seed .env from template if none exists
    env_src = pkg / ".env.example"
    if not Path(".env").exists() and env_src.exists():
        shutil.copy(env_src, ".env")
        print("Created .env — add your API keys then re-run `nrchd`.")

    app = str(pkg / "app.py")
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", app]))
