"""Path helpers — resolves asset vs user-data directories."""

import os
from pathlib import Path


def assets_dir() -> Path:
    """Read-only assets bundled with the package (templates, samples, HELP.md)."""
    env = os.getenv("NRCHD_ASSETS")
    if env:
        return Path(env)
    # Dev: engine/ sits in project root; nrchd/ is a sibling
    return Path(__file__).parent.parent / "nrchd"


def data_dir() -> Path:
    """User data directory — always the current working directory."""
    return Path.cwd()
