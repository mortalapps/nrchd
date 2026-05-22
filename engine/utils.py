"""Shared utility functions with no heavy dependencies."""

from pathlib import Path


def sanitize_output_name(raw: str) -> str | None:
    """Strip directory components and enforce .csv extension. Returns None if invalid."""
    name = Path(raw).name  # strips any ../../ traversal
    if not name:
        return None
    if not name.endswith(".csv"):
        name = name + ".csv"
    return name
