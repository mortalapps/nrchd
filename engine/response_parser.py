"""Robust LLM response parser — handles markdown fences and trailing commentary."""

import json
import re
from typing import Any


def _find_array_end(text: str, start: int) -> int:
    """
    Find the index of the ] that closes the [ at `start`, respecting nesting
    and string literals. Returns -1 if no matching ] is found.
    """
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
    return -1


def parse_json_response(text: str) -> list[dict[str, Any]]:
    """
    Extract the first complete JSON array from LLM output.
    - Strips markdown code fences.
    - Finds the first '[' and its matching ']' using a proper bracket scanner
      (not a backwards scan, which can pick up trailing commentary arrays).
    - Falls back to full-text parse for clean responses.
    """
    text = text.strip()

    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Fast path: clean JSON
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass

    # Find first '[' then walk forward to its matching ']'
    start = text.find("[")
    if start == -1:
        raise ValueError("No JSON array found in LLM response")

    end = _find_array_end(text, start)
    if end == -1:
        raise ValueError("Unmatched '[' in LLM response — truncated output?")

    try:
        result = json.loads(text[start : end + 1])
        if isinstance(result, list):
            return result
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON array found but could not be parsed: {e}") from e

    raise ValueError("Could not extract JSON array from LLM response")


def validate_row(row: dict[str, Any], schema: dict[str, str]) -> dict[str, Any]:
    """
    Coerce row values to declared types.
    schema: {"field_name": "bool" | "string" | "int" | "float"}
    On coercion failure, stores None and records the field in _nrchd_coerce_errors
    so callers can distinguish validation failures from intentional nulls.
    """
    coerced: dict[str, Any] = {}
    errors: list[str] = []

    for field, dtype in schema.items():
        val = row.get(field)
        try:
            if dtype == "bool":
                if isinstance(val, bool):
                    coerced[field] = val
                elif isinstance(val, str):
                    coerced[field] = val.strip().lower() in ("true", "1", "yes")
                elif val is None:
                    coerced[field] = None
                else:
                    coerced[field] = bool(val)
            elif dtype == "int":
                if val is None:
                    coerced[field] = None
                else:
                    # Handle "1.5" → 1 gracefully before int() raises
                    coerced[field] = int(float(val))
            elif dtype == "float":
                coerced[field] = float(val) if val is not None else None
            else:
                coerced[field] = str(val) if val is not None else ""
        except (ValueError, TypeError):
            coerced[field] = None
            errors.append(field)

    if errors:
        coerced["_nrchd_coerce_errors"] = ",".join(errors)

    return coerced
