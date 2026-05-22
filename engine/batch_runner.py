"""Async batch runner — parallel calls with rate limiting, resumability, crash safety."""

import asyncio
import json
import threading
from pathlib import Path
from typing import Callable

import pandas as pd

from engine.llm_clients import LLMClient
from engine.rate_limiter import SlidingWindowRateLimiter
from engine.response_parser import parse_json_response, validate_row


def _build_prompt(template: str, rows: list[dict], context_chunks: list[str] | None = None) -> str:
    rows_text = json.dumps(rows, ensure_ascii=False, indent=2)
    context_text = "\n\n".join(context_chunks) if context_chunks else ""
    return template.replace("{rows}", rows_text).replace("{context}", context_text)


def _get_processed_ids(output_path: Path, id_column: str) -> set:
    if not output_path.exists():
        return set()
    try:
        df = pd.read_csv(output_path)
        # Exclude failed rows so they are retried on re-run
        if "_nrchd_failed" in df.columns:
            df = df[~df["_nrchd_failed"].astype(str).str.lower().eq("true")]
        # Drop NaN ids — astype(str) would convert them all to "nan", making every
        # NaN-id row look "already processed" and permanently skip them on re-run.
        ids = df[id_column].dropna().astype(str)
        return set(ids.tolist())
    except Exception:
        return set()


def _append_atomic(batch_df: pd.DataFrame, output_path: Path) -> None:
    """Append batch to output CSV atomically: write combined to .tmp then rename."""
    tmp = output_path.with_suffix(".writing.tmp")
    if output_path.exists():
        existing = pd.read_csv(output_path)
        combined = pd.concat([existing, batch_df], ignore_index=True)
    else:
        combined = batch_df
    combined.to_csv(tmp, index=False)
    tmp.replace(output_path)  # atomic rename on POSIX


async def run_batch(
    df: pd.DataFrame,
    id_column: str,
    prompt_template: str,
    output_schema: dict[str, str],
    output_path: Path,
    client: LLMClient,
    system_prompt: str = "",
    batch_size: int = 100,
    max_concurrent: int = 10,
    max_calls_per_minute: int = 10,
    call_timeout: int = 120,
    temperature: float = 0.0,
    rag_retriever=None,
    stop_event: threading.Event | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """
    Process df rows through LLM in batches.
    - Each task carries its own rows so results are never misaligned.
    - Each completed batch is written atomically (write-to-temp + rename).
    - Failed rows get _nrchd_failed=True and are retried on re-run.
    - Checks stop_event before each batch; exits cleanly when set.
    """
    processed_ids = _get_processed_ids(output_path, id_column)
    remaining = df[~df[id_column].astype(str).isin(processed_ids)].copy()

    failed_path = output_path.with_suffix(".failed.json")
    failed_batches: list[dict] = []
    result_cols = list(output_schema.keys())

    total = len(remaining)
    done = 0

    limiter = SlidingWindowRateLimiter(max_calls=max_calls_per_minute, window_seconds=60.0)
    semaphore = asyncio.Semaphore(max_concurrent)

    batch_list = [
        remaining.iloc[i : i + batch_size].copy()
        for i in range(0, len(remaining), batch_size)
    ]

    async def process_one_batch(batch_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process one batch; returns it with result columns added.
        Each batch carries its own rows so order is guaranteed regardless
        of as_completed() delivery order.
        """
        rows = batch_df.to_dict(orient="records")
        context_chunks = None
        if rag_retriever:
            context_chunks = await rag_retriever.retrieve_for_batch(rows)

        prompt = _build_prompt(prompt_template, rows, context_chunks)
        per_row_failed: list[bool] = [False] * len(rows)
        validated: list[dict] = [{} for _ in rows]
        batch_error: str | None = None

        for attempt in range(3):
            try:
                async with semaphore:
                    await limiter.acquire()
                    raw = await asyncio.wait_for(
                        client.complete(prompt, system=system_prompt, temperature=temperature),
                        timeout=call_timeout,
                    )
                parsed = parse_json_response(raw)
                validated = [validate_row(r, output_schema) for r in parsed]
                while len(validated) < len(rows):
                    validated.append({})
                per_row_failed = [False] * len(rows)
                batch_error = None
                break
            except Exception as e:
                batch_error = str(e)
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)

        # If batch-level calls all failed, fall back to one row at a time
        if batch_error is not None and len(rows) > 1:
            for i, row in enumerate(rows):
                single_prompt = _build_prompt(prompt_template, [row], context_chunks)
                for attempt in range(2):
                    try:
                        async with semaphore:
                            await limiter.acquire()
                            raw = await asyncio.wait_for(
                                client.complete(single_prompt, system=system_prompt, temperature=temperature),
                                timeout=call_timeout,
                            )
                        parsed = parse_json_response(raw)
                        validated[i] = validate_row(parsed[0] if parsed else {}, output_schema)
                        per_row_failed[i] = False
                        batch_error = None
                        break
                    except Exception as e:
                        if attempt == 1:
                            per_row_failed[i] = True
                            failed_batches.append({"rows": [row], "error": str(e)})
                        else:
                            await asyncio.sleep(1)
        elif batch_error is not None:
            per_row_failed = [True] * len(rows)
            failed_batches.append({"rows": rows, "error": batch_error})

        result_df = batch_df.copy()
        for col in result_cols:
            result_df[col] = [r.get(col) for r in validated[: len(rows)]]
        result_df["_nrchd_failed"] = per_row_failed
        return result_df

    tasks = [process_one_batch(b) for b in batch_list]

    completed = 0
    for coro in asyncio.as_completed(tasks):
        if stop_event and stop_event.is_set():
            if progress_callback:
                progress_callback(done, total, "Stopped by user — partial results saved.")
            break

        enriched_batch = await coro
        completed += 1
        done = min(done + len(enriched_batch), total)
        _append_atomic(enriched_batch, output_path)

        if progress_callback:
            n_failed = int(enriched_batch["_nrchd_failed"].sum())
            msg = f"Batch {completed}/{len(batch_list)} complete"
            if n_failed:
                msg += f" — {n_failed} row(s) failed (will retry on re-run)"
            progress_callback(done, total, msg)

    if failed_batches:
        with open(failed_path, "w") as f:
            json.dump(failed_batches, f, indent=2)

    if output_path.exists():
        return pd.read_csv(output_path)
    return remaining
