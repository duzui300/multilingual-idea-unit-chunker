from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

import httpx
from openai import APIStatusError, APITimeoutError, APIConnectionError, OpenAI

from .prompts import prompt_sha256, render_prompt
from .schema import append_jsonl, read_jsonl, write_jsonl
from .validator import parse_marked, validate_record

DEFAULT_BASE_URL = os.environ.get("TEACHER_B_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_MODEL = os.environ.get("TEACHER_B_MODEL", "deepseek-chat")


def _build_client(base_url: str, api_key: str | None, timeout: float) -> OpenAI:
    root = base_url.rstrip("/")
    v1_url = root if root.endswith("/v1") else f"{root}/v1"
    return OpenAI(
        base_url=v1_url,
        api_key=api_key or "local",
        http_client=httpx.Client(trust_env=False, timeout=timeout),
    )


def preflight_check(
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> list[str]:
    client = _build_client(base_url, api_key, timeout)
    try:
        models = client.models.list()
        model_ids = [m.id for m in models.data]
    finally:
        client.close()
    if model not in model_ids:
        raise RuntimeError(f"model {model!r} not found at {base_url}; available: {model_ids[:20]}")
    return model_ids


def call_chat_completion(
    messages: list[dict[str, str]],
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    timeout: float = 90.0,
    max_retries: int = 4,
    include_reasoning_off: bool = True,
) -> tuple[str, dict[str, Any], bool]:
    """Return (content, usage_dict, reasoning_param_accepted)."""
    use_reasoning = include_reasoning_off
    attempt = 0
    client = _build_client(base_url, api_key, timeout)
    try:
        while True:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.0,
            }
            if use_reasoning:
                kwargs["reasoning_effort"] = "none"
            try:
                resp = client.chat.completions.create(**kwargs)
                content = (resp.choices[0].message.content or "") if resp.choices else ""
                usage = {
                    "prompt_tokens": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(resp.usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(resp.usage, "total_tokens", 0) or 0),
                } if resp.usage else {}
                return content, usage, use_reasoning
            except APIStatusError as exc:
                code = exc.status_code
                if use_reasoning and code in (400, 422):
                    print(
                        f"[teacher_b] gateway rejected reasoning_effort parameter (HTTP {code}): {str(exc)[:300]}",
                        file=sys.stderr,
                    )
                    use_reasoning = False
                    continue
                if code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    delay = (1.5 * (2**attempt)) + random.uniform(0.0, 0.5)
                    time.sleep(delay)
                    attempt += 1
                    continue
                raise RuntimeError(f"HTTP {code} from {base_url}: {str(exc)[:400]}") from exc
            except (APITimeoutError, APIConnectionError, OSError) as exc:
                if attempt < max_retries:
                    delay = (1.5 * (2**attempt)) + random.uniform(0.0, 0.5)
                    time.sleep(delay)
                    attempt += 1
                    continue
                raise RuntimeError(f"request failed for {base_url}: {exc}") from exc
    finally:
        client.close()


def _load_completed_raw(raw_path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not raw_path.exists():
        return completed
    with raw_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                print(f"[teacher_b] ignoring truncated raw line {line_no} in {raw_path}", file=sys.stderr)
                continue
            if rec.get("ok") and "id" in rec:
                completed[rec["id"]] = rec
    return completed


def _sum_usage(usages: list[dict[str, Any]]) -> dict[str, int]:
    total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for u in usages:
        total["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
        total["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)
        total["total_tokens"] += int(u.get("total_tokens", 0) or 0)
    return total


def annotate_record(
    record: dict[str, Any],
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    lang = record["lang"]
    text = record["text"]
    system_prompt, user_prompt = render_prompt(lang, text)
    p_hash = prompt_sha256(lang)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    usages: list[dict[str, Any]] = []
    raw_output = ""
    parse_err: str | None = None
    val_failures: list[str] = []
    val_warnings: list[str] = []
    breaks: list[dict[str, int]] = []
    attempts = 0
    ok = False
    reasoning_accepted = True

    for attempt in range(1, 3):
        attempts = attempt
        raw_output, usage, reasoning_accepted = call_chat_completion(
            messages,
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            include_reasoning_off=reasoning_accepted,
        )
        usages.append(usage)
        parsed = parse_marked(text, raw_output)
        if not parsed.ok:
            parse_err = parsed.error
            val_failures = []
            val_warnings = []
            if attempt == 1:
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw_output},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed validation with error `{parsed.error}` "
                            f"({parsed.detail}). Copy the input text VERBATIM without altering any "
                            "character or whitespace, output ONLY the marked text with `|` and `||`, "
                            "and do not wrap it in markdown fences or commentary."
                        ),
                    },
                ]
                continue
            break

        parse_err = None
        val = validate_record(text, parsed.breaks, lang)
        val_failures = list(val.failures)
        val_warnings = list(val.warnings)
        if val.ok:
            ok = True
            breaks = parsed.breaks
            break

        if attempt == 1:
            messages = [
                *messages,
                {"role": "assistant", "content": raw_output},
                {
                    "role": "user",
                    "content": (
                        f"Your previous output failed chunk validation: {', '.join(val.failures)}. "
                        "Fix those boundary errors while keeping the input text 100% verbatim and "
                        "outputting ONLY the marked text."
                    ),
                },
            ]

    trace: dict[str, Any] = {
        "id": record["id"],
        "doc_id": record["doc_id"],
        "lang": lang,
        "text": text,
        "breaks": breaks,
        "model": model,
        "prompt_sha256": p_hash,
        "ok": ok,
        "attempts": attempts,
        "parse_error": parse_err,
        "validation_failures": val_failures,
        "validation_warnings": val_warnings,
        "usage": _sum_usage(usages),
        "raw_output": raw_output,
    }
    if "source" in record:
        trace["source"] = record["source"]
    if "domain" in record:
        trace["domain"] = record["domain"]
    return trace


def _to_canonical(trace: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": trace["id"],
        "doc_id": trace["doc_id"],
        "lang": trace["lang"],
    }
    if "source" in trace:
        out["source"] = trace["source"]
    if "domain" in trace:
        out["domain"] = trace["domain"]
    out["text"] = trace["text"]
    out["breaks"] = trace["breaks"]
    return out


def run_batch(
    *,
    input_path: Path,
    output_path: Path,
    raw_output_path: Path,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    max_requests: int = 25,
    concurrency: int = 8,
    execute: bool = False,
) -> dict[str, Any]:
    inputs = read_jsonl(input_path)
    completed = _load_completed_raw(raw_output_path)
    pending = [r for r in inputs if r["id"] not in completed]
    selected = pending[:max_requests] if max_requests > 0 else pending

    langs_in_batch = sorted({r["lang"] for r in selected})
    plan = {
        "dry_run": not execute,
        "base_url": base_url,
        "model": model,
        "input_total": len(inputs),
        "already_completed": len(completed),
        "pending_total": len(pending),
        "selected_for_run": len(selected),
        "concurrency": concurrency,
        "prompt_sha256_by_lang": {lang: prompt_sha256(lang) for lang in langs_in_batch},
    }
    if not execute:
        return plan

    preflight_check(base_url=base_url, model=model, api_key=api_key)

    write_lock = threading.Lock()
    stats_by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"ok": 0, "fail": 0})
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _worker(rec: dict[str, Any]) -> dict[str, Any]:
        return annotate_record(rec, base_url=base_url, model=model, api_key=api_key)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        future_map = {pool.submit(_worker, rec): rec for rec in selected}
        for future in as_completed(future_map):
            rec = future_map[future]
            try:
                trace = future.result()
            except Exception as exc:
                trace = {
                    "id": rec["id"],
                    "doc_id": rec["doc_id"],
                    "lang": rec["lang"],
                    "text": rec["text"],
                    "breaks": [],
                    "model": model,
                    "prompt_sha256": prompt_sha256(rec["lang"]),
                    "ok": False,
                    "attempts": 1,
                    "parse_error": "REQUEST_ERROR",
                    "validation_failures": [str(exc)],
                    "validation_warnings": [],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "raw_output": "",
                }
            with write_lock:
                append_jsonl(raw_output_path, trace)
                if trace["ok"]:
                    completed[trace["id"]] = trace
                    stats_by_lang[trace["lang"]]["ok"] += 1
                else:
                    stats_by_lang[trace["lang"]]["fail"] += 1
                for k in total_usage:
                    total_usage[k] += int(trace["usage"].get(k, 0))

    canonical_records = [_to_canonical(completed[r["id"]]) for r in inputs if r["id"] in completed]
    write_jsonl(output_path, canonical_records)

    return {
        **plan,
        "written_canonical": len(canonical_records),
        "usage": total_usage,
        "by_lang": dict(sorted(stats_by_lang.items())),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Teacher B annotation runner (stdlib-only)")
    parser.add_argument("--input", required=True, type=Path, help="Input raw JSONL path")
    parser.add_argument("--output", required=True, type=Path, help="Canonical valid output JSONL path")
    parser.add_argument("--raw-output", type=Path, default=None, help="Append-only raw trace JSONL path")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Teacher B model identifier")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional bearer key")
    parser.add_argument("--max-requests", type=int, default=25, help="Max requests to send in this run")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent worker count")
    parser.add_argument("--dry-run", action="store_true", help="Explicitly force dry-run mode (default)")
    parser.add_argument("--execute", action="store_true", help="Actually send requests to the gateway")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    execute = bool(args.execute and not args.dry_run)
    raw_output = args.raw_output or args.output.with_suffix(".raw.jsonl")
    summary = run_batch(
        input_path=args.input,
        output_path=args.output,
        raw_output_path=raw_output,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_requests=args.max_requests,
        concurrency=args.concurrency,
        execute=execute,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
