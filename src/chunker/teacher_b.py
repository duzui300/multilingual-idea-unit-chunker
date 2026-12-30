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

from .prompts import (
    ALT_MARKER_L1,
    ALT_MARKER_L2,
    prompt_sha256,
    prompt_sha256_v4,
    render_prompt,
    render_prompt_v4,
)
from .schema import append_jsonl, read_jsonl, write_jsonl
from .server import detect_language
from .validator import parse_marked, validate_bilingual_record, validate_record

PROMPT_VERSIONS: tuple[str, ...] = ("v1", "v4")
OPTIONAL_METADATA_KEYS: tuple[str, ...] = ("slice", "lang_pair", "source", "domain", "title")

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


def _resolve_lang(record: dict[str, Any]) -> str:
    raw_lang = (record.get("lang") or "").strip().lower()
    if not raw_lang or raw_lang == "auto":
        return detect_language(record["text"])
    return raw_lang


def _resolve_doc_id(record: dict[str, Any]) -> str:
    return str(record.get("doc_id") or record["id"])


def _prompt_for_record(
    record: dict[str, Any],
    *,
    lang: str,
    prompt_version: str,
) -> tuple[str, str, str, bool]:
    text = record["text"]
    if prompt_version == "v1":
        sys_p, usr_p = render_prompt(lang, text)
        return sys_p, usr_p, prompt_sha256(lang), False
    if prompt_version == "v4":
        slice_name = record.get("slice")
        use_alt = "|" in text
        sys_p, usr_p = render_prompt_v4(
            lang,
            text,
            slice_name=slice_name,
            use_alt_delimiters=use_alt,
        )
        p_hash = prompt_sha256_v4(
            lang,
            slice_name=slice_name,
            use_alt_delimiters=use_alt,
        )
        return sys_p, usr_p, p_hash, use_alt
    raise ValueError(f"unsupported prompt_version {prompt_version!r}; expected one of {PROMPT_VERSIONS}")


def annotate_record(
    record: dict[str, Any],
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    timeout: float = 90.0,
    prompt_version: str = "v1",
) -> dict[str, Any]:
    lang = _resolve_lang(record)
    doc_id = _resolve_doc_id(record)
    text = record["text"]
    slice_name = record.get("slice")
    system_prompt, user_prompt, p_hash, use_alt = _prompt_for_record(
        record,
        lang=lang,
        prompt_version=prompt_version,
    )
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
    is_bilingual = ("\n" in text) and (slice_name == "bilingual" or prompt_version == "v4")

    marker_hint = (
        f"`{ALT_MARKER_L1}` and `{ALT_MARKER_L2}` (keeping every literal `|` untouched)"
        if use_alt
        else "`|` and `||`"
    )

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
        parsed = parse_marked(text, raw_output, use_alt_delimiters=use_alt)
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
                            f"character or whitespace, output ONLY the marked text with {marker_hint}, "
                            "and do not wrap it in markdown fences or commentary."
                        ),
                    },
                ]
                continue
            break

        parse_err = None
        if is_bilingual:
            val = validate_bilingual_record(text, parsed.breaks, detect_lang=detect_language)
        else:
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
                        f"Fix those boundary errors using {marker_hint} while keeping the input "
                        "text 100% verbatim and outputting ONLY the marked text."
                    ),
                },
            ]

    trace: dict[str, Any] = {
        "id": record["id"],
        "doc_id": doc_id,
        "lang": lang,
        "text": text,
        "breaks": breaks,
        "model": model,
        "prompt_version": prompt_version,
        "prompt_sha256": p_hash,
        "use_alt_delimiters": use_alt,
        "ok": ok,
        "attempts": attempts,
        "parse_error": parse_err,
        "validation_failures": val_failures,
        "validation_warnings": val_warnings,
        "usage": _sum_usage(usages),
        "raw_output": raw_output,
    }
    for key in OPTIONAL_METADATA_KEYS:
        if key in record:
            trace[key] = record[key]
    return trace


def _to_canonical(trace: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": trace["id"],
        "doc_id": _resolve_doc_id(trace),
        "lang": trace["lang"],
    }
    for key in OPTIONAL_METADATA_KEYS:
        if key in trace:
            out[key] = trace[key]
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
    prompt_version: str = "v1",
) -> dict[str, Any]:
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unsupported prompt_version {prompt_version!r}; expected one of {PROMPT_VERSIONS}")

    inputs = read_jsonl(input_path)
    completed = _load_completed_raw(raw_output_path)
    pending = [r for r in inputs if r["id"] not in completed]
    selected = pending[:max_requests] if max_requests > 0 else pending

    langs_in_batch = sorted({_resolve_lang(r) for r in selected})
    if prompt_version == "v4":
        hashes_by_lang = {lang: prompt_sha256_v4(lang) for lang in langs_in_batch}
    else:
        hashes_by_lang = {lang: prompt_sha256(lang) for lang in langs_in_batch}

    plan = {
        "dry_run": not execute,
        "base_url": base_url,
        "model": model,
        "prompt_version": prompt_version,
        "input_total": len(inputs),
        "already_completed": len(completed),
        "pending_total": len(pending),
        "selected_for_run": len(selected),
        "concurrency": concurrency,
        "prompt_sha256_by_lang": hashes_by_lang,
    }
    if not execute:
        return plan

    preflight_check(base_url=base_url, model=model, api_key=api_key)

    write_lock = threading.Lock()
    stats_by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"ok": 0, "fail": 0})
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _worker(rec: dict[str, Any]) -> dict[str, Any]:
        return annotate_record(
            rec,
            base_url=base_url,
            model=model,
            api_key=api_key,
            prompt_version=prompt_version,
        )

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        future_map = {pool.submit(_worker, rec): rec for rec in selected}
        for future in as_completed(future_map):
            rec = future_map[future]
            try:
                trace = future.result()
            except Exception as exc:
                resolved_lang = _resolve_lang(rec)
                p_hash = (
                    prompt_sha256_v4(resolved_lang, slice_name=rec.get("slice"), use_alt_delimiters="|" in rec["text"])
                    if prompt_version == "v4"
                    else prompt_sha256(resolved_lang)
                )
                trace = {
                    "id": rec["id"],
                    "doc_id": _resolve_doc_id(rec),
                    "lang": resolved_lang,
                    "text": rec["text"],
                    "breaks": [],
                    "model": model,
                    "prompt_version": prompt_version,
                    "prompt_sha256": p_hash,
                    "use_alt_delimiters": (prompt_version == "v4") and ("|" in rec["text"]),
                    "ok": False,
                    "attempts": 1,
                    "parse_error": "REQUEST_ERROR",
                    "validation_failures": [str(exc)],
                    "validation_warnings": [],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "raw_output": "",
                }
                for key in OPTIONAL_METADATA_KEYS:
                    if key in rec:
                        trace[key] = rec[key]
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
    parser.add_argument(
        "--prompt-version",
        choices=PROMPT_VERSIONS,
        default="v1",
        help="Prompt schema version ('v1' legacy or 'v4' Phase 4 mixed/modern prose)",
    )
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
        prompt_version=args.prompt_version,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
