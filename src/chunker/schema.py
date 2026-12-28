from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any

SUPPORTED_LANGS: tuple[str, ...] = ("en", "es", "fr", "ja", "ko", "de", "zh", "it", "pt")
SPACED_LANGS: frozenset[str] = frozenset({"en", "es", "fr", "de", "it", "pt", "ko"})
UNSPACED_LANGS: frozenset[str] = frozenset({"ja", "zh"})


@dataclass(frozen=True, slots=True)
class Break:
    char_idx: int
    level: int

    def to_dict(self) -> dict[str, int]:
        return {"char_idx": self.char_idx, "level": self.level}


def _unpack_break(item: Break | dict[str, Any]) -> tuple[int, int]:
    if isinstance(item, Break):
        return item.char_idx, item.level
    return item["char_idx"], item["level"]


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def write_jsonl(path: str | os.PathLike[str], records: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def append_jsonl(path: str | os.PathLike[str], record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def iter_chunks(
    text: str,
    breaks: Sequence[Break | dict[str, Any]],
) -> list[tuple[int, int, str, int]]:
    n = len(text)
    if n == 0:
        return []
    ordered = sorted((_unpack_break(b) for b in breaks), key=lambda x: x[0])
    spans: list[tuple[int, int, str, int]] = []
    seg_start = 0
    for idx, level in ordered:
        s, e = seg_start, idx
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            spans.append((s, e, text[s:e], level))
        seg_start = idx
    s, e = seg_start, n
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if s < e:
        spans.append((s, e, text[s:e], 0))
    return spans


def _utf16_offset_table(text: str) -> list[int]:
    offsets = [0] * (len(text) + 1)
    acc = 0
    for i, ch in enumerate(text):
        cp = ord(ch)
        if 0xD800 <= cp <= 0xDFFF:
            raise ValueError(f"lone surrogate U+{cp:04X} at char index {i}")
        acc += 2 if cp > 0xFFFF else 1
        offsets[i + 1] = acc
    return offsets


def to_utf16_spans(
    text: str,
    breaks: Sequence[Break | dict[str, Any]],
) -> list[dict[str, Any]]:
    offsets = _utf16_offset_table(text)
    result: list[dict[str, Any]] = []
    for start, end, chunk_text, end_level in iter_chunks(text, breaks):
        result.append(
            {
                "start": start,
                "end": end,
                "start_utf16": offsets[start],
                "end_utf16": offsets[end],
                "text": chunk_text,
                "end_level": end_level,
            }
        )
    return result


def breaks_to_marked(text: str, breaks: Sequence[Break | dict[str, Any]]) -> str:
    if not breaks:
        return text
    ordered = sorted((_unpack_break(b) for b in breaks), key=lambda x: x[0])
    parts: list[str] = []
    cursor = 0
    for idx, level in ordered:
        parts.append(text[cursor:idx])
        parts.append("||" if level == 2 else "|")
        cursor = idx
    parts.append(text[cursor:])
    return "".join(parts)
