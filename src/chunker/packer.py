from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import random
from typing import Any

from .schema import SPACED_LANGS

DROPPABLE_COMMAS_SPACED: frozenset[str] = frozenset({","})
DROPPABLE_COMMAS_UNSPACED: frozenset[str] = frozenset({"，", "、"})


def split_by_doc_id(
    records: Sequence[dict[str, Any]],
    *,
    train_ratio: float = 0.85,
    val_ratio: float = 0.075,
    test_ratio: float = 0.075,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0:
        raise ValueError("split ratios must sum to a positive number")

    # Group strictly by doc_id first so a doc_id can never leak across splits.
    docs_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        docs_by_id[rec["doc_id"]].append(rec)

    doc_ids_by_lang: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(docs_by_id):
        primary_lang = docs_by_id[doc_id][0]["lang"]
        doc_ids_by_lang[primary_lang].append(doc_id)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for lang in sorted(doc_ids_by_lang):
        doc_ids = list(doc_ids_by_lang[lang])
        rng.shuffle(doc_ids)
        n = len(doc_ids)
        if n == 1:
            n_val, n_test = 0, 0
        elif n == 2:
            n_val = 1 if val_ratio > 0 else 0
            n_test = 1 if (n_val == 0 and test_ratio > 0) else 0
        else:
            n_val = max(1, round(n * (val_ratio / total_ratio))) if val_ratio > 0 else 0
            n_test = max(1, round(n * (test_ratio / total_ratio))) if test_ratio > 0 else 0
            while n_val + n_test >= n:
                if n_test >= n_val and n_test > 0:
                    n_test -= 1
                elif n_val > 0:
                    n_val -= 1
                else:
                    break
        n_train = n - n_val - n_test

        assigned = (
            ("train", doc_ids[:n_train]),
            ("val", doc_ids[n_train : n_train + n_val]),
            ("test", doc_ids[n_train + n_val :]),
        )
        for split_name, bucket in assigned:
            for doc_id in bucket:
                splits[split_name].extend(docs_by_id[doc_id])

    return splits


def _merge_group(group: Sequence[dict[str, Any]], pack_index: int) -> dict[str, Any]:
    if len(group) == 1:
        item = dict(group[0])
        item["breaks"] = [dict(b) for b in group[0]["breaks"]]
        item.setdefault("source_ids", [group[0]["id"]])
        return item

    lang = group[0]["lang"]
    doc_id = group[0]["doc_id"]
    sep = " " if lang in SPACED_LANGS else ""

    acc_text = group[0]["text"]
    acc_breaks: list[dict[str, int]] = [dict(b) for b in group[0]["breaks"]]
    source_ids = [group[0]["id"]]

    for item in group[1:]:
        join_char_idx = len(acc_text)
        acc_breaks.append({"char_idx": join_char_idx, "level": 2})
        offset = join_char_idx + len(sep)
        for b in item["breaks"]:
            acc_breaks.append({"char_idx": b["char_idx"] + offset, "level": b["level"]})
        acc_text = acc_text + sep + item["text"]
        source_ids.append(item["id"])

    merged: dict[str, Any] = {
        "id": f"{doc_id}__pack_{pack_index}",
        "doc_id": doc_id,
        "lang": lang,
        "text": acc_text,
        "breaks": acc_breaks,
        "source_ids": source_ids,
    }
    if "source" in group[0]:
        merged["source"] = group[0]["source"]
    return merged


def pack_records(
    records: Sequence[dict[str, Any]],
    *,
    max_chars: int = 900,
    min_items: int = 1,
    max_items: int = 6,
    seed: int = 42,
    single_item_prob: float = 0.15,
) -> list[dict[str, Any]]:
    if max_items < min_items or min_items < 1:
        raise ValueError("require 1 <= min_items <= max_items")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    order_keys: list[tuple[str, str]] = []
    for rec in records:
        key = (rec["lang"], rec["doc_id"])
        if key not in grouped:
            order_keys.append(key)
        grouped[key].append(rec)

    rng = random.Random(seed)
    packed: list[dict[str, Any]] = []
    pack_counter = 0

    for key in order_keys:
        lang, _ = key
        sep_len = 1 if lang in SPACED_LANGS else 0
        items = grouped[key]
        i = 0
        n = len(items)
        while i < n:
            if min_items == 1 and rng.random() < single_item_prob:
                target_count = 1
            else:
                target_count = rng.randint(min_items, max_items)

            chunk = [items[i]]
            cur_len = len(items[i]["text"])
            i += 1
            while i < n and len(chunk) < target_count:
                next_len = len(items[i]["text"])
                if cur_len + sep_len + next_len > max_chars:
                    break
                chunk.append(items[i])
                cur_len += sep_len + next_len
                i += 1

            packed.append(_merge_group(chunk, pack_counter))
            pack_counter += 1

    return packed


def _droppable_comma_positions(text: str, lang: str) -> list[int]:
    targets = DROPPABLE_COMMAS_SPACED if lang in SPACED_LANGS else DROPPABLE_COMMAS_UNSPACED
    positions: list[int] = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch not in targets:
            continue
        # Never drop a numeric thousands separator like 1,000
        if ch == "," and i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit():
            continue
        positions.append(i)
    return positions


def drop_commas_record(
    record: dict[str, Any],
    *,
    drop_prob: float = 0.5,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    local_rng = rng if rng is not None else random.Random(42)
    text = record["text"]
    lang = record["lang"]
    candidates = _droppable_comma_positions(text, lang)
    if not candidates:
        return {**record, "breaks": [dict(b) for b in record["breaks"]]}

    removed_set = {pos for pos in candidates if local_rng.random() < drop_prob}
    if not removed_set:
        removed_set.add(local_rng.choice(candidates))

    # Map every old index k in [0..len(text)] to its shifted index after removals.
    new_chars: list[str] = []
    index_map = [0] * (len(text) + 1)
    shift = 0
    for i, ch in enumerate(text):
        index_map[i] = i - shift
        if i in removed_set:
            shift += 1
        else:
            new_chars.append(ch)
    index_map[len(text)] = len(text) - shift
    new_text = "".join(new_chars)

    new_breaks: list[dict[str, int]] = []
    seen_idx: set[int] = set()
    for b in record["breaks"]:
        mapped = index_map[b["char_idx"]]
        while mapped > 0 and new_text[mapped - 1].isspace():
            mapped -= 1
        if 0 < mapped < len(new_text) and mapped not in seen_idx:
            seen_idx.add(mapped)
            new_breaks.append({"char_idx": mapped, "level": b["level"]})

    out = dict(record)
    out["text"] = new_text
    out["breaks"] = new_breaks
    out["augmented"] = "comma_drop"
    return out


def augment_comma_drop(
    records: Sequence[dict[str, Any]],
    *,
    split_name: str,
    record_prob: float = 0.12,
    comma_drop_prob: float = 0.5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if split_name != "train":
        return [{**r, "breaks": [dict(b) for b in r["breaks"]]} for r in records]

    rng = random.Random(seed)
    result: list[dict[str, Any]] = []
    for rec in records:
        if rng.random() < record_prob and _droppable_comma_positions(rec["text"], rec["lang"]):
            result.append(drop_commas_record(rec, drop_prob=comma_drop_prob, rng=rng))
        else:
            result.append({**rec, "breaks": [dict(b) for b in rec["breaks"]]})
    return result
