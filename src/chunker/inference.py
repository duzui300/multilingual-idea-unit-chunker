from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, NamedTuple
import unicodedata

from .schema import (
    SUPPORTED_LANGS,
    UNSPACED_LANGS,
    Break,
    iter_chunks,
    to_utf16_spans,
)
from .validator import (
    AMBIGUOUS_QUOTES,
    CLAUSE_END_PUNCT,
    CLOSING_PUNCT,
    DASH_SEPARATORS,
    JA_BOUND_PARTICLES,
    JA_CLAUSE_LEAD_BREAKS,
    KO_BOUND_PARTICLES,
    LANG_RULES,
    UNAMBIGUOUS_OPENING_PUNCT,
    ZH_BOUND_PARTICLES,
    ZH_CONTENT_WORD_PREFIXES,
    LangRule,
    _is_closing_quote_at,
    _is_punct_only,
    _is_sentence_terminal,
    _is_stranded_opening_punct,
    _starts_with_ko_bound_particle_unit,
    _strip_edge_punct,
    is_cjk_or_kana_char,
    is_cjk_punct,
    is_hangul_char,
    is_kana_char,
    is_latin_word_char,
    is_valid_local_boundary,
)

GRANULARITIES: frozenset[str] = frozenset({"short", "standard", "long"})
_INLINE_LIST_MARKER_RE = re.compile(r"^\(\d{1,2}\)$")
_LEADING_LIST_MARKER_RE = re.compile(r"^\(\d{1,2}\)(?:\s|$)")


@dataclass(frozen=True, slots=True)
class GranularityProfile:
    min_len: float
    target_len: float
    max_len: float
    base_split_cost: float
    reward_p1: float
    reward_p2: float
    under_weight: float
    over_weight: float
    hard_over_weight: float
    mid_weight: float = 0.08
    dangling_func_penalty: float = 0.85
    low_prob_threshold: float = 0.15
    low_prob_penalty: float = 1.25


DP_PROFILES: dict[str, dict[str, GranularityProfile]] = {
    "spaced": {
        "short": GranularityProfile(
            min_len=2.5,
            target_len=4.5,
            max_len=6.0,
            base_split_cost=0.28,
            reward_p1=1.20,
            reward_p2=1.80,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
        "standard": GranularityProfile(
            min_len=4.5,
            target_len=7.5,
            max_len=10.0,
            base_split_cost=0.98,
            reward_p1=1.00,
            reward_p2=2.10,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
        "long": GranularityProfile(
            min_len=8.0,
            target_len=14.0,
            max_len=18.0,
            base_split_cost=1.45,
            reward_p1=0.65,
            reward_p2=2.10,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
    },
    "ko": {
        "short": GranularityProfile(
            min_len=2.0,
            target_len=3.5,
            max_len=5.0,
            base_split_cost=0.28,
            reward_p1=1.20,
            reward_p2=1.80,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
        "standard": GranularityProfile(
            min_len=3.5,
            target_len=5.5,
            max_len=8.0,
            base_split_cost=0.98,
            reward_p1=1.00,
            reward_p2=2.10,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
        "long": GranularityProfile(
            min_len=6.0,
            target_len=10.0,
            max_len=13.0,
            base_split_cost=1.45,
            reward_p1=0.65,
            reward_p2=2.10,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
    },
    "unspaced": {
        "short": GranularityProfile(
            min_len=5.0,
            target_len=9.0,
            max_len=13.0,
            base_split_cost=0.28,
            reward_p1=1.20,
            reward_p2=1.80,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
        "standard": GranularityProfile(
            min_len=8.0,
            target_len=14.0,
            max_len=19.0,
            base_split_cost=0.98,
            reward_p1=1.00,
            reward_p2=2.10,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
        "long": GranularityProfile(
            min_len=15.0,
            target_len=26.0,
            max_len=32.0,
            base_split_cost=1.45,
            reward_p1=0.65,
            reward_p2=2.10,
            under_weight=6.0,
            over_weight=3.5,
            hard_over_weight=10.0,
        ),
    },
}


@dataclass(frozen=True, slots=True)
class _DpCandidate:
    char_idx: int
    p1: float
    p2: float
    is_sentence_end: bool
    is_dangling_func: bool
    is_mid_katakana: bool = False
    is_list_item_start: bool = False
    is_dash_boundary: bool = False


class WindowSpec(NamedTuple):
    win_start: int
    win_end: int
    trust_start: int
    trust_end: int


@dataclass(frozen=True, slots=True)
class WindowPrediction:
    breaks: Sequence[Break | dict[str, Any]]
    trust_char_start: int | None = None
    trust_char_end: int | None = None


def _unpack_break(item: Break | dict[str, Any]) -> tuple[int, int]:
    if isinstance(item, Break):
        return item.char_idx, item.level
    return int(item["char_idx"]), int(item["level"])


def _trimmed_span(text: str, start: int, end: int) -> tuple[int, int]:
    n = len(text)
    ts = max(0, min(start, n))
    te = max(ts, min(end, n))
    while ts < te and text[ts].isspace():
        ts += 1
    while te > ts and text[te - 1].isspace():
        te -= 1
    return ts, te


def _is_special_token(
    offset: tuple[int, int],
    idx: int,
    special_tokens_mask: Sequence[int] | None,
) -> bool:
    if special_tokens_mask is not None and special_tokens_mask[idx]:
        return True
    return offset[0] == 0 and offset[1] == 0


def align_char_breaks_to_tokens(
    text: str,
    offsets: Sequence[tuple[int, int]],
    breaks: Sequence[Break | dict[str, Any]],
    *,
    special_tokens_mask: Sequence[int] | None = None,
    straddle_policy: str = "label",
) -> list[int]:
    if special_tokens_mask is not None and len(special_tokens_mask) != len(offsets):
        raise ValueError("special_tokens_mask length must match offsets length")
    if straddle_policy not in ("label", "ignore"):
        raise ValueError(f"unsupported straddle_policy: {straddle_policy!r}")

    labels: list[int] = []
    # Trimmed spans strip SentencePiece/Gemma leading spaces so char_idx maps to the
    # previous word's final subword rather than the following space-prefixed token.
    trimmed_tokens: list[tuple[int, int, int]] = []
    for tok_idx, (s, e) in enumerate(offsets):
        if _is_special_token((s, e), tok_idx, special_tokens_mask):
            labels.append(-100)
            continue
        labels.append(0)
        ts, te = _trimmed_span(text, s, e)
        if ts < te:
            trimmed_tokens.append((tok_idx, ts, te))

    if not trimmed_tokens or not breaks:
        return labels

    text_len = len(text)
    exact_levels: dict[int, int] = {}
    straddle_levels: dict[int, int] = {}
    for raw_b in breaks:
        char_idx, level = _unpack_break(raw_b)
        if level not in (1, 2):
            raise ValueError(f"break level must be 1 or 2, got {level}")
        c = min(char_idx, text_len)
        while c > 0 and text[c - 1].isspace():
            c -= 1
        if c <= 0:
            continue

        # Choosing the last matching token places the boundary on the final subword
        # (and on the final byte token when UTF-8 byte fallback emits duplicate offsets).
        exact_tok: int | None = None
        straddle_tok: int | None = None
        for tok_idx, ts, te in trimmed_tokens:
            if te == c:
                exact_tok = tok_idx
            elif ts < c < te:
                straddle_tok = tok_idx

        if exact_tok is not None:
            exact_levels[exact_tok] = max(exact_levels.get(exact_tok, 0), level)
        elif straddle_tok is not None:
            straddle_levels[straddle_tok] = max(straddle_levels.get(straddle_tok, 0), level)

    if straddle_policy == "ignore":
        # Mask straddle-only tokens without erasing valid exact supervision on collision tokens.
        for tok_idx in straddle_levels:
            if tok_idx not in exact_levels:
                labels[tok_idx] = -100
    else:
        for tok_idx, level in straddle_levels.items():
            labels[tok_idx] = max(labels[tok_idx], level)

    for tok_idx, level in exact_levels.items():
        labels[tok_idx] = max(labels[tok_idx], level)

    return labels


def compute_windows(
    num_tokens: int,
    window: int = 512,
    stride: int = 256,
    margin: int = 64,
) -> list[WindowSpec]:
    if num_tokens <= 0:
        return []
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")

    if num_tokens <= window:
        return [WindowSpec(0, num_tokens, 0, num_tokens)]

    if 2 * margin >= window:
        raise ValueError(f"2 * margin ({2 * margin}) must be < window ({window})")
    if stride > window - 2 * margin:
        raise ValueError(
            f"stride ({stride}) exceeds window - 2 * margin ({window - 2 * margin}); "
            "adjacent windows would not overlap enough to honor margin"
        )

    raw_windows: list[tuple[int, int]] = []
    pos = 0
    while True:
        end = min(pos + window, num_tokens)
        start = max(0, end - window)
        if not raw_windows or raw_windows[-1] != (start, end):
            raw_windows.append((start, end))
        if end >= num_tokens:
            break
        pos += stride

    specs: list[WindowSpec] = []
    n_win = len(raw_windows)
    for i, (win_start, win_end) in enumerate(raw_windows):
        if i == 0:
            trust_start = 0
        else:
            prev_end = raw_windows[i - 1][1]
            trust_start = (win_start + prev_end) // 2

        if i == n_win - 1:
            trust_end = num_tokens
        else:
            next_start = raw_windows[i + 1][0]
            trust_end = (next_start + win_end) // 2

        specs.append(WindowSpec(win_start, win_end, trust_start, trust_end))

    return specs


def stitch_window_labels(
    num_tokens: int,
    windows: Sequence[WindowSpec | tuple[int, int, int, int]],
    window_labels: Sequence[Sequence[int]],
) -> list[int]:
    if len(windows) != len(window_labels):
        raise ValueError("windows and window_labels must have the same length")
    stitched = [0] * num_tokens
    for win, labels in zip(windows, window_labels):
        win_start, win_end, trust_start, trust_end = win
        expected_len = win_end - win_start
        if len(labels) != expected_len:
            raise ValueError(
                f"window [{win_start}, {win_end}) expected {expected_len} labels, got {len(labels)}"
            )
        local_start = trust_start - win_start
        local_end = trust_end - win_start
        stitched[trust_start:trust_end] = list(labels[local_start:local_end])
    return stitched


def stitch_window_probs(
    num_tokens: int,
    windows: Sequence[WindowSpec | tuple[int, int, int, int]],
    window_probs: Sequence[Sequence[tuple[float, float, float]]],
) -> list[tuple[float, float, float]]:
    if len(windows) != len(window_probs):
        raise ValueError("windows and window_probs must have the same length")
    stitched: list[tuple[float, float, float]] = [(1.0, 0.0, 0.0)] * num_tokens
    for win, probs in zip(windows, window_probs):
        win_start, win_end, trust_start, trust_end = win
        expected_len = win_end - win_start
        if len(probs) != expected_len:
            raise ValueError(
                f"window [{win_start}, {win_end}) expected {expected_len} probs, got {len(probs)}"
            )
        local_start = trust_start - win_start
        local_end = trust_end - win_start
        stitched[trust_start:trust_end] = [
            (float(p[0]), float(p[1]), float(p[2]))
            for p in probs[local_start:local_end]
        ]
    return stitched


def _advance_past_closing_punct(text: str, idx: int) -> int:
    n = len(text)
    cur = idx
    while cur < n:
        ch = text[cur]
        if ch in CLOSING_PUNCT:
            cur += 1
        elif _is_closing_quote_at(text, cur):
            cur += 1
        else:
            break
    return cur


def _rewind_fused_opening_punct(text: str, ts: int, te: int) -> int:
    """Rewind a token end that lands after fused opening punctuation back to internal closing punct."""
    idx = te
    if not _is_stranded_opening_punct(text, idx):
        return idx
    k = idx
    while k > ts and (text[k - 1].isspace() or _is_stranded_opening_punct(text, k)):
        k -= 1
    if k > ts and (
        text[k - 1] in CLOSING_PUNCT
        or _is_closing_quote_at(text, k - 1)
        or text[k - 1] in DASH_SEPARATORS
    ):
        return k
    return idx


def _latin_rule_for(lang: str) -> LangRule:
    return LANG_RULES[lang] if lang not in ("zh", "ja", "ko") else LANG_RULES["en"]


def _has_nearby_kana(text: str, pos: int) -> bool:
    lo = max(0, pos - 8)
    hi = min(len(text), pos + 8)
    for ch in text[lo:hi]:
        if is_kana_char(ch):
            return True
    return False


def _has_newline_boundary(text: str, idx: int) -> bool:
    text_len = len(text)
    if idx <= 0 or idx >= text_len:
        return False
    next_pos = idx
    has_nl = False
    while next_pos < text_len and text[next_pos].isspace():
        if text[next_pos] == "\n":
            has_nl = True
        next_pos += 1
    return has_nl and next_pos < text_len


def decode_token_predictions_to_breaks(
    text: str,
    offsets: Sequence[tuple[int, int]],
    labels: Sequence[int],
    lang: str,
    *,
    special_tokens_mask: Sequence[int] | None = None,
) -> list[dict[str, int]]:
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"unsupported lang: {lang}")
    if len(offsets) != len(labels):
        raise ValueError("offsets and labels must have the same length")
    if special_tokens_mask is not None and len(special_tokens_mask) != len(offsets):
        raise ValueError("special_tokens_mask length must match offsets length")

    text_len = len(text)
    if text_len == 0:
        return []

    by_char_idx: dict[int, int] = {}

    for tok_idx, (offset, label) in enumerate(zip(offsets, labels)):
        if label not in (1, 2):
            continue
        if _is_special_token(offset, tok_idx, special_tokens_mask):
            continue

        ts, te = _trimmed_span(text, offset[0], offset[1])
        if ts >= te:
            continue

        idx = _rewind_fused_opening_punct(text, ts, te)
        # Snap past any closing punctuation directly following this token (or after spaces).
        next_non_space = idx
        while next_non_space < text_len and text[next_non_space].isspace():
            next_non_space += 1

        if idx < text_len and (text[idx] in CLOSING_PUNCT or _is_closing_quote_at(text, idx)):
            idx = _advance_past_closing_punct(text, idx)
        elif next_non_space < text_len and text[next_non_space] in CLOSING_PUNCT:
            idx = _advance_past_closing_punct(text, next_non_space)

        while idx > 0 and text[idx - 1].isspace():
            idx -= 1

        if idx <= 0 or idx >= text_len:
            continue

        if not is_valid_local_boundary(text, idx):
            continue

        if _is_stranded_opening_punct(text, idx):
            continue

        prev_level = by_char_idx.get(idx, 0)
        if label > prev_level:
            by_char_idx[idx] = int(label)

    items = [
        [idx, 2 if (by_char_idx[idx] == 1 and _is_sentence_terminal(text, idx)) else by_char_idx[idx]]
        for idx in sorted(by_char_idx)
    ]
    return _apply_argmax_post_guards(text, items, lang)


def _apply_argmax_post_guards(
    text: str,
    items: list[list[int]],
    lang: str,
) -> list[dict[str, int]]:
    text_len = len(text)
    if not items or text_len == 0:
        return []

    latin_rule = _latin_rule_for(lang)

    while items:
        boundaries = [0, *(x[0] for x in items), text_len]
        num_chunks = len(boundaries) - 1
        drop_idx: int | None = None
        prev_stripped = ""

        for seg_i in range(num_chunks):
            seg_start = boundaries[seg_i]
            stripped = text[seg_start : boundaries[seg_i + 1]].strip()
            is_final = seg_i == num_chunks - 1

            if not stripped or _is_punct_only(stripped):
                if seg_i == 0:
                    drop_idx = 0
                elif is_final:
                    drop_idx = seg_i - 1
                elif items[seg_i - 1][1] > items[seg_i][1]:
                    drop_idx = seg_i
                else:
                    drop_idx = seg_i - 1
                break

            words = stripped.split()
            if len(words) == 1 and _INLINE_LIST_MARKER_RE.match(words[0]):
                drop_idx = seg_i if not is_final else seg_i - 1
                break
            if not is_final and _INLINE_LIST_MARKER_RE.match(words[-1]):
                drop_idx = seg_i
                break

            if len(words) == 1:
                clean_raw = _strip_edge_punct(words[0])
                if clean_raw in KO_BOUND_PARTICLES:
                    drop_idx = seg_i - 1 if seg_i > 0 else 0
                    break
                if clean_raw.lower() in latin_rule.orphan_stopwords:
                    if seg_i == 0:
                        drop_idx = 0
                    elif is_final:
                        drop_idx = seg_i - 1
                    elif items[seg_i][1] > items[seg_i - 1][1]:
                        drop_idx = seg_i - 1
                    else:
                        drop_idx = seg_i
                    break

            if not is_final and stripped[-1] not in CLAUSE_END_PUNCT:
                trailing_word = _preceding_word(stripped, len(stripped))
                if trailing_word and _strip_edge_punct(trailing_word).lower() in latin_rule.dangling_articles:
                    drop_idx = seg_i
                    break

            if seg_i > 0:
                first_ch = stripped[0]
                prev_last = prev_stripped[-1] if prev_stripped else ""
                if (
                    (len(stripped) == 1 and first_ch in JA_BOUND_PARTICLES)
                    or first_ch == "を"
                    or (
                        first_ch in JA_BOUND_PARTICLES
                        and prev_last not in JA_CLAUSE_LEAD_BREAKS
                        and prev_last not in JA_BOUND_PARTICLES
                    )
                ):
                    drop_idx = seg_i - 1
                    break
                if (
                    lang != "ja"
                    and first_ch in ZH_BOUND_PARTICLES
                    and not _has_nearby_kana(text, seg_start)
                    and (
                        len(stripped) == 1
                        or not stripped.startswith(ZH_CONTENT_WORD_PREFIXES)
                    )
                ):
                    drop_idx = seg_i - 1
                    break

            prev_stripped = stripped

        if drop_idx is None:
            break
        items.pop(drop_idx)

    return [{"char_idx": idx, "level": lvl} for idx, lvl in items]


def _dp_profile_for(lang: str, granularity: str) -> GranularityProfile:
    if granularity not in GRANULARITIES:
        raise ValueError(
            f"unsupported granularity: {granularity!r}; expected one of {sorted(GRANULARITIES)}"
        )
    if lang in UNSPACED_LANGS:
        group = "unspaced"
    elif lang == "ko":
        group = "ko"
    else:
        group = "spaced"
    return DP_PROFILES[group][granularity]


def _snap_token_end_to_candidate(
    text: str,
    te: int,
    *,
    ts: int | None = None,
) -> int | None:
    text_len = len(text)
    idx = _rewind_fused_opening_punct(text, ts, te) if ts is not None else te
    next_non_space = idx
    while next_non_space < text_len and text[next_non_space].isspace():
        next_non_space += 1

    if idx < text_len and (text[idx] in CLOSING_PUNCT or _is_closing_quote_at(text, idx)):
        idx = _advance_past_closing_punct(text, idx)
    elif next_non_space < text_len and text[next_non_space] in CLOSING_PUNCT:
        idx = _advance_past_closing_punct(text, next_non_space)

    while idx > 0 and text[idx - 1].isspace():
        idx -= 1

    if idx <= 0 or idx >= text_len:
        return None

    check_next = idx
    while check_next < text_len and text[check_next].isspace():
        check_next += 1
    if check_next < text_len and text[check_next] in CLOSING_PUNCT:
        return None

    if not is_valid_local_boundary(text, idx):
        return None

    if _is_stranded_opening_punct(text, idx):
        return None

    return idx


def _preceding_word(text: str, idx: int) -> str:
    end = idx
    while end > 0 and (text[end - 1].isspace() or text[end - 1] in DASH_SEPARATORS):
        end -= 1
    start = end
    while (
        start > 0
        and not text[start - 1].isspace()
        and text[start - 1] not in DASH_SEPARATORS
        and not is_cjk_or_kana_char(text[start - 1])
        and not is_cjk_punct(text[start - 1])
    ):
        start -= 1
    return text[start:end]


def _is_dash_boundary(text: str, idx: int) -> bool:
    n = len(text)
    next_pos = idx
    while next_pos < n and text[next_pos].isspace():
        next_pos += 1

    if idx > 0 and text[idx - 1] in DASH_SEPARATORS:
        prev_non_space = idx - 2
        while prev_non_space >= 0 and text[prev_non_space].isspace():
            prev_non_space -= 1
        if (
            prev_non_space >= 0
            and text[prev_non_space].isdigit()
            and next_pos < n
            and text[next_pos].isdigit()
        ):
            return False
        return True

    if next_pos < n and text[next_pos] in DASH_SEPARATORS:
        after_dash = next_pos + 1
        while after_dash < n and text[after_dash].isspace():
            after_dash += 1
        if (
            idx > 0
            and text[idx - 1].isdigit()
            and after_dash < n
            and text[after_dash].isdigit()
        ):
            return False
        return True

    return False


def _is_dp_sentence_end(text: str, idx: int) -> bool:
    if not _is_sentence_terminal(text, idx):
        return False
    return is_valid_local_boundary(text, idx)


def _inspect_dp_candidate(text: str, idx: int, lang: str) -> tuple[bool, bool, bool]:
    """Returns (is_legal, is_dangling_function_word, is_list_item_start)."""
    text_len = len(text)
    if idx <= 0 or idx >= text_len:
        return False, False, False

    next_pos = idx
    while next_pos < text_len and text[next_pos].isspace():
        next_pos += 1
    if next_pos >= text_len:
        return False, False, False

    prev_word = _preceding_word(text, idx)
    if _INLINE_LIST_MARKER_RE.match(prev_word):
        return False, False, False
    is_list_item_start = bool(_LEADING_LIST_MARKER_RE.match(text[next_pos:]))

    is_dangling_func = False
    if prev_word and text[idx - 1] not in CLAUSE_END_PUNCT:
        rule = _latin_rule_for(lang)
        last_word = _strip_edge_punct(prev_word).lower()
        if last_word in rule.dangling_articles:
            return False, False, False
        if last_word in rule.orphan_stopwords:
            is_dangling_func = True

    first_ch = text[next_pos]
    if first_ch == "を":
        return False, False, False
    if first_ch in JA_BOUND_PARTICLES:
        prev_char = text[idx - 1]
        if prev_char not in JA_CLAUSE_LEAD_BREAKS and prev_char not in JA_BOUND_PARTICLES:
            return False, False, False

    if lang != "ja" and first_ch in ZH_BOUND_PARTICLES and not _has_nearby_kana(text, next_pos):
        tail = text[next_pos : min(text_len, next_pos + 4)]
        if not tail.startswith(ZH_CONTENT_WORD_PREFIXES):
            return False, False, False

    return True, is_dangling_func, is_list_item_start


def _is_legal_dp_chunk(
    text: str,
    start: int,
    end: int,
    lang: str,
    *,
    is_whole_segment: bool,
) -> bool:
    stripped = text[start:end].strip()
    if not stripped:
        return False
    if is_whole_segment:
        return True
    if _is_punct_only(stripped):
        return False

    words = stripped.split()
    if len(words) == 1:
        w0 = words[0]
        if _INLINE_LIST_MARKER_RE.match(w0):
            return False
        clean_raw = _strip_edge_punct(w0)
        if clean_raw in KO_BOUND_PARTICLES:
            return False
        if clean_raw.lower() in _latin_rule_for(lang).orphan_stopwords:
            return False

    if start > 0 and len(stripped) == 1:
        if stripped[0] in JA_BOUND_PARTICLES:
            return False
        if lang != "ja" and stripped[0] in ZH_BOUND_PARTICLES and not _has_nearby_kana(text, start):
            return False

    return True


def _precedes_spaced_word(text: str, i: int) -> bool:
    n = len(text)
    k = i
    while k < n:
        ch = text[k]
        if (
            ch.isspace()
            or ch in DASH_SEPARATORS
            or is_cjk_or_kana_char(ch)
            or is_cjk_punct(ch)
        ):
            return False
        if is_latin_word_char(ch) or is_hangul_char(ch):
            return True
        if not unicodedata.category(ch).startswith("P"):
            return False
        k += 1
    return False


def _build_length_prefix(text: str, lang: str) -> list[float]:
    n = len(text)
    prefix = [0.0] * (n + 1)
    is_unspaced = lang in UNSPACED_LANGS
    if is_unspaced:
        w_latin = 14.0 / 7.5
        w_cjk = 1.0
        w_hangul = 14.0 / 5.5
    elif lang == "ko":
        w_latin = 5.5 / 7.5
        w_cjk = 5.5 / 14.0
        w_hangul = 1.0
    else:
        w_latin = 1.0
        w_cjk = 7.5 / 14.0
        w_hangul = 7.5 / 5.5

    acc = 0.0
    mode = "none"
    for i, ch in enumerate(text):
        if ch.isspace() or ch in DASH_SEPARATORS:
            mode = "none"
        elif is_cjk_or_kana_char(ch) or is_cjk_punct(ch):
            mode = "none"
            acc += w_cjk
        elif is_hangul_char(ch):
            if mode == "hangul":
                pass
            elif mode == "latin" and _starts_with_ko_bound_particle_unit(text, i):
                mode = "hangul"
            else:
                mode = "hangul"
                acc += w_hangul
        elif is_latin_word_char(ch):
            if mode != "latin":
                mode = "latin"
                acc += w_latin
        else:
            is_internal_latin_joiner = (
                mode == "latin"
                and i + 1 < n
                and (
                    (ch in ("-", "'", "\u2019", "/", ".") and is_latin_word_char(text[i + 1]))
                    or (
                        ch == ","
                        and i > 0
                        and "0" <= text[i - 1] <= "9"
                        and "0" <= text[i + 1] <= "9"
                    )
                )
            )
            if is_internal_latin_joiner:
                pass
            elif is_unspaced:
                mode = "none"
                acc += 1.0
            elif mode == "none":
                if not _precedes_spaced_word(text, i):
                    mode = "other"
                    acc += 1.0
            elif mode != "other":
                mode = "trail"
        prefix[i + 1] = acc
    return prefix


def _chunk_length_cost(length: float, profile: GranularityProfile) -> float:
    scale = max(1.0, 0.5 * (profile.min_len + profile.target_len))
    mid = scale
    if length < profile.min_len:
        u = (profile.min_len - length) / scale
        base = profile.mid_weight * ((mid - profile.min_len) / scale) ** 2
        return base + profile.under_weight * (u * u)
    if length <= profile.target_len:
        d = (length - mid) / scale
        return profile.mid_weight * (d * d)
    base_mid = profile.mid_weight * ((profile.target_len - mid) / scale) ** 2
    if length <= profile.max_len:
        v = (length - profile.target_len) / scale
        return base_mid + profile.over_weight * (v * v)
    v_max = (profile.max_len - profile.target_len) / scale
    w = (length - profile.max_len) / scale
    return (
        base_mid
        + profile.over_weight * (v_max * v_max)
        + profile.hard_over_weight * (w * w)
    )


def _solve_segment_dp(
    text: str,
    seg_start: int,
    seg_end: int,
    interior: Sequence[_DpCandidate],
    len_prefix: Sequence[float],
    lang: str,
    profile: GranularityProfile,
) -> list[_DpCandidate]:
    if not interior:
        return []

    positions = [seg_start, *(c.char_idx for c in interior), seg_end]
    m = len(positions)
    dp = [math.inf] * m
    prev = [-1] * m
    dp[0] = 0.0

    # Precompute split cost for interior nodes 1..m-2 (endpoints have 0 split cost).
    split_costs = [0.0] * m
    for idx_in_pos, cand in enumerate(interior, start=1):
        p_break = cand.p1 + cand.p2
        cost = (
            profile.base_split_cost
            - profile.reward_p1 * cand.p1
            - profile.reward_p2 * cand.p2
        )
        if p_break < profile.low_prob_threshold:
            cost += profile.low_prob_penalty
        if cand.is_dangling_func:
            cost += profile.dangling_func_penalty
        if cand.is_mid_katakana and p_break < 0.35:
            cost += 1.5
        if cand.is_list_item_start and p_break >= 0.25:
            cost -= 0.65
        # Transitional Phase 3/v0.4 heuristic (slated for Phase 4 model absorption & retirement).
        if cand.is_dash_boundary and p_break >= 0.20:
            cost -= 0.50
        split_costs[idx_in_pos] = cost

    prune_len = profile.max_len * 2.5

    for j in range(1, m):
        end_char = positions[j]
        best_cost = math.inf
        best_i = -1
        for i in range(j - 1, -1, -1):
            if math.isinf(dp[i]):
                continue
            start_char = positions[i]
            chunk_len = float(len_prefix[end_char] - len_prefix[start_char])
            if best_i != -1 and chunk_len > prune_len:
                break
            is_whole = i == 0 and j == m - 1
            if not _is_legal_dp_chunk(
                text, start_char, end_char, lang, is_whole_segment=is_whole
            ):
                continue
            cand_cost = dp[i] + _chunk_length_cost(chunk_len, profile) + split_costs[j]
            if cand_cost < best_cost:
                best_cost = cand_cost
                best_i = i
        dp[j] = best_cost
        prev[j] = best_i

    if prev[m - 1] == -1:
        return []

    chosen_nodes: list[int] = []
    cur = prev[m - 1]
    while cur > 0:
        chosen_nodes.append(cur)
        cur = prev[cur]
    chosen_nodes.reverse()
    return [interior[node - 1] for node in chosen_nodes]


def decode_probs_to_breaks_dp(
    text: str,
    offsets: Sequence[tuple[int, int]],
    probs: Sequence[tuple[float, float, float]],
    lang: str,
    granularity: str = "standard",
    *,
    special_tokens_mask: Sequence[int] | None = None,
) -> list[dict[str, int]]:
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"unsupported lang: {lang}")
    profile = _dp_profile_for(lang, granularity)
    if len(offsets) != len(probs):
        raise ValueError("offsets and probs must have the same length")
    if special_tokens_mask is not None and len(special_tokens_mask) != len(offsets):
        raise ValueError("special_tokens_mask length must match offsets length")

    text_len = len(text)
    if text_len == 0 or not text.strip():
        return []

    raw_by_idx: dict[int, tuple[float, float]] = {}

    for tok_idx, (offset, prob) in enumerate(zip(offsets, probs)):
        if _is_special_token(offset, tok_idx, special_tokens_mask):
            continue
        ts, te = _trimmed_span(text, offset[0], offset[1])
        if ts >= te:
            continue

        idx = _snap_token_end_to_candidate(text, te, ts=ts)
        if idx is None:
            continue

        p1 = max(0.0, min(1.0, float(prob[1])))
        p2 = max(0.0, min(1.0, float(prob[2])))
        prev_pair = raw_by_idx.get(idx)
        if prev_pair is None or (p1 + p2, p2) > (prev_pair[0] + prev_pair[1], prev_pair[1]):
            raw_by_idx[idx] = (p1, p2)

    if not raw_by_idx:
        return []

    candidates: list[_DpCandidate] = []
    for idx in sorted(raw_by_idx):
        p1, p2 = raw_by_idx[idx]
        is_sent_end = _is_dp_sentence_end(text, idx) or _has_newline_boundary(text, idx)
        if is_sent_end:
            candidates.append(
                _DpCandidate(
                    char_idx=idx,
                    p1=p1,
                    p2=p2,
                    is_sentence_end=True,
                    is_dangling_func=False,
                )
            )
            continue
        is_legal, is_dangling_func, is_list_item_start = _inspect_dp_candidate(text, idx, lang)
        if not is_legal:
            continue
        is_mid_katakana = (
            0x30A0 <= ord(text[idx - 1]) <= 0x30FF
            and 0x30A0 <= ord(text[idx]) <= 0x30FF
        )
        candidates.append(
            _DpCandidate(
                char_idx=idx,
                p1=p1,
                p2=p2,
                is_sentence_end=False,
                is_dangling_func=is_dangling_func,
                is_mid_katakana=is_mid_katakana,
                is_list_item_start=is_list_item_start,
                is_dash_boundary=_is_dash_boundary(text, idx),
            )
        )

    if not candidates:
        return []

    len_prefix = _build_length_prefix(text, lang)

    # Partition by hard sentence ends so every sentence boundary always fires at level 2.
    chosen: list[_DpCandidate] = []
    seg_start = 0
    seg_interior: list[_DpCandidate] = []
    for cand in candidates:
        if cand.is_sentence_end:
            chosen.extend(
                _solve_segment_dp(
                    text, seg_start, cand.char_idx, seg_interior, len_prefix, lang, profile
                )
            )
            chosen.append(cand)
            seg_start = cand.char_idx
            seg_interior = []
        else:
            seg_interior.append(cand)

    if seg_start < text_len:
        chosen.extend(
            _solve_segment_dp(
                text, seg_start, text_len, seg_interior, len_prefix, lang, profile
            )
        )

    result: list[dict[str, int]] = []
    for cand in chosen:
        if cand.is_sentence_end or granularity == "long" or (cand.p2 >= cand.p1 and cand.p2 >= 0.15):
            level = 2
        else:
            level = 1
        result.append({"char_idx": cand.char_idx, "level": level})
    return result


def merge_window_breaks(
    window_predictions: Sequence[WindowPrediction | dict[str, Any] | Sequence[Break | dict[str, Any]]],
) -> list[dict[str, int]]:
    by_char_idx: dict[int, int] = {}
    for entry in window_predictions:
        if isinstance(entry, WindowPrediction):
            breaks = entry.breaks
            trust_start = entry.trust_char_start
            trust_end = entry.trust_char_end
        elif isinstance(entry, dict):
            breaks = entry.get("breaks", ())
            trust_start = entry.get("trust_char_start")
            trust_end = entry.get("trust_char_end")
        else:
            breaks = entry
            trust_start = None
            trust_end = None

        for raw_b in breaks:
            char_idx, level = _unpack_break(raw_b)
            if level not in (1, 2):
                continue
            # Breaks sit at the end of a token, so trust char spans are half-open (start, end].
            if trust_start is not None and char_idx <= trust_start:
                continue
            if trust_end is not None and char_idx > trust_end:
                continue
            if level > by_char_idx.get(char_idx, 0):
                by_char_idx[char_idx] = level

    return [{"char_idx": idx, "level": by_char_idx[idx]} for idx in sorted(by_char_idx)]


class OnnxChunker:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_file: str | None = None,
        providers: Sequence[str] | None = None,
        window: int | None = None,
        stride: int = 256,
        margin: int = 64,
    ) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "inference_config.json"
        self.config: dict[str, Any] = (
            json.loads(config_path.read_text(encoding="utf-8"))
            if config_path.exists()
            else {}
        )

        if model_file is not None:
            onnx_path = self.model_dir / model_file
        else:
            onnx_path = self._resolve_default_onnx_path()
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        self.onnx_path = onnx_path

        tokenizer_path = self.model_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found: {tokenizer_path}")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        self.window = int(window if window is not None else self.config.get("max_length", 512))
        self.stride = int(stride)
        self.margin = int(margin)
        self.temperature = float(self.config.get("temperature", 1.0))
        biases = self.config.get("label_biases", [0.0, 0.0, 0.0])
        self.label_biases = np.asarray(biases, dtype=np.float32)

        self.cls_token_id, self.sep_token_id = self._resolve_special_token_ids()

        active_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=active_providers)
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def _resolve_default_onnx_path(self) -> Path:
        for candidate in ("model_int8.onnx", "model_fp32.onnx", "model.onnx"):
            path = self.model_dir / candidate
            if path.exists():
                return path
        return self.model_dir / "model.onnx"

    def _resolve_special_token_ids(self) -> tuple[int | None, int | None]:
        cls_id = self.config.get("cls_token_id")
        sep_id = self.config.get("sep_token_id")
        if cls_id is not None and sep_id is not None:
            return int(cls_id), int(sep_id)

        for cls_tok, sep_tok in (("<s>", "</s>"), ("[CLS]", "[SEP]"), ("<bos>", "<eos>")):
            c = self.tokenizer.token_to_id(cls_tok)
            s = self.tokenizer.token_to_id(sep_tok)
            if c is not None and s is not None:
                return int(c), int(s)

        enc = self.tokenizer.encode("a", add_special_tokens=True)
        if len(enc.ids) >= 3:
            return int(enc.ids[0]), int(enc.ids[-1])
        return None, None

    def _run_window_logits(self, token_ids: Sequence[int]) -> Any:
        np = self._np
        prefix = [self.cls_token_id] if self.cls_token_id is not None else []
        suffix = [self.sep_token_id] if self.sep_token_id is not None else []
        full_ids = prefix + list(token_ids) + suffix

        input_ids = np.asarray([full_ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        feeds: dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits = self.session.run(None, feeds)[0][0]
        if self.temperature != 1.0:
            logits = logits / self.temperature

        start_idx = len(prefix)
        end_idx = len(logits) - len(suffix)
        return logits[start_idx:end_idx]

    def _run_window(self, token_ids: Sequence[int]) -> list[int]:
        np = self._np
        logits = self._run_window_logits(token_ids)
        adjusted = logits + self.label_biases
        return [int(x) for x in np.argmax(adjusted, axis=-1).tolist()]

    def _run_window_probs(self, token_ids: Sequence[int]) -> list[tuple[float, float, float]]:
        np = self._np
        logits = self._run_window_logits(token_ids)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        return [(float(row[0]), float(row[1]), float(row[2])) for row in probs.tolist()]

    def predict(
        self,
        text: str,
        lang: str,
        granularity: str | None = None,
    ) -> dict[str, Any]:
        if lang not in SUPPORTED_LANGS:
            raise ValueError(f"unsupported lang: {lang}")
        if granularity is not None and granularity not in GRANULARITIES:
            raise ValueError(
                f"unsupported granularity: {granularity!r}; expected one of {sorted(GRANULARITIES)}"
            )
        if not text or not text.strip():
            return {
                "lang": lang,
                "text": text,
                "breaks": [],
                "chunks": [],
                "utf16_spans": [],
            }

        enc = self.tokenizer.encode(text, add_special_tokens=False)
        token_ids = enc.ids
        offsets = [tuple(pair) for pair in enc.offsets]
        if not token_ids:
            return {
                "lang": lang,
                "text": text,
                "breaks": [],
                "chunks": [],
                "utf16_spans": to_utf16_spans(text, []),
            }

        special_overhead = (1 if self.cls_token_id is not None else 0) + (
            1 if self.sep_token_id is not None else 0
        )
        content_window = max(1, self.window - special_overhead)
        effective_margin = min(self.margin, max(0, (content_window - 1) // 2))
        max_stride = max(1, content_window - 2 * effective_margin)
        effective_stride = min(self.stride, max_stride)

        windows = compute_windows(
            len(token_ids),
            window=content_window,
            stride=effective_stride,
            margin=effective_margin,
        )
        if granularity is None:
            window_labels = [
                self._run_window(token_ids[w.win_start : w.win_end])
                for w in windows
            ]
            stitched_labels = stitch_window_labels(len(token_ids), windows, window_labels)
            breaks = decode_token_predictions_to_breaks(
                text,
                offsets,
                stitched_labels,
                lang,
            )
        else:
            window_probs = [
                self._run_window_probs(token_ids[w.win_start : w.win_end])
                for w in windows
            ]
            stitched_probs = stitch_window_probs(len(token_ids), windows, window_probs)
            breaks = decode_probs_to_breaks_dp(
                text,
                offsets,
                stitched_probs,
                lang,
                granularity,
            )
        chunks = [
            {"start": s, "end": e, "text": chunk_text, "end_level": end_level}
            for s, e, chunk_text, end_level in iter_chunks(text, breaks)
        ]
        return {
            "lang": lang,
            "text": text,
            "breaks": breaks,
            "chunks": chunks,
            "utf16_spans": to_utf16_spans(text, breaks),
        }

    def predict_batch(self, items: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
        return [self.predict(text, lang) for text, lang in items]
