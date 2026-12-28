from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, NamedTuple

from .schema import (
    SPACED_LANGS,
    SUPPORTED_LANGS,
    Break,
    iter_chunks,
    to_utf16_spans,
)
from .validator import CLOSING_PUNCT, UNAMBIGUOUS_OPENING_PUNCT

AMBIGUOUS_QUOTES: frozenset[str] = frozenset({"\"", "'"})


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
) -> list[int]:
    if special_tokens_mask is not None and len(special_tokens_mask) != len(offsets):
        raise ValueError("special_tokens_mask length must match offsets length")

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

        chosen = exact_tok if exact_tok is not None else straddle_tok
        if chosen is not None:
            labels[chosen] = max(labels[chosen], level)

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


def _is_closing_quote_at(text: str, idx: int) -> bool:
    n = len(text)
    if idx >= n or text[idx] not in AMBIGUOUS_QUOTES:
        return False
    if idx == 0 or text[idx - 1].isspace():
        return False
    nxt = idx + 1
    if nxt >= n:
        return True
    return (
        text[nxt].isspace()
        or text[nxt] in CLOSING_PUNCT
        or text[nxt] in AMBIGUOUS_QUOTES
    )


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


def _is_stranded_opening_punct(text: str, idx: int) -> bool:
    if idx <= 0:
        return True
    prev_char = text[idx - 1]
    if prev_char in UNAMBIGUOUS_OPENING_PUNCT:
        return True
    if prev_char in AMBIGUOUS_QUOTES and (idx == 1 or text[idx - 2].isspace()):
        return True
    return False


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

    is_spaced = lang in SPACED_LANGS
    by_char_idx: dict[int, int] = {}

    for tok_idx, (offset, label) in enumerate(zip(offsets, labels)):
        if label not in (1, 2):
            continue
        if _is_special_token(offset, tok_idx, special_tokens_mask):
            continue

        ts, te = _trimmed_span(text, offset[0], offset[1])
        if ts >= te:
            continue

        idx = te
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

        if is_spaced and not text[idx].isspace():
            continue

        if _is_stranded_opening_punct(text, idx):
            continue

        prev_level = by_char_idx.get(idx, 0)
        if label > prev_level:
            by_char_idx[idx] = int(label)

    return [{"char_idx": idx, "level": by_char_idx[idx]} for idx in sorted(by_char_idx)]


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

    def _run_window(self, token_ids: Sequence[int]) -> list[int]:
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
        adjusted = logits + self.label_biases
        pred_ids = np.argmax(adjusted, axis=-1).tolist()

        start_idx = len(prefix)
        end_idx = len(pred_ids) - len(suffix)
        return [int(x) for x in pred_ids[start_idx:end_idx]]

    def predict(self, text: str, lang: str) -> dict[str, Any]:
        if lang not in SUPPORTED_LANGS:
            raise ValueError(f"unsupported lang: {lang}")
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
