from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
import time
from typing import Any, Protocol
from urllib.parse import urlsplit

from .schema import (
    SUPPORTED_LANGS,
    UNSPACED_LANGS,
    Break,
    iter_chunks,
    to_utf16_spans,
)
from .validator import is_latin_letter_char

LATIN_LANGS: tuple[str, ...] = ("en", "es", "fr", "de", "it", "pt")
LEVEL_MODES: frozenset[str] = frozenset({"auto", "fine", "coarse"})
EXPLICIT_LEVEL_MODES: frozenset[str] = frozenset({"fine", "coarse"})
GRANULARITIES: frozenset[str] = frozenset({"short", "standard", "long"})
GRANULARITY_TO_LEVEL_MODE: dict[str, str] = {
    "short": "fine",
    "standard": "fine",
    "long": "coarse",
}
MAX_REQUEST_BYTES = 2 * 1024 * 1024

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_APOSTROPHE_PREFIX_RE = re.compile(r"\b([a-zà-ÿ]+)'", re.IGNORECASE)

_STRONG_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "of", "to", "that", "is", "with", "for", "this", "from",
        "are", "was", "were", "have", "has", "not", "but", "they", "their",
        "which", "when", "into", "about", "more", "can", "will", "would",
        "been", "also", "than", "its", "one", "what", "there", "your", "our",
        "we", "you", "it", "by", "at", "or", "be", "if", "so", "all", "had",
        "they", "them", "these", "those", "only", "other", "could", "should",
        "while", "after", "before", "because", "through", "between", "under",
        "without", "during", "each", "both", "such", "how", "where", "who",
    }),
    "de": frozenset({
        "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "einem",
        "einen", "einer", "eines", "mit", "auf", "für", "den", "dem", "des",
        "sich", "auch", "als", "aus", "bei", "nach", "wird", "werden", "sind",
        "war", "waren", "hat", "haben", "oder", "aber", "wenn", "dass", "über",
        "durch", "noch", "nur", "wie", "vor", "unter", "kann", "können", "von",
        "zu", "zum", "zur", "vom", "im", "am", "ich", "wir", "sie", "er",
        "ihr", "ihre", "dieser", "diese", "dieses", "sehr", "mehr", "weil",
        "bis", "gegen", "ohne", "zwischen", "während", "bereits", "jedoch",
    }),
    "es": frozenset({
        "el", "los", "las", "del", "unos", "unas", "pero", "más", "está",
        "están", "son", "fue", "fueron", "sus", "también", "cuando", "desde",
        "hasta", "sin", "donde", "estos", "estas", "muy", "puede", "pueden",
        "tiene", "tienen", "hay", "hace", "después", "mientras", "aunque",
        "según", "hacia", "sí", "yo", "nosotros", "ellos", "ellas", "y",
        "sobre", "esa", "ese", "esos", "esas", "esto", "eso", "uno", "dos",
        "tres", "solo", "aquí", "así", "entonces", "además", "sino", "ni",
        "cual", "quien", "quienes", "nuestro", "nuestra", "tiempo", "año",
    }),
    "fr": frozenset({
        "les", "des", "une", "dans", "pour", "pas", "avec", "sur", "sont",
        "est", "plus", "mais", "par", "tout", "tous", "toute", "toutes",
        "cette", "ces", "cet", "aux", "qui", "quoi", "nous", "vous", "ils",
        "elles", "elle", "ont", "été", "être", "fait", "faire", "aussi",
        "très", "peut", "peuvent", "donc", "sans", "chez", "sous", "vers",
        "avant", "après", "pendant", "depuis", "alors", "encore", "toujours",
        "jamais", "ainsi", "selon", "dont", "où", "et", "du", "au", "ce",
        "je", "tu", "ne", "leur", "leurs", "notre", "votre", "comme", "même",
    }),
    "it": frozenset({
        "gli", "che", "non", "per", "sono", "della", "delle", "dello",
        "degli", "dei", "nella", "nelle", "nello", "negli", "nei", "alla",
        "alle", "allo", "agli", "dalla", "dalle", "sulla", "sulle", "anche",
        "più", "ma", "dal", "nel", "sul", "tra", "fra", "questo", "questa",
        "questi", "queste", "quello", "quella", "tutto", "tutti", "tutta",
        "tutte", "essere", "stato", "stata", "hanno", "può", "possono",
        "quando", "dove", "perché", "mentre", "dopo", "prima", "sempre",
        "molto", "ancora", "così", "senza", "ogni", "loro", "noi", "voi",
        "lui", "lei", "io", "ed", "di", "i", "suo", "sua", "suoi", "sue",
    }),
    "pt": frozenset({
        "os", "das", "dos", "uma", "umas", "uns", "não", "com", "mais",
        "mas", "foi", "foram", "são", "está", "estão", "tem", "têm", "também",
        "após", "onde", "muito", "muita", "muitos", "muitas", "isso", "isto",
        "esses", "essas", "pelo", "pela", "pelos", "pelas", "num", "numa",
        "nos", "nas", "seu", "sua", "seus", "suas", "ele", "ela", "eles",
        "elas", "nós", "você", "vocês", "até", "sem", "já", "ainda", "sempre",
        "pode", "podem", "fazer", "então", "assim", "além", "através",
        "enquanto", "embora", "toda", "todas", "ao", "aos", "às", "do", "da",
        "na", "em", "este", "estes", "estas", "desse", "dessa", "nesse",
        "nessa", "porem", "porém", "qual", "quais", "mesmo", "mesma",
    }),
}

_SHARED_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"in", "on", "an", "as", "no"}),
    "de": frozenset({"in", "an", "es", "man"}),
    "es": frozenset({
        "de", "la", "en", "que", "un", "una", "se", "es", "al", "lo", "le",
        "su", "no", "con", "por", "para", "como", "entre", "antes", "durante",
        "porque", "todo", "todos", "este", "esta", "cada", "ser", "o",
    }),
    "fr": frozenset({
        "de", "la", "le", "en", "un", "que", "se", "son", "sa", "ses", "on",
        "il", "ou", "entre", "à",
    }),
    "it": frozenset({
        "il", "la", "le", "lo", "in", "un", "una", "del", "al", "si", "da",
        "se", "su", "con", "come", "solo", "e", "è", "o",
    }),
    "pt": frozenset({
        "de", "que", "um", "se", "no", "as", "por", "para", "como", "entre",
        "sobre", "antes", "durante", "porque", "todo", "todos", "esta", "cada",
        "ser", "quando", "ou", "e", "é", "à", "o",
    }),
}

_DIACRITIC_WEIGHTS: dict[str, dict[str, float]] = {
    "de": {"ß": 4.0, "ä": 2.5, "ö": 2.5, "ü": 2.0},
    "es": {"ñ": 4.0, "¿": 4.0, "¡": 4.0, "á": 0.5, "é": 0.5, "í": 0.5, "ó": 0.5, "ú": 0.5},
    "fr": {
        "œ": 4.0, "æ": 3.0, "ç": 1.0, "è": 1.2, "ê": 1.2, "ë": 2.0,
        "î": 2.0, "ï": 2.0, "ô": 1.0, "û": 2.0, "ù": 1.5, "à": 0.6, "é": 0.6,
    },
    "it": {"ì": 2.0, "ò": 1.8, "ù": 1.5, "è": 0.8, "à": 0.6, "é": 0.4},
    "pt": {
        "ã": 4.0, "õ": 4.0, "ç": 1.2, "â": 2.0, "ê": 1.2, "ô": 1.2,
        "á": 0.5, "é": 0.5, "í": 0.5, "ó": 0.5, "ú": 0.5, "à": 0.4,
    },
}

_APOSTROPHE_WEIGHTS: dict[str, dict[str, float]] = {
    "fr": {
        "l": 1.0, "d": 1.0, "qu": 3.0, "j": 3.0, "n": 3.0, "c": 3.0,
        "s": 1.5, "m": 2.0, "t": 2.0, "jusqu": 3.0, "aujourd": 3.0,
    },
    "it": {
        "l": 1.0, "d": 1.0, "dell": 3.5, "nell": 3.5, "all": 3.5,
        "sull": 3.5, "dall": 3.5, "un": 2.5, "c": 1.0, "quest": 2.5, "gl": 3.0,
    },
}


class ChunkerBackend(Protocol):
    def predict(
        self,
        text: str,
        lang: str,
        granularity: str | None = None,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class ChunkRequest:
    text: str
    lang: str
    level_mode: str
    granularity: str | None = None
    mode: str = "fine"


def _is_hangul(cp: int) -> bool:
    return (
        0xAC00 <= cp <= 0xD7AF
        or 0x1100 <= cp <= 0x11FF
        or 0x3130 <= cp <= 0x318F
        or 0xA960 <= cp <= 0xA97F
        or 0xD7B0 <= cp <= 0xD7FF
    )


def _is_kana(cp: int) -> bool:
    return (
        0x3040 <= cp <= 0x309F
        or 0x30A0 <= cp <= 0x30FF
        or 0x31F0 <= cp <= 0x31FF
        or 0xFF65 <= cp <= 0xFF9F
    )


def _is_cjk_ideograph(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2EBEF
    )


def _pick_cjk_lang(hangul: int, kana: int) -> str:
    if hangul > 0 and hangul >= kana:
        return "ko"
    if kana > 0:
        return "ja"
    return "zh"


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "en"

    hangul = 0
    kana = 0
    cjk = 0
    latin = 0
    for ch in text:
        cp = ord(ch)
        if _is_hangul(cp):
            hangul += 1
        elif _is_kana(cp):
            kana += 1
        elif _is_cjk_ideograph(cp):
            cjk += 1
        elif is_latin_letter_char(ch):
            latin += 1

    cjk_total = hangul + kana + cjk
    if cjk_total > 0 and (latin == 0 or 1.8 * cjk_total >= latin):
        return _pick_cjk_lang(hangul, kana)

    lower = text.lower()
    scores: dict[str, float] = {lang: 0.0 for lang in LATIN_LANGS}

    for ch in lower:
        for lang, weights in _DIACRITIC_WEIGHTS.items():
            w = weights.get(ch)
            if w is not None:
                scores[lang] += w

    for match in _APOSTROPHE_PREFIX_RE.finditer(lower):
        prefix = match.group(1)
        for lang, weights in _APOSTROPHE_WEIGHTS.items():
            w = weights.get(prefix)
            if w is not None:
                scores[lang] += w

    for match in _WORD_RE.finditer(lower):
        word = match.group(0)
        for lang in LATIN_LANGS:
            if word in _STRONG_WORDS[lang]:
                scores[lang] += 2.5
            elif word in _SHARED_WORDS[lang]:
                scores[lang] += 0.8

    best_lang = "en"
    best_score = scores["en"]
    for lang in LATIN_LANGS[1:]:
        if scores[lang] > best_score:
            best_lang = lang
            best_score = scores[lang]

    if best_score == 0.0 and cjk_total > 0:
        return _pick_cjk_lang(hangul, kana)
    return best_lang


def resolve_level_mode(
    level_mode: Any = None,
    granularity: Any = None,
) -> str:
    if level_mode is not None:
        if not isinstance(level_mode, str) or level_mode not in LEVEL_MODES:
            raise ValueError(
                f"invalid level_mode: {level_mode!r}; expected one of {sorted(LEVEL_MODES)}"
            )
        if granularity is not None and (
            not isinstance(granularity, str) or granularity not in GRANULARITIES
        ):
            raise ValueError(
                f"invalid granularity: {granularity!r}; expected one of {sorted(GRANULARITIES)}"
            )
        return level_mode
    if granularity is not None:
        if not isinstance(granularity, str) or granularity not in GRANULARITIES:
            raise ValueError(
                f"invalid granularity: {granularity!r}; expected one of {sorted(GRANULARITIES)}"
            )
        return "auto"
    return "fine"


def _normalize_breaks(
    breaks: Sequence[Break | dict[str, Any]],
) -> list[dict[str, int]]:
    normalized: list[dict[str, int]] = []
    for item in breaks:
        if isinstance(item, Break):
            char_idx, level = item.char_idx, item.level
        else:
            char_idx, level = int(item["char_idx"]), int(item["level"])
        normalized.append({"char_idx": char_idx, "level": level})
    return normalized


def filter_breaks_by_mode(
    breaks: Sequence[Break | dict[str, Any]],
    level_mode: str = "fine",
) -> list[dict[str, int]]:
    if not isinstance(level_mode, str) or level_mode not in EXPLICIT_LEVEL_MODES:
        raise ValueError(
            f"invalid level_mode: {level_mode!r}; expected one of {sorted(EXPLICIT_LEVEL_MODES)}"
        )
    min_level = 2 if level_mode == "coarse" else 1
    return [item for item in _normalize_breaks(breaks) if item["level"] >= min_level]


def _chunk_word_count(chunk_text: str, lang: str) -> int:
    if lang in UNSPACED_LANGS:
        return max(1, len(chunk_text))
    return max(1, len(chunk_text.split()))


def format_chunk_response(
    text: str,
    breaks: Sequence[Break | dict[str, Any]],
    lang: str,
    level_mode: str,
    latency_ms: float,
    *,
    mode: str | None = None,
) -> dict[str, Any]:
    resolved_level_mode = resolve_level_mode(level_mode=level_mode)
    if resolved_level_mode == "auto":
        filtered = _normalize_breaks(breaks)
        resolved_mode = mode or "dp:standard"
    else:
        filtered = filter_breaks_by_mode(breaks, resolved_level_mode)
        resolved_mode = mode or resolved_level_mode
    raw_chunks = iter_chunks(text, filtered)
    utf16_spans = to_utf16_spans(text, filtered)

    chunks: list[dict[str, Any]] = []
    for (_, _, chunk_text, end_level), span in zip(raw_chunks, utf16_spans):
        chunks.append(
            {
                "text": chunk_text,
                "startOffset": span["start_utf16"],
                "endOffset": span["end_utf16"],
                "wordCount": _chunk_word_count(chunk_text, lang),
                "endLevel": end_level,
            }
        )

    return {
        "lang": lang,
        "level_mode": resolved_level_mode,
        "mode": resolved_mode,
        "latency_ms": round(float(latency_ms), 2),
        "chunks": chunks,
        "breaks": filtered,
    }


def parse_chunk_request(payload: Any) -> ChunkRequest:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")

    text = payload.get("text")
    if not isinstance(text, str):
        raise ValueError("missing or invalid 'text' field (expected string)")

    raw_lang = payload.get("lang")
    if raw_lang is None or raw_lang == "auto":
        lang = detect_language(text)
    elif isinstance(raw_lang, str):
        normalized = raw_lang.strip().lower()
        if normalized == "auto":
            lang = detect_language(text)
        elif normalized in SUPPORTED_LANGS:
            lang = normalized
        else:
            raise ValueError(
                f"unsupported lang: {raw_lang!r}; expected 'auto' or one of {sorted(SUPPORTED_LANGS)}"
            )
    else:
        raise ValueError("invalid 'lang' field (expected string)")

    raw_level_mode = payload.get("level_mode")
    raw_granularity = payload.get("granularity")
    level_mode = resolve_level_mode(
        level_mode=raw_level_mode,
        granularity=raw_granularity,
    )
    if level_mode == "auto":
        dp_granularity = raw_granularity if isinstance(raw_granularity, str) else "standard"
        mode = f"dp:{dp_granularity}"
    else:
        dp_granularity = None
        mode = level_mode

    return ChunkRequest(
        text=text,
        lang=lang,
        level_mode=level_mode,
        granularity=dp_granularity,
        mode=mode,
    )


class ChunkHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        chunker: ChunkerBackend,
        *,
        model_info: dict[str, Any] | None = None,
        quiet: bool = False,
    ) -> None:
        self.chunker = chunker
        self.predict_lock = threading.Lock()
        self.quiet = quiet
        self.model_info = _resolve_model_info(chunker, model_info)
        super().__init__(server_address, ChunkRequestHandler)


def _resolve_model_info(
    chunker: Any,
    model_info: dict[str, Any] | None,
) -> dict[str, str]:
    info = dict(model_info) if model_info else {}
    if "model" not in info:
        cfg = getattr(chunker, "config", None)
        if isinstance(cfg, dict) and isinstance(cfg.get("model_name"), str):
            info["model"] = cfg["model_name"]
        else:
            info["model"] = type(chunker).__name__
    if "model_file" not in info:
        onnx_path = getattr(chunker, "onnx_path", None)
        info["model_file"] = getattr(onnx_path, "name", "unknown")
    return {"model": str(info["model"]), "model_file": str(info["model_file"])}


class ChunkRequestHandler(BaseHTTPRequestHandler):
    server: ChunkHTTPServer

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> Any:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("missing Content-Length header")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError(f"Content-Length out of range (0..{MAX_REQUEST_BYTES})")
        raw_bytes = self.rfile.read(length)
        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": self.server.model_info["model"],
                    "model_file": self.server.model_info["model_file"],
                    "languages": sorted(SUPPORTED_LANGS),
                },
            )
            return
        if path == "/chunk":
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "use POST /chunk"})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path != "/chunk":
            if path == "/health":
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "use GET /health"})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})
            return

        try:
            payload = self._read_json_body()
            req = parse_chunk_request(payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        t0 = time.perf_counter()
        try:
            with self.server.predict_lock:
                if req.granularity is not None:
                    prediction = self.server.chunker.predict(
                        req.text,
                        req.lang,
                        granularity=req.granularity,
                    )
                else:
                    prediction = self.server.chunker.predict(req.text, req.lang)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            response = format_chunk_response(
                req.text,
                prediction.get("breaks", []),
                req.lang,
                req.level_mode,
                latency_ms,
                mode=req.mode,
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"inference failed: {exc}"},
            )
            return

        self._send_json(HTTPStatus.OK, response)

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)


def create_server(
    chunker: ChunkerBackend,
    host: str = "127.0.0.1",
    port: int = 8765,
    model_info: dict[str, Any] | None = None,
    *,
    quiet: bool = False,
) -> ChunkHTTPServer:
    return ChunkHTTPServer(
        (host, port),
        chunker,
        model_info=model_info,
        quiet=quiet,
    )
