from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from statistics import median
from typing import Any
import unicodedata

from .schema import SPACED_LANGS, SUPPORTED_LANGS, Break, iter_chunks

CLOSING_PUNCT: frozenset[str] = frozenset(".,;:!?)]}»」』）。、，；：！？…》】〉〕”’%％‰°℃")
UNAMBIGUOUS_OPENING_PUNCT: frozenset[str] = frozenset("([{«「『（《¡¿【〈〔“‘")
AMBIGUOUS_QUOTES: frozenset[str] = frozenset({'"', "'"})
SENTENCE_END_PUNCT: frozenset[str] = frozenset(".!?。！？")
TRAILING_CLOSERS: frozenset[str] = frozenset(")]}»」』）”’\"'")
CLAUSE_END_PUNCT: frozenset[str] = frozenset(",.;:!?，。；：！？、")
DASH_SEPARATORS: frozenset[str] = frozenset("\u2014\u2013")
CJK_PUNCT: frozenset[str] = frozenset("、。，；：！？「」『』（）《》【】〈〉〔〕…・ー")

KNOWN_ABBREVS: frozenset[str] = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "st.",
        "sr.",
        "jr.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "u.s.",
        "u.k.",
        "fig.",
        "no.",
        "al.",
        "cf.",
        "ca.",
        "ed.",
        "eds.",
        "vol.",
        "pp.",
        "p.",
        "ch.",
        "sec.",
        "ref.",
        "approx.",
        "inc.",
        "ltd.",
        "corp.",
        "u.s.a.",
        "ph.d.",
        "z.b.",
        "d.h.",
        "bzw.",
        "nr.",
        "mme.",
        "mlle.",
        "p.ej.",
    }
)

JA_BOUND_PARTICLES: frozenset[str] = frozenset("はがをにでとのへもや")
JA_CLAUSE_LEAD_BREAKS: frozenset[str] = frozenset("、。！？「『（")
JA_CONTENT_WORD_PREFIXES: tuple[str, ...] = (
    "はるか",
    "はじめ",
    "はじま",
    "はや",
    "はな",
    "はたら",
    "はっ",
    "でき",
    "とき",
    "ところ",
    "もっと",
    "もし",
    "やはり",
    "やす",
)
ZH_BOUND_PARTICLES: frozenset[str] = frozenset("的了着过得地")
ZH_CONTENT_WORD_PREFIXES: tuple[str, ...] = (
    "的确",
    "了解",
    "地球",
    "地区",
    "地方",
    "地域",
    "地面",
    "地下",
    "地理",
    "地位",
    "地址",
    "地铁",
    "过程",
    "过去",
    "过度",
    "过滤",
    "过敏",
    "得到",
    "得以",
    "得出",
    "得分",
    "得知",
)
KO_BOUND_PARTICLES: frozenset[str] = frozenset(
    {
        "은",
        "는",
        "이",
        "가",
        "을",
        "를",
        "에",
        "에서",
        "의",
        "와",
        "과",
        "도",
        "만",
        "로",
        "으로",
        "부터",
        "까지",
    }
)
_KO_BOUND_PARTICLES_BY_LEN: tuple[str, ...] = tuple(
    sorted(KO_BOUND_PARTICLES, key=len, reverse=True)
)


@dataclass(frozen=True, slots=True)
class LangRule:
    orphan_stopwords: frozenset[str] = frozenset()
    dangling_articles: frozenset[str] = frozenset()


LANG_RULES: dict[str, LangRule] = {
    "en": LangRule(
        orphan_stopwords=frozenset(
            {
                "a",
                "an",
                "the",
                "of",
                "to",
                "in",
                "on",
                "at",
                "by",
                "for",
                "with",
                "from",
                "as",
                "into",
                "onto",
                "upon",
                "and",
                "or",
                "but",
                "nor",
                "so",
                "yet",
                "that",
                "which",
                "who",
                "whom",
                "whose",
                "although",
                "though",
                "because",
                "while",
                "whereas",
                "if",
                "unless",
                "until",
                "since",
                "whether",
                "than",
            }
        ),
        dangling_articles=frozenset({"a", "an", "the"}),
    ),
    "es": LangRule(
        orphan_stopwords=frozenset(
            {
                "el",
                "la",
                "los",
                "las",
                "un",
                "una",
                "unos",
                "unas",
                "al",
                "del",
                "de",
                "en",
                "a",
                "con",
                "por",
                "para",
                "sin",
                "sobre",
                "entre",
                "hacia",
                "hasta",
                "desde",
                "y",
                "e",
                "o",
                "u",
                "pero",
                "sino",
                "que",
                "aunque",
                "porque",
                "mientras",
                "si",
                "como",
            }
        ),
        dangling_articles=frozenset({"el", "la", "los", "las", "un", "una", "del", "al"}),
    ),
    "fr": LangRule(
        orphan_stopwords=frozenset(
            {
                "le",
                "la",
                "les",
                "un",
                "une",
                "des",
                "du",
                "au",
                "aux",
                "de",
                "d",
                "à",
                "en",
                "dans",
                "sur",
                "sous",
                "par",
                "pour",
                "avec",
                "sans",
                "chez",
                "vers",
                "entre",
                "et",
                "ou",
                "mais",
                "donc",
                "or",
                "ni",
                "car",
                "que",
                "qui",
                "dont",
                "quoique",
                "puisque",
                "si",
                "comme",
            }
        ),
        dangling_articles=frozenset({"le", "la", "les", "un", "une", "des", "du", "au", "aux"}),
    ),
    "de": LangRule(
        orphan_stopwords=frozenset(
            {
                "der",
                "die",
                "das",
                "den",
                "dem",
                "des",
                "ein",
                "eine",
                "einen",
                "einem",
                "einer",
                "eines",
                "in",
                "im",
                "an",
                "am",
                "auf",
                "aus",
                "bei",
                "beim",
                "mit",
                "nach",
                "seit",
                "von",
                "vom",
                "zu",
                "zum",
                "zur",
                "für",
                "über",
                "unter",
                "vor",
                "durch",
                "gegen",
                "ohne",
                "um",
                "und",
                "oder",
                "aber",
                "denn",
                "sondern",
                "dass",
                "weil",
                "obwohl",
                "während",
                "wenn",
                "als",
                "ob",
            }
        ),
        dangling_articles=frozenset(
            {"der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "eines"}
        ),
    ),
    "it": LangRule(
        orphan_stopwords=frozenset(
            {
                "il",
                "lo",
                "la",
                "i",
                "gli",
                "le",
                "un",
                "uno",
                "una",
                "del",
                "dello",
                "della",
                "dei",
                "degli",
                "delle",
                "al",
                "allo",
                "alla",
                "ai",
                "agli",
                "alle",
                "dal",
                "dallo",
                "dalla",
                "nel",
                "nello",
                "nella",
                "sul",
                "sullo",
                "sulla",
                "di",
                "a",
                "da",
                "in",
                "con",
                "su",
                "per",
                "tra",
                "fra",
                "e",
                "ed",
                "o",
                "ma",
                "che",
                "cui",
                "sebbene",
                "benché",
                "perché",
                "mentre",
                "se",
                "come",
            }
        ),
        dangling_articles=frozenset({"il", "lo", "la", "gli", "un", "uno", "una"}),
    ),
    "pt": LangRule(
        orphan_stopwords=frozenset(
            {
                "o",
                "a",
                "os",
                "as",
                "um",
                "uma",
                "uns",
                "umas",
                "do",
                "da",
                "dos",
                "das",
                "no",
                "na",
                "nos",
                "nas",
                "ao",
                "à",
                "aos",
                "às",
                "pelo",
                "pela",
                "de",
                "em",
                "por",
                "para",
                "com",
                "sem",
                "sobre",
                "entre",
                "até",
                "desde",
                "e",
                "ou",
                "mas",
                "porém",
                "que",
                "embora",
                "porque",
                "enquanto",
                "se",
                "como",
            }
        ),
        dangling_articles=frozenset({"o", "a", "os", "as", "um", "uma", "do", "da", "no", "na"}),
    ),
    "ko": LangRule(),
    "ja": LangRule(),
    "zh": LangRule(),
}


@dataclass(frozen=True, slots=True)
class ParseResult:
    ok: bool
    breaks: list[dict[str, int]] = field(default_factory=list)
    error: str | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationResult:
    ok: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


ALT_MARKER_L1: str = "⟪1⟫"
ALT_MARKER_L2: str = "⟪2⟫"


def parse_marked(
    original_text: str,
    marked_text: str,
    *,
    use_alt_delimiters: bool = False,
) -> ParseResult:
    if not original_text:
        if marked_text == "":
            return ParseResult(ok=True, breaks=[])
        return ParseResult(ok=False, error="TEXT_ALTERED", detail="non-empty output for empty text")

    if not marked_text:
        return ParseResult(ok=False, error="EMPTY_OUTPUT", detail="marked text is empty")

    s = marked_text
    if not original_text.endswith("\n"):
        if s.endswith("\r\n"):
            s = s[:-2]
        elif s.endswith("\n"):
            s = s[:-1]

    if "```" in s and "```" not in original_text:
        return ParseResult(ok=False, error="WRAPPED_OUTPUT", detail="markdown code fence detected")

    buf: list[str] = []
    raw_breaks: list[tuple[int, int]] = []
    i = 0
    n = len(s)
    if use_alt_delimiters:
        len_l1 = len(ALT_MARKER_L1)
        len_l2 = len(ALT_MARKER_L2)
        orig_has_open = "⟪" in original_text
        while i < n:
            if s.startswith(ALT_MARKER_L1, i):
                raw_breaks.append((len(buf), 1))
                i += len_l1
            elif s.startswith(ALT_MARKER_L2, i):
                raw_breaks.append((len(buf), 2))
                i += len_l2
            elif s[i] == "⟪" and not orig_has_open:
                return ParseResult(
                    ok=False,
                    error="INVALID_ALT_MARKER",
                    detail=f"unexpected alternate delimiter fragment at index {i}",
                )
            else:
                buf.append(s[i])
                i += 1
    else:
        while i < n:
            if s[i] == "|":
                j = i
                while j < n and s[j] == "|":
                    j += 1
                run = j - i
                if run >= 3:
                    return ParseResult(
                        ok=False,
                        error="TRIPLE_PIPE",
                        detail=f"found {run} consecutive pipes at index {i}",
                    )
                raw_breaks.append((len(buf), 2 if run == 2 else 1))
                i = j
            else:
                buf.append(s[i])
                i += 1

    reconstructed = "".join(buf)
    if reconstructed != original_text:
        if "\n" in s and "\n" not in original_text and original_text in reconstructed:
            return ParseResult(
                ok=False,
                error="WRAPPED_OUTPUT",
                detail="extra wrapper lines around marked text",
            )
        return ParseResult(
            ok=False,
            error="TEXT_ALTERED",
            detail=f"length {len(reconstructed)} != expected {len(original_text)}",
        )

    text_len = len(original_text)
    canonical: list[dict[str, int]] = []
    seen: set[int] = set()
    for off, level in raw_breaks:
        while off > 0 and original_text[off - 1].isspace():
            off -= 1
        if off <= 0 or off >= text_len:
            return ParseResult(
                ok=False,
                error="BOUNDARY_AT_EDGE",
                detail=f"boundary canonicalized to edge offset {off}",
            )
        if off in seen:
            return ParseResult(
                ok=False,
                error="DUPLICATE_BOUNDARY",
                detail=f"duplicate canonical offset {off}",
            )
        seen.add(off)
        canonical.append({"char_idx": off, "level": level})

    return ParseResult(ok=True, breaks=canonical)


def is_latin_letter_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0x41 <= cp <= 0x5A)
        or (0x61 <= cp <= 0x7A)
        or (0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7))
        or (0x1E00 <= cp <= 0x1EFF)
    )


def is_latin_word_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0x41 <= cp <= 0x5A)
        or (0x61 <= cp <= 0x7A)
        or (0x30 <= cp <= 0x39)
        or cp == 0x5F
        or (0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7))
        or (0x1E00 <= cp <= 0x1EFF)
    )


def is_hangul_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0xAC00 <= cp <= 0xD7AF)
        or (0x1100 <= cp <= 0x11FF)
        or (0x3130 <= cp <= 0x318F)
        or (0xA960 <= cp <= 0xA97F)
        or (0xD7B0 <= cp <= 0xD7FF)
    )


def is_kana_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0x3040 <= cp <= 0x309F)
        or (0x30A0 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF65 <= cp <= 0xFF9F)
    )


def is_cjk_or_kana_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2EBEF)
        or (0x3040 <= cp <= 0x309F)
        or (0x30A0 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF65 <= cp <= 0xFF9F)
    )


def is_cjk_punct(ch: str) -> bool:
    return ch in CJK_PUNCT


def _starts_with_ko_bound_particle_unit(text: str, idx: int) -> bool:
    n = len(text)
    if idx < 0 or idx >= n:
        return False
    for particle in _KO_BOUND_PARTICLES_BY_LEN:
        if text.startswith(particle, idx):
            end = idx + len(particle)
            if (
                end == n
                or text[end].isspace()
                or unicodedata.category(text[end]).startswith("P")
            ):
                return True
    return False


def is_intra_word_split(text: str, idx: int) -> bool:
    n = len(text)
    if idx <= 0 or idx >= n:
        return False
    prev = text[idx - 1]
    nxt = text[idx]

    if is_latin_word_char(prev) and is_latin_word_char(nxt):
        return True

    if (
        prev in ("-", "'", "\u2019", "/")
        and is_latin_word_char(nxt)
        and idx >= 2
        and is_latin_word_char(text[idx - 2])
    ):
        return True
    if (
        nxt in ("-", "'", "\u2019", "/")
        and is_latin_word_char(prev)
        and idx + 1 < n
        and is_latin_word_char(text[idx + 1])
    ):
        return True

    if prev == "." and is_latin_word_char(nxt):
        return True
    if nxt == "." and is_latin_word_char(prev) and idx + 1 < n and "0" <= text[idx + 1] <= "9":
        return True

    if is_hangul_char(prev) and is_hangul_char(nxt):
        return True

    if is_latin_word_char(prev) and _starts_with_ko_bound_particle_unit(text, idx):
        return True

    return False


def is_spaced_boundary(text: str, idx: int) -> bool:
    if idx <= 0 or idx >= len(text):
        return False
    if text[idx].isspace():
        return True
    prev_is_dash = text[idx - 1] in DASH_SEPARATORS
    next_is_dash = text[idx] in DASH_SEPARATORS
    return prev_is_dash != next_is_dash


def is_valid_local_boundary(text: str, idx: int) -> bool:
    if idx <= 0 or idx >= len(text):
        return False
    if is_intra_word_split(text, idx):
        return False
    prev = text[idx - 1]
    nxt = text[idx]
    if (
        is_cjk_or_kana_char(prev)
        or is_cjk_or_kana_char(nxt)
        or is_cjk_punct(prev)
        or is_cjk_punct(nxt)
    ):
        return True
    return is_spaced_boundary(text, idx)


def _strip_edge_punct(token: str) -> str:
    start = 0
    end = len(token)
    while start < end and unicodedata.category(token[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(token[end - 1]).startswith("P"):
        end -= 1
    return token[start:end]


def _is_punct_only(text: str) -> bool:
    has_non_space = False
    for ch in text:
        if ch.isspace():
            continue
        has_non_space = True
        if not unicodedata.category(ch).startswith("P"):
            return False
    return has_non_space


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
        or text[nxt] in DASH_SEPARATORS
    )


def _is_stranded_opening_punct(text: str, idx: int) -> bool:
    if idx <= 0:
        return True
    prev_char = text[idx - 1]
    if prev_char in UNAMBIGUOUS_OPENING_PUNCT:
        return True
    if prev_char in AMBIGUOUS_QUOTES:
        if _is_closing_quote_at(text, idx - 1):
            return False
        if idx == 1:
            return True
        before = text[idx - 2]
        if (
            before.isspace()
            or before in UNAMBIGUOUS_OPENING_PUNCT
            or before in DASH_SEPARATORS
            or (before in CLAUSE_END_PUNCT and before not in SENTENCE_END_PUNCT)
        ):
            return True
    return False


def _is_sentence_terminal(text: str, idx: int) -> bool:
    k = idx - 1
    while k >= 0 and text[k] in TRAILING_CLOSERS:
        k -= 1
    if k < 0 or text[k] not in SENTENCE_END_PUNCT:
        return False
    if text[k] == ".":
        token_start = k
        while token_start > 0 and not text[token_start - 1].isspace():
            token_start -= 1
        raw_token = text[token_start : k + 1].lstrip("([{\"'«“‘")
        if raw_token.lower() in KNOWN_ABBREVS:
            return False
        if len(raw_token) == 2 and "A" <= raw_token[0] <= "Z" and raw_token[1] == ".":
            next_pos = idx
            while next_pos < len(text) and text[next_pos].isspace():
                next_pos += 1
            if next_pos < len(text) and text[next_pos].isupper():
                return False
    return True


def _extract_break_pair(item: Break | dict[str, Any]) -> tuple[Any, Any]:
    if isinstance(item, Break):
        return item.char_idx, item.level
    return item.get("char_idx"), item.get("level")


def validate_record(
    text: str,
    breaks: Sequence[Break | dict[str, Any]],
    lang: str,
) -> ValidationResult:
    failures: list[str] = []
    warnings: list[str] = []

    if lang not in SUPPORTED_LANGS:
        failures.append(f"UNSUPPORTED_LANG:{lang}")
        return ValidationResult(ok=False, failures=failures, warnings=warnings)

    text_len = len(text)
    parsed_breaks: list[tuple[int, int]] = []
    prev_idx = -1
    for pos, raw_b in enumerate(breaks):
        idx, level = _extract_break_pair(raw_b)
        if isinstance(idx, bool) or not isinstance(idx, int) or idx <= 0 or idx >= text_len:
            failures.append(f"OUT_OF_BOUNDS:{pos}:{idx}")
            continue
        if idx <= prev_idx:
            failures.append(f"INVALID_BREAK_ORDER:{pos}:{idx}")
        prev_idx = idx
        if isinstance(level, bool) or level not in (1, 2):
            failures.append(f"INVALID_LEVEL:{pos}:{level}")
            continue
        parsed_breaks.append((idx, level))

    if failures:
        return ValidationResult(ok=False, failures=failures, warnings=warnings)

    if not parsed_breaks:
        is_long = text_len >= 40 or (lang in SPACED_LANGS and len(text.split()) >= 10)
        if is_long:
            failures.append("ZERO_BREAKS_LONG_TEXT")

    for idx, level in parsed_breaks:
        prev_char = text[idx - 1]
        next_char = text[idx]
        if prev_char.isspace():
            failures.append(f"NON_CANONICAL_WHITESPACE:{idx}")

        next_non_space_idx = idx
        while next_non_space_idx < text_len and text[next_non_space_idx].isspace():
            next_non_space_idx += 1
        if next_non_space_idx < text_len and text[next_non_space_idx] in CLOSING_PUNCT:
            failures.append(f"DETACHED_CLOSING_PUNCT:{idx}")
        elif (lang in SPACED_LANGS and not is_valid_local_boundary(text, idx)) or is_intra_word_split(text, idx):
            failures.append(f"MID_WORD_SPLIT:{idx}")

        if _is_stranded_opening_punct(text, idx):
            failures.append(f"STRANDED_OPENING_PUNCT:{idx}")

        if level == 1 and _is_sentence_terminal(text, idx):
            failures.append(f"SENTENCE_END_LEVEL_1:{idx}")

    # Segment checks
    boundaries = [0, *(idx for idx, _ in parsed_breaks), text_len]
    rule = LANG_RULES[lang]
    prev_stripped = ""
    num_chunks = len(boundaries) - 1
    for seg_i in range(num_chunks):
        raw_seg = text[boundaries[seg_i] : boundaries[seg_i + 1]]
        stripped = raw_seg.strip()
        if not stripped:
            failures.append(f"EMPTY_CHUNK:{seg_i}")
            prev_stripped = ""
            continue
        if _is_punct_only(stripped):
            failures.append(f"PUNCT_ONLY_CHUNK:{seg_i}")
            prev_stripped = stripped
            continue

        is_final = seg_i == num_chunks - 1
        if lang in SPACED_LANGS and lang != "ko":
            words = stripped.split()
            if len(words) == 1:
                clean_word = _strip_edge_punct(words[0]).lower()
                if clean_word in rule.orphan_stopwords:
                    failures.append(f"ORPHAN_FUNCTION_WORD:{seg_i}:{clean_word}")
            if not is_final and stripped[-1] not in CLAUSE_END_PUNCT:
                last_word = _strip_edge_punct(words[-1]).lower()
                if last_word in rule.dangling_articles:
                    failures.append(f"DANGLING_ARTICLE:{seg_i}:{last_word}")
                elif last_word in rule.orphan_stopwords:
                    warnings.append(f"DANGLING_FUNCTION_WORD:{seg_i}:{last_word}")
        elif lang == "ko":
            words = stripped.split()
            if len(words) == 1:
                clean_word = _strip_edge_punct(words[0])
                if clean_word in KO_BOUND_PARTICLES:
                    failures.append(f"ORPHAN_BOUND_PARTICLE:{seg_i}:{clean_word}")
        elif lang == "ja" and seg_i > 0:
            first_ch = stripped[0]
            if len(stripped) == 1 and first_ch in JA_BOUND_PARTICLES:
                failures.append(f"ORPHAN_BOUND_PARTICLE:{seg_i}:{first_ch}")
            elif first_ch == "を":
                failures.append(f"ORPHAN_BOUND_PARTICLE:{seg_i}:{first_ch}")
            elif first_ch in JA_BOUND_PARTICLES and not stripped.startswith(JA_CONTENT_WORD_PREFIXES):
                prev_last = prev_stripped[-1] if prev_stripped else ""
                if prev_last not in JA_CLAUSE_LEAD_BREAKS and prev_last not in JA_BOUND_PARTICLES:
                    failures.append(f"ORPHAN_BOUND_PARTICLE:{seg_i}:{first_ch}")
        elif lang == "zh" and seg_i > 0:
            first_ch = stripped[0]
            if len(stripped) == 1 and first_ch in ZH_BOUND_PARTICLES:
                failures.append(f"ORPHAN_BOUND_PARTICLE:{seg_i}:{first_ch}")
            elif first_ch in ZH_BOUND_PARTICLES and not stripped.startswith(ZH_CONTENT_WORD_PREFIXES):
                failures.append(f"ORPHAN_BOUND_PARTICLE:{seg_i}:{first_ch}")

        prev_stripped = stripped

    return ValidationResult(ok=len(failures) == 0, failures=failures, warnings=warnings)


def _fallback_script_lang(text: str) -> str:
    hangul = sum(1 for ch in text if is_hangul_char(ch))
    kana = sum(1 for ch in text if is_kana_char(ch))
    cjk = sum(1 for ch in text if is_cjk_or_kana_char(ch))
    if hangul >= 4:
        return "ko"
    if kana >= 2:
        return "ja"
    if cjk >= 4:
        return "zh"
    return "en"


def validate_bilingual_record(
    text: str,
    breaks: Sequence[Break | dict[str, Any]],
    *,
    detect_lang: Callable[[str], str] | None = None,
) -> ValidationResult:
    """Validate a multi-line bilingual block per paragraph plus level-2 newline boundaries."""
    detector = detect_lang or _fallback_script_lang
    if "\n" not in text:
        lang = detector(text)
        if lang not in SUPPORTED_LANGS:
            lang = "en"
        return validate_record(text, breaks, lang)

    failures: list[str] = []
    warnings: list[str] = []
    text_len = len(text)

    parsed_breaks: list[tuple[int, int]] = []
    prev_idx = -1
    for pos, raw_b in enumerate(breaks):
        idx, level = _extract_break_pair(raw_b)
        if isinstance(idx, bool) or not isinstance(idx, int) or idx <= 0 or idx >= text_len:
            failures.append(f"OUT_OF_BOUNDS:{pos}:{idx}")
            continue
        if idx <= prev_idx:
            failures.append(f"INVALID_BREAK_ORDER:{pos}:{idx}")
        prev_idx = idx
        if isinstance(level, bool) or level not in (1, 2):
            failures.append(f"INVALID_LEVEL:{pos}:{level}")
            continue
        parsed_breaks.append((idx, level))

    if failures:
        return ValidationResult(ok=False, failures=failures, warnings=warnings)

    para_spans: list[tuple[int, int]] = []
    cursor = 0
    for line in text.splitlines(keepends=True):
        line_start = cursor
        line_end = cursor + len(line)
        cursor = line_end
        s = line_start
        e = line_end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            para_spans.append((s, e))

    if len(para_spans) <= 1:
        lang = detector(text)
        if lang not in SUPPORTED_LANGS:
            lang = "en"
        return validate_record(text, breaks, lang)

    break_map = {idx: level for idx, level in parsed_breaks}
    para_boundary_indices: set[int] = set()
    for p_i in range(len(para_spans) - 1):
        _, p_end = para_spans[p_i]
        next_start, _ = para_spans[p_i + 1]
        para_boundary_indices.add(p_end)
        lvl = break_map.get(p_end)
        if lvl is None:
            failures.append(f"MISSING_PARAGRAPH_BREAK:{p_end}")
        elif lvl != 2:
            failures.append(f"PARAGRAPH_BREAK_LEVEL_1:{p_end}")
        for idx, _ in parsed_breaks:
            if p_end < idx < next_start:
                failures.append(f"NON_CANONICAL_WHITESPACE:{idx}")

    for idx, _ in parsed_breaks:
        if idx < para_spans[0][0] or idx > para_spans[-1][1]:
            failures.append(f"NON_CANONICAL_WHITESPACE:{idx}")

    for p_i, (p_start, p_end) in enumerate(para_spans):
        p_text = text[p_start:p_end]
        p_lang = detector(p_text)
        if p_lang not in SUPPORTED_LANGS:
            p_lang = _fallback_script_lang(p_text)
        local_breaks = [
            {"char_idx": idx - p_start, "level": level}
            for idx, level in parsed_breaks
            if p_start < idx < p_end
        ]
        sub_res = validate_record(p_text, local_breaks, p_lang)
        for fail in sub_res.failures:
            failures.append(f"P{p_i}:{fail}")
        for warn in sub_res.warnings:
            warnings.append(f"P{p_i}:{warn}")

    return ValidationResult(ok=len(failures) == 0, failures=failures, warnings=warnings)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    if tp == 0 and fp == 0 and fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compare_teachers(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    map_a = {r["id"]: r for r in records_a}
    map_b = {r["id"]: r for r in records_b}
    shared_ids = sorted(set(map_a) & set(map_b))

    overall_unlab = [0, 0, 0]
    overall_exact = [0, 0, 0]
    lang_unlab: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    lang_exact: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    lang_counts: dict[str, int] = defaultdict(int)
    status_counts = {"agree_exact": 0, "level_conflict": 0, "boundary_conflict": 0}
    items: list[dict[str, Any]] = []

    for item_id in shared_ids:
        ra = map_a[item_id]
        rb = map_b[item_id]
        lang = ra["lang"]
        lang_counts[lang] += 1

        a_idx = {b["char_idx"] for b in ra["breaks"]}
        b_idx = {b["char_idx"] for b in rb["breaks"]}
        a_exact = {(b["char_idx"], b["level"]) for b in ra["breaks"]}
        b_exact = {(b["char_idx"], b["level"]) for b in rb["breaks"]}
        a_level_map = {b["char_idx"]: b["level"] for b in ra["breaks"]}
        b_level_map = {b["char_idx"]: b["level"] for b in rb["breaks"]}

        u_tp = len(a_idx & b_idx)
        u_fp = len(b_idx - a_idx)
        u_fn = len(a_idx - b_idx)
        e_tp = len(a_exact & b_exact)
        e_fp = len(b_exact - a_exact)
        e_fn = len(a_exact - b_exact)

        for acc, vals in (
            (overall_unlab, (u_tp, u_fp, u_fn)),
            (overall_exact, (e_tp, e_fp, e_fn)),
            (lang_unlab[lang], (u_tp, u_fp, u_fn)),
            (lang_exact[lang], (e_tp, e_fp, e_fn)),
        ):
            acc[0] += vals[0]
            acc[1] += vals[1]
            acc[2] += vals[2]

        if a_exact == b_exact:
            status = "agree_exact"
        elif a_idx == b_idx:
            status = "level_conflict"
        else:
            status = "boundary_conflict"
        status_counts[status] += 1

        level_diffs = [
            {"char_idx": idx, "level_a": a_level_map[idx], "level_b": b_level_map[idx]}
            for idx in sorted(a_idx & b_idx)
            if a_level_map[idx] != b_level_map[idx]
        ]
        items.append(
            {
                "id": item_id,
                "lang": lang,
                "status": status,
                "unlabeled_f1": _prf(u_tp, u_fp, u_fn)["f1"],
                "exact_f1": _prf(e_tp, e_fp, e_fn)["f1"],
                "only_a_idx": sorted(a_idx - b_idx),
                "only_b_idx": sorted(b_idx - a_idx),
                "level_diffs": level_diffs,
            }
        )

    per_lang = {
        lang: {
            "count": lang_counts[lang],
            "unlabeled": _prf(*lang_unlab[lang]),
            "exact": _prf(*lang_exact[lang]),
        }
        for lang in sorted(lang_counts)
    }

    return {
        "matched_count": len(shared_ids),
        "only_in_a": sorted(set(map_a) - set(map_b)),
        "only_in_b": sorted(set(map_b) - set(map_a)),
        "overall": {
            "unlabeled": _prf(*overall_unlab),
            "exact": _prf(*overall_exact),
        },
        "per_lang": per_lang,
        "status_counts": status_counts,
        "items": items,
    }


def _percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 4)


def _length_stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "mean": round(sum(values) / len(values), 3),
        "median": round(float(median(values)), 3),
        "p95": round(_percentile(values, 0.95), 3),
    }


def summarize_dataset(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_lang[rec["lang"]].append(rec)

    def _agg(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        char_lens: list[int] = []
        word_lens: list[int] = []
        l1 = 0
        l2 = 0
        l2_non_sent = 0
        for rec in subset:
            text = rec["text"]
            breaks = rec["breaks"]
            for _, _, chunk_text, _ in iter_chunks(text, breaks):
                char_lens.append(len(chunk_text))
                word_lens.append(len(chunk_text.split()))
            for b in breaks:
                if b["level"] == 1:
                    l1 += 1
                elif b["level"] == 2:
                    l2 += 1
                    if not _is_sentence_terminal(text, b["char_idx"]):
                        l2_non_sent += 1
        total_breaks = l1 + l2
        return {
            "count": len(subset),
            "total_chunks": len(char_lens),
            "total_breaks": total_breaks,
            "chunk_len_chars": _length_stats(char_lens),
            "chunk_len_words": _length_stats(word_lens),
            "level_counts": {"level_1": l1, "level_2": l2},
            "level_1_ratio": round(l1 / total_breaks, 4) if total_breaks else 0.0,
            "level_2_ratio": round(l2 / total_breaks, 4) if total_breaks else 0.0,
            "non_sentence_punct_level_2_share": round(l2_non_sent / l2, 4) if l2 else 0.0,
        }

    return {
        "overall": _agg(records),
        "per_lang": {lang: _agg(by_lang[lang]) for lang in sorted(by_lang)},
    }
