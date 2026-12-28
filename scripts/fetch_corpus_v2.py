#!/usr/bin/env python3
"""Fetch a clean, diverse, multi-domain 9-language corpus via Wikimedia Action APIs.

Stdlib only. Outputs UTF-8 LF JSONL with strict zero-leakage against v1/seed/val/test sets,
plus a 90-paragraph multi-domain audit slice (10 per language, distinct doc_ids).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import html
import json
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "ChunkCorpusBuilder/2.0 (https://example.org; research)"

LANGS: tuple[str, ...] = ("en", "es", "fr", "ja", "ko", "de", "zh", "it", "pt")

DOMAIN_LABELS: dict[str, str] = {
    "wikivoyage": "Wikivoyage",
    "wikinews": "Wikinews",
    "wikibooks": "Wikibooks",
    "wikipedia": "Wikipedia",
}

EXPLICIT_EXCLUDED_TITLES: frozenset[str] = frozenset({
    "sleep", "coffee", "typography", "bicycle", "memory",
    "图书馆", "圖書館", "文字", "咖啡", "记忆", "記憶", "自行车", "自行車",
    "コーヒー", "図書館", "自転車", "映画",
    "biblioteca", "bicicleta", "café", "cafe", "internet",
})


@dataclass(frozen=True, slots=True)
class DomainQuota:
    domain: str
    target: int
    skip_lead: bool = False
    min_byte_len: int = 2500
    use_extracts_intro_batch: bool = False


def build_domain_plan(lang: str, target_per_lang: int) -> list[DomainQuota]:
    """Return ordered domain quotas for one language; Wikipedia absorbs any remainder."""
    scale = target_per_lang / 600.0
    if lang == "ko":
        return [
            DomainQuota("wikinews", max(1, round(150 * scale)), min_byte_len=1000),
            DomainQuota("wikibooks", max(1, round(140 * scale)), min_byte_len=1800),
            DomainQuota("wikipedia", target_per_lang, skip_lead=True, min_byte_len=5000),
        ]
    return [
        DomainQuota("wikivoyage", max(1, round(120 * scale)), min_byte_len=2500),
        DomainQuota("wikinews", max(1, round(120 * scale)), min_byte_len=1000, use_extracts_intro_batch=(lang == "zh")),
        DomainQuota("wikibooks", max(1, round(100 * scale)), min_byte_len=2000),
        DomainQuota("wikipedia", target_per_lang, skip_lead=True, min_byte_len=5000),
    ]


STOP_SECTIONS: frozenset[str] = frozenset({
    "references", "see also", "external links", "notes", "further reading",
    "bibliography", "sources", "citations", "footnotes", "gallery", "related news",
    "have an opinion on this story?", "go next",
    "referencias", "véase también", "enlaces externos", "notas", "bibliografía",
    "lecturas recomendadas", "galería", "notas y referencias", "fuentes", "noticias relacionadas",
    "voir aussi", "références", "liens externes", "notes et références",
    "bibliographie", "annexes", "sources et références", "galerie", "sources",
    "関連項目", "脚注", "参考文献", "外部リンク", "出典", "ギャラリー", "読書案内", "情報源",
    "각주", "참고 문헌", "같이 보기", "외부 링크", "주석", "더 읽기", "갤러리", "출처",
    "einzelnachweise", "siehe auch", "literatur", "weblinks", "anmerkungen",
    "quellen", "galerie", "hinweise", "belege",
    "参见", "参看", "参考文献", "参考资料", "外部链接", "注释", "延伸阅读", "图库", "来源",
    "參見", "參考文獻", "參考資料", "外部連結", "注釋", "延伸閱讀", "來源", "消息来源",
    "note", "bibliografia", "voci correlate", "collegamenti esterni", "altri progetti",
    "fonti", "galleria", "approfondimenti",
    "referências", "ver também", "ligações externas", "notas", "bibliografia",
    "leitura adicional", "fontes", "galeria",
})

ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff\u200c\u200d\u00ad]")
MULTISPACE_RE = re.compile(r" {2,}")
CJK_SPACE_RE = re.compile(
    r"(?<=[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef])"
    r" +"
    r"(?=[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef])"
)
HEADER_RE = re.compile(r"^={2,}\s*(.*?)\s*={2,}\s*$")
URL_RE = re.compile(r"(?:https?://|www\.|ftp://)", re.IGNORECASE)
JUNK_RE = re.compile(
    r"(\bISBN\b|\bISSN\b|\bDOI\s*:|\bdoi\s*:|\bPMID\b|\barXiv\s*:|"
    r"\[citation needed\]|\{\\displaystyle|\\displaystyle|\\frac\{|\\sum_|\\int_|"
    r"\\begin\{|<math|</math>|<ref|</ref>|\{\{|\}\}|-\{|\}-|↑|__[A-Z]+__|"
    r"\bCategory:|\bFile:|\bImage:|\bTemplate:|\bWikipedia:|\bWikinews:|\bWikibooks:|\bWikivoyage:)",
    re.IGNORECASE,
)
SENTENCE_END_RE = re.compile(r"[.!?。！？…][\"'”’»」』）\)\]]*$")
LIST_START_RE = re.compile(r"^(?:[\*\-•·‣#:;!|]\s*|\d+\s+[\u4e00-\u9fff])")
POI_CARD_RE = re.compile(r"[🕘💰📞🧭🕒☎]|，地址[^。]+。(?:简介|入住)")
DISAMBIG_RE = re.compile(
    r"(may refer to:|puede referirse a:|peut désigner\s*:|kann bedeuten:|"
    r"può riferirsi a:|pode referir-se a:|은 다음을 가리킨다|의 다른 뜻은|"
    r"の曖昧さ回避|可以指：|可以指:|消歧义|REDIRECT\b|#REDIRECT)",
    re.IGNORECASE,
)
BAD_TITLE_PREFIX_RE = re.compile(
    r"^(List of |Index of |Timeline of |Outline of |Category:|Template:|Portal:|"
    r"Anexo:|Liste de |Liste der |Lista di |Lista de |一覧|목록|列表)",
    re.IGNORECASE,
)
TEMPLATE_SENTINEL = "\u0000TPL\u0000"

DROP_BLOCK_TAG_RE = re.compile(
    r"<(ref|style|script|noinclude|indicator|templatestyles)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
SENTINEL_BLOCK_TAG_RE = re.compile(
    r"<(math|chem|score|gallery|timeline|syntaxhighlight|source|code|pre|"
    r"table|imagemap|mapframe)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
SELF_CLOSING_REF_RE = re.compile(r"<(?:ref|br|hr|references)\b[^>]*/\s*>", re.IGNORECASE)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
INLINE_TAG_RE = re.compile(
    r"</?(?:i|b|em|strong|u|s|del|ins|sub|sup|small|big|span|nowiki|abbr|cite|dfn|mark|q|ruby|rb|rt|rp|p|center|font|div|br)\b[^>]*>",
    re.IGNORECASE,
)
FOOTNOTE_TPL_RE = re.compile(
    r"^(?:sfn|sfnp|efn|refn|cite\b|citation|cn|fact|citation needed|clarify|who|when|where|"
    r"page needed|verification needed|better source|anchor|r|rp|harv|harvnb|dead link|date|"
    r"publish|haveyoursay|social bookmarks|original|source|wikinews|commonscat|commons|"
    r"audio|ipa|respell|toc|clear|nowrap|nbsp|snd|mdash|ndash|'|\"|\-)$",
    re.IGNORECASE,
)
WIKILINK_TPL_RE = re.compile(r"^(?:w|wp|wikipedia)$", re.IGNORECASE)
EXT_LINK_RE = re.compile(r"\[(?:https?://|ftp://|//)[^\]]+\]", re.IGNORECASE)
INTERWIKI_PREFIX_RE = re.compile(r"^(?:w|wp|wikipedia|wikivoyage|wikibooks|wikinews|wikt|wiktionary):(.*)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ExclusionIndex:
    titles: frozenset[str]
    texts: frozenset[str]
    prefixes60: frozenset[str]


def _normalize_title(title: str) -> str:
    return unicodedata.normalize("NFC", title).strip().lower()


def _extract_title_from_source(source: str) -> str:
    if ": " in source:
        return source.split(": ", 1)[1].strip()
    return source.strip()


def load_exclusions(paths: list[Path]) -> ExclusionIndex:
    titles: set[str] = {_normalize_title(t) for t in EXPLICIT_EXCLUDED_TITLES}
    texts: set[str] = set()
    prefixes60: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                src = rec.get("source", "")
                if src:
                    t = _extract_title_from_source(src)
                    if t:
                        titles.add(_normalize_title(t))
                txt = (rec.get("text") or "").strip()
                if txt:
                    texts.add(txt)
                    if len(txt) >= 60:
                        prefixes60.add(txt[:60])
    return ExclusionIndex(
        titles=frozenset(titles),
        texts=frozenset(texts),
        prefixes60=frozenset(prefixes60),
    )


def has_lone_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def clean_paragraph(raw: str, lang: str) -> str:
    if not raw:
        return ""
    s = ZERO_WIDTH_RE.sub("", raw)
    s = s.replace("\xa0", " ").replace("\r", " ").replace("\n", " ")
    s = MULTISPACE_RE.sub(" ", s).strip()
    if lang in ("zh", "ja"):
        s = CJK_SPACE_RE.sub("", s)
    return MULTISPACE_RE.sub(" ", s).strip()


def is_valid_paragraph(text: str, lang: str) -> bool:
    if not text or has_lone_surrogate(text):
        return False
    if TEMPLATE_SENTINEL in text:
        return False
    if any(bad in text for bad in ("|", "==", "\t", "[[", "]]", "{{", "}}", "<", ">")):
        return False
    if URL_RE.search(text) or JUNK_RE.search(text) or DISAMBIG_RE.search(text):
        return False
    if LIST_START_RE.match(text) or POI_CARD_RE.search(text):
        return False
    if text.endswith(":"):
        return False
    if "()" in text or "（）" in text or "( )" in text or "(, " in text:
        return False
    if not SENTENCE_END_RE.search(text):
        return False
    if re.search(r"\[\d+\]", text):
        return False
    if sum(1 for c in text if c in "=+<>{}^_\\~@#$%*[]") >= 3:
        return False

    if lang in ("zh", "ja"):
        n = len(text)
        if n < 50 or n > 240:
            return False
        cjk_count = sum(
            1 for c in text
            if ("\u3040" <= c <= "\u30ff") or ("\u3400" <= c <= "\u9fff")
        )
        if cjk_count / n < 0.45:
            return False
        if lang == "ja":
            kana_count = sum(1 for c in text if "\u3040" <= c <= "\u30ff")
            if kana_count / n < 0.15:
                return False
    elif lang == "ko":
        words = text.split()
        if len(words) < 18 or len(words) > 85:
            return False
        hangul_count = sum(1 for c in text if "\uac00" <= c <= "\ud7a3")
        if hangul_count / max(len(text), 1) < 0.35:
            return False
    else:
        words = text.split()
        if len(words) < 25 or len(words) > 110:
            return False
        alpha_count = sum(1 for c in text if c.isalpha())
        if alpha_count / max(len(text), 1) < 0.55:
            return False
    return True


def _strip_nested_blocks(text: str, open_tok: str, close_tok: str, keep_fn=None) -> str:
    """Linear nesting-aware remover/replacer for wikitables, templates, and wikilinks."""
    out: list[str] = []
    i = 0
    n = len(text)
    olen = len(open_tok)
    clen = len(close_tok)
    while i < n:
        if text.startswith(open_tok, i):
            depth = 1
            start = i
            j = i + olen
            while j < n and depth > 0:
                if text.startswith(open_tok, j):
                    depth += 1
                    j += olen
                elif text.startswith(close_tok, j):
                    depth -= 1
                    j += clen
                else:
                    j += 1
            if depth == 0:
                inner = text[start + olen : j - clen]
                if keep_fn is not None:
                    out.append(keep_fn(inner))
                i = j
            else:
                out.append(text[i])
                i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _replace_template(inner: str) -> str:
    parts = inner.split("|")
    name = parts[0].strip()
    if not name or FOOTNOTE_TPL_RE.match(name):
        return ""
    if WIKILINK_TPL_RE.match(name) and len(parts) >= 2:
        positional = [p.strip() for p in parts[1:] if "=" not in p and p.strip()]
        if len(positional) >= 2:
            return positional[1]
        if len(positional) == 1:
            return positional[0]
    if "\n" in inner:
        return "\n"
    # Marking inline content-bearing templates prevents silent grammatical holes if dropped.
    return TEMPLATE_SENTINEL


def _replace_wikilink(inner: str) -> str:
    if "[[" in inner or "]]" in inner:
        return ""
    if "|" in inner:
        target, display = inner.split("|", 1)
        if "|" in display:
            return ""
        target = target.strip()
        display = display.strip()
        if ":" in target:
            m = INTERWIKI_PREFIX_RE.match(target)
            if m:
                return display or m.group(1).strip()
            return ""
        return display or target
    target = inner.strip()
    if ":" in target:
        m = INTERWIKI_PREFIX_RE.match(target)
        if m:
            return m.group(1).strip()
        return ""
    if "#" in target:
        return target.split("#", 1)[0].strip()
    return target


def wikitext_to_plaintext(wikitext: str) -> str:
    if not wikitext:
        return ""
    s = COMMENT_RE.sub("", wikitext)
    s = DROP_BLOCK_TAG_RE.sub("", s)
    s = SENTINEL_BLOCK_TAG_RE.sub(TEMPLATE_SENTINEL, s)
    s = SELF_CLOSING_REF_RE.sub(" ", s)
    s = _strip_nested_blocks(s, "{|", "|}")
    s = _strip_nested_blocks(s, "{{", "}}", keep_fn=_replace_template)
    s = _strip_nested_blocks(s, "[[", "]]", keep_fn=_replace_wikilink)
    s = EXT_LINK_RE.sub(TEMPLATE_SENTINEL, s)
    s = INLINE_TAG_RE.sub("", s)
    s = s.replace("'''", "").replace("''", "")
    s = html.unescape(s)
    return s


def extract_paragraphs_from_plaintext(
    plaintext: str,
    lang: str,
    *,
    skip_lead: bool = False,
) -> list[str]:
    if not plaintext:
        return []
    out: list[str] = []
    seen_heading = False
    for raw_line in plaintext.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        m = HEADER_RE.match(stripped)
        if m:
            sec = m.group(1).strip().lower()
            if sec in STOP_SECTIONS:
                break
            seen_heading = True
            continue
        if skip_lead and not seen_heading:
            continue
        if raw_line.startswith((" ", "\t", "*", "#", ";", ":", "!", "|", "{", "}", "-")):
            continue
        cleaned = clean_paragraph(stripped, lang)
        if is_valid_paragraph(cleaned, lang):
            out.append(cleaned)
    return out


class GlobalPacer:
    """Shared outbound request pacer across threads to respect Wikimedia IP rate limits."""

    def __init__(self, min_interval: float = 0.55) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait_turn(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self.min_interval
                    return
                sleep_for = self._next_allowed - now
            time.sleep(min(sleep_for, 1.0))

    def backoff(self, seconds: float) -> None:
        with self._lock:
            target = time.monotonic() + seconds
            if target > self._next_allowed:
                self._next_allowed = target


class WikimediaClient:
    def __init__(self, pacer: GlobalPacer, timeout: float = 25.0) -> None:
        self.pacer = pacer
        self.timeout = timeout
        self.request_count = 0
        self.retry_429_count = 0

    def get_json(
        self,
        lang: str,
        domain: str,
        params: dict[str, str],
        max_retries: int = 5,
    ) -> dict[str, Any]:
        base_url = f"https://{lang}.{domain}.org/w/api.php"
        q = dict(params)
        q.setdefault("format", "json")
        q.setdefault("formatversion", "2")
        if lang == "zh":
            q.setdefault("variant", "zh-cn")
        url = f"{base_url}?{urllib.parse.urlencode(q)}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
        )

        for attempt in range(1, max_retries + 1):
            self.pacer.wait_turn()
            self.request_count += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                        raw = gzip.decompress(raw)
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < max_retries:
                    self.retry_429_count += 1
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    base_wait = float(ra) if ra and ra.isdigit() else (2.0 ** attempt)
                    wait = max(base_wait, 2.0) + random.uniform(0.3, 1.0)
                    self.pacer.backoff(wait)
                    time.sleep(wait)
                    continue
                if exc.code in (500, 502, 503, 504) and attempt < max_retries:
                    wait = (2.0 ** attempt) + random.uniform(0.2, 0.8)
                    time.sleep(wait)
                    continue
                if exc.code == 404:
                    return {}
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                if attempt < max_retries:
                    time.sleep((1.5 ** attempt) + random.uniform(0.2, 0.8))
                    continue
                return {}
        return {}


def fetch_language_corpus(
    lang: str,
    target_per_lang: int,
    min_docs: int,
    max_per_doc: int,
    exclusions: ExclusionIndex,
    pacer: GlobalPacer,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Isolated per-language worker: owns its own records, seen sets, and API client."""
    client = WikimediaClient(pacer=pacer)
    plan = build_domain_plan(lang, target_per_lang)

    records: list[dict[str, Any]] = []
    doc_counts: dict[str, int] = defaultdict(int)
    seen_texts: set[str] = set()
    seen_prefixes60: set[str] = set()
    seen_pageids: dict[str, set[int]] = defaultdict(set)
    domain_counts: dict[str, int] = defaultdict(int)

    def try_add_page(domain: str, pageid: int, title: str, paras: list[str], domain_limit: int) -> int:
        if not pageid or not title:
            return 0
        if BAD_TITLE_PREFIX_RE.match(title):
            return 0
        if _normalize_title(title) in exclusions.titles:
            return 0
        doc_id = f"{domain}-{lang}-{pageid}"
        label = DOMAIN_LABELS[domain]
        added = 0
        for p in paras:
            if len(records) >= target_per_lang:
                if len(doc_counts) >= min_docs or doc_counts[doc_id] > 0:
                    break
            if domain_counts[domain] >= domain_limit:
                break
            if doc_counts[doc_id] >= max_per_doc:
                break
            prefix = p[:60]
            if (
                p in seen_texts
                or p in exclusions.texts
                or (len(prefix) == 60 and (prefix in seen_prefixes60 or prefix in exclusions.prefixes60))
            ):
                continue
            seen_texts.add(p)
            if len(prefix) == 60:
                seen_prefixes60.add(prefix)
            doc_counts[doc_id] += 1
            domain_counts[domain] += 1
            records.append({
                "doc_id": doc_id,
                "lang": lang,
                "domain": domain,
                "source": f"{label}: {title}",
                "text": p,
            })
            added += 1
        return added

    def fetch_domain_revisions(spec: DomainQuota, domain_limit: int, max_rounds: int) -> None:
        empty_streak = 0
        for _ in range(max_rounds):
            if domain_counts[spec.domain] >= domain_limit:
                break
            if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                break
            data = client.get_json(lang, spec.domain, {
                "action": "query",
                "generator": "random",
                "grnnamespace": "0",
                "grnfilterredir": "nonredirects",
                "grnlimit": "35",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
            })
            pages = data.get("query", {}).get("pages", [])
            round_added = 0
            for page in pages:
                pid = page.get("pageid")
                title = (page.get("title") or "").strip()
                if not pid or pid in seen_pageids[spec.domain]:
                    continue
                seen_pageids[spec.domain].add(pid)
                revs = page.get("revisions") or []
                if not revs:
                    continue
                content = revs[0].get("slots", {}).get("main", {}).get("content", "")
                if len(content) < 400:
                    continue
                plain = wikitext_to_plaintext(content)
                paras = extract_paragraphs_from_plaintext(plain, lang, skip_lead=spec.skip_lead)
                round_added += try_add_page(spec.domain, pid, title, paras, domain_limit)
            if round_added == 0:
                empty_streak += 1
                if empty_streak >= 4:
                    break
            else:
                empty_streak = 0

    def fetch_domain_zh_extracts(spec: DomainQuota, domain_limit: int, max_candidates_rounds: int) -> None:
        if spec.use_extracts_intro_batch:
            empty_streak = 0
            for _ in range(max_candidates_rounds * 2):
                if domain_counts[spec.domain] >= domain_limit:
                    break
                if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                    break
                data = client.get_json(lang, spec.domain, {
                    "action": "query",
                    "generator": "random",
                    "grnnamespace": "0",
                    "grnfilterredir": "nonredirects",
                    "grnlimit": "20",
                    "prop": "extracts",
                    "exintro": "1",
                    "explaintext": "1",
                    "exlimit": "20",
                })
                pages = data.get("query", {}).get("pages", [])
                round_added = 0
                for page in pages:
                    pid = page.get("pageid")
                    title = (page.get("title") or "").strip()
                    if not pid or pid in seen_pageids[spec.domain]:
                        continue
                    seen_pageids[spec.domain].add(pid)
                    paras = extract_paragraphs_from_plaintext(page.get("extract", ""), lang, skip_lead=False)
                    round_added += try_add_page(spec.domain, pid, title, paras, domain_limit)
                if round_added == 0:
                    empty_streak += 1
                    if empty_streak >= 4:
                        break
                else:
                    empty_streak = 0
            return

        # Pick long candidate pages via prop=info first, then fetch full zh-cn extracts one by one.
        empty_rounds = 0
        for _ in range(max_candidates_rounds):
            if domain_counts[spec.domain] >= domain_limit:
                break
            if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                break
            info = client.get_json(lang, spec.domain, {
                "action": "query",
                "generator": "random",
                "grnnamespace": "0",
                "grnfilterredir": "nonredirects",
                "grnlimit": "50",
                "prop": "info",
            })
            candidates = [
                p for p in info.get("query", {}).get("pages", [])
                if p.get("pageid")
                and p["pageid"] not in seen_pageids[spec.domain]
                and int(p.get("length", 0)) >= spec.min_byte_len
                and not BAD_TITLE_PREFIX_RE.match((p.get("title") or "").strip())
                and _normalize_title(p.get("title") or "") not in exclusions.titles
            ]
            candidates.sort(key=lambda p: int(p.get("length", 0)), reverse=True)
            round_added = 0
            for cand in candidates[:20]:
                if domain_counts[spec.domain] >= domain_limit:
                    break
                if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                    break
                pid = cand["pageid"]
                seen_pageids[spec.domain].add(pid)
                data = client.get_json(lang, spec.domain, {
                    "action": "query",
                    "pageids": str(pid),
                    "prop": "extracts",
                    "explaintext": "1",
                })
                for page in data.get("query", {}).get("pages", []):
                    title = (page.get("title") or "").strip()
                    paras = extract_paragraphs_from_plaintext(
                        page.get("extract", ""),
                        lang,
                        skip_lead=spec.skip_lead,
                    )
                    round_added += try_add_page(spec.domain, pid, title, paras, domain_limit)
            if round_added == 0:
                empty_rounds += 1
                if empty_rounds >= 3:
                    break
            else:
                empty_rounds = 0

    for spec in plan:
        if spec.domain == "wikipedia":
            remaining = max(0, target_per_lang - len(records))
            domain_limit = remaining
        else:
            domain_limit = spec.target

        if domain_limit <= 0 and len(doc_counts) >= min_docs:
            continue

        if lang == "zh":
            max_rounds = 10 if spec.domain == "wikipedia" else 6
            fetch_domain_zh_extracts(spec, max(domain_limit, 1), max_rounds)
        else:
            max_rounds = 20 if spec.domain == "wikipedia" else 10
            fetch_domain_revisions(spec, max(domain_limit, 1), max_rounds)

        print(
            f"  [{lang}] {spec.domain:<10} -> {domain_counts[spec.domain]:>3} paras "
            f"(lang total={len(records):>3}/{target_per_lang}, docs={len(doc_counts):>3}, "
            f"reqs={client.request_count}, 429s={client.retry_429_count})",
            flush=True,
        )

    # Top up with Wikipedia non-lead body paragraphs if total or doc_id diversity is still short.
    if len(records) < target_per_lang or len(doc_counts) < min_docs:
        wiki_spec = next(s for s in plan if s.domain == "wikipedia")
        extra_limit = domain_counts["wikipedia"] + max(target_per_lang - len(records), (min_docs - len(doc_counts)) * 2, 20)
        if lang == "zh":
            fetch_domain_zh_extracts(wiki_spec, extra_limit, 8)
        else:
            fetch_domain_revisions(wiki_spec, extra_limit, 15)

    # If extra docs were added past target_per_lang to meet min_docs, trim from heaviest docs first.
    if len(records) > target_per_lang:
        excess = len(records) - target_per_lang
        per_doc_indices: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(records):
            per_doc_indices[rec["doc_id"]].append(i)
        drop_indices: set[int] = set()
        while excess > 0:
            heaviest = max(per_doc_indices.items(), key=lambda kv: len(kv[1]))
            if len(heaviest[1]) <= 1:
                break
            drop_indices.add(heaviest[1].pop())
            excess -= 1
        records = [r for i, r in enumerate(records) if i not in drop_indices]

    final_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(records[:target_per_lang], start=1):
        final_records.append({
            "id": f"v2-{lang}-{idx:04d}",
            "doc_id": rec["doc_id"],
            "lang": rec["lang"],
            "domain": rec["domain"],
            "source": rec["source"],
            "text": rec["text"],
        })
    stats = {
        "requests": client.request_count,
        "retries_429": client.retry_429_count,
        "docs": len({r["doc_id"] for r in final_records}),
    }
    return final_records, stats


def select_audit_slice(
    records: list[dict[str, Any]],
    langs: list[str],
    per_lang: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select 10 records per language from distinct doc_ids, preferring non-Wikipedia domains."""
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lang[r["lang"]].append(r)

    audit: list[dict[str, Any]] = []
    non_wiki_order = ("wikivoyage", "wikinews", "wikibooks")

    for lang in langs:
        rows = by_lang.get(lang, [])
        by_domain_doc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by_domain_doc[r["domain"]][r["doc_id"]].append(r)

        chosen: list[dict[str, Any]] = []
        used_docs: set[str] = set()

        # Round-robin across non-Wikipedia domains so all available non-Wikipedia styles appear.
        domain_queues: dict[str, list[str]] = {}
        for dom in non_wiki_order:
            doc_ids = list(by_domain_doc[dom].keys())
            rng.shuffle(doc_ids)
            if doc_ids:
                domain_queues[dom] = doc_ids

        while len(chosen) < per_lang and domain_queues:
            progressed = False
            for dom in list(non_wiki_order):
                if len(chosen) >= per_lang:
                    break
                q = domain_queues.get(dom)
                if not q:
                    continue
                doc_id = q.pop()
                if doc_id in used_docs:
                    continue
                used_docs.add(doc_id)
                cand_list = by_domain_doc[dom][doc_id]
                chosen.append(rng.choice(cand_list))
                progressed = True
                if not q:
                    del domain_queues[dom]
            if not progressed:
                break

        if len(chosen) < per_lang:
            wiki_docs = [d for d in by_domain_doc["wikipedia"].keys() if d not in used_docs]
            rng.shuffle(wiki_docs)
            for doc_id in wiki_docs:
                if len(chosen) >= per_lang:
                    break
                used_docs.add(doc_id)
                chosen.append(rng.choice(by_domain_doc["wikipedia"][doc_id]))

        audit.extend(chosen)
    return audit


def verify_and_report(
    records: list[dict[str, Any]],
    audit_records: list[dict[str, Any]],
    exclusions: ExclusionIndex,
    langs: list[str],
) -> bool:
    print("\n=== CORPUS V2 VERIFICATION REPORT ===")
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lang[r["lang"]].append(r)

    header = f"{'Lang':<5} {'Total':>6} {'Docs':>5} {'Voyage':>7} {'News':>6} {'Books':>6} {'Wiki':>6} {'NonWiki%':>9} {'MedLen':>7}"
    print(header)
    print("-" * len(header))

    pipe_count = 0
    header_count = 0
    tab_count = 0
    surrogate_count = 0
    overlap_texts = 0
    overlap_prefixes = 0
    overlap_titles = 0
    dup_texts = 0
    seen_texts: set[str] = set()

    for lang in langs:
        rows = by_lang.get(lang, [])
        docs = {r["doc_id"] for r in rows}
        dom = defaultdict(int)
        for r in rows:
            dom[r["domain"]] += 1
            txt = r["text"]
            title = _extract_title_from_source(r["source"])
            if "|" in txt:
                pipe_count += 1
            if "==" in txt:
                header_count += 1
            if "\t" in txt:
                tab_count += 1
            if has_lone_surrogate(txt):
                surrogate_count += 1
            if txt in exclusions.texts:
                overlap_texts += 1
            if len(txt) >= 60 and txt[:60] in exclusions.prefixes60:
                overlap_prefixes += 1
            if _normalize_title(title) in exclusions.titles:
                overlap_titles += 1
            if txt in seen_texts:
                dup_texts += 1
            seen_texts.add(txt)

        non_wiki = len(rows) - dom["wikipedia"]
        non_wiki_pct = (100.0 * non_wiki / len(rows)) if rows else 0.0
        lengths = [len(r["text"]) if lang in ("zh", "ja") else len(r["text"].split()) for r in rows]
        med = statistics.median(lengths) if lengths else 0.0
        print(
            f"{lang:<5} {len(rows):>6} {len(docs):>5} "
            f"{dom['wikivoyage']:>7} {dom['wikinews']:>6} {dom['wikibooks']:>6} {dom['wikipedia']:>6} "
            f"{non_wiki_pct:>8.1f}% {med:>7.1f}"
        )

    total_non_wiki = sum(1 for r in records if r["domain"] != "wikipedia")
    print("-" * len(header))
    print(f"Total records:          {len(records)}")
    print(f"Total distinct docs:    {len({r['doc_id'] for r in records})}")
    print(f"Overall non-Wikipedia:  {total_non_wiki}/{len(records)} ({(100.0 * total_non_wiki / max(len(records), 1)):.1f}%)")
    print(f"Contains '|':           {pipe_count}")
    print(f"Contains '==':          {header_count}")
    print(f"Contains '\\t':          {tab_count}")
    print(f"Lone surrogates:        {surrogate_count}")
    print(f"Internal duplicates:    {dup_texts}")
    print(f"Excluded text overlaps: {overlap_texts}")
    print(f"Excluded 60ch overlaps: {overlap_prefixes}")
    print(f"Excluded title overlap: {overlap_titles}")

    audit_non_wiki = sum(1 for r in audit_records if r["domain"] != "wikipedia")
    audit_docs = len({r["doc_id"] for r in audit_records})
    print(f"Audit slice:            {len(audit_records)} records, {audit_docs} distinct docs, {audit_non_wiki} non-Wikipedia")

    return (
        pipe_count == 0
        and header_count == 0
        and tab_count == 0
        and surrogate_count == 0
        and dup_texts == 0
        and overlap_texts == 0
        and overlap_prefixes == 0
        and overlap_titles == 0
    )


def write_jsonl_lf(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Fetch multi-domain 9-language Phase 2 corpus.")
    parser.add_argument("--output", type=Path, default=repo_root / "data" / "raw_corpus_v2.jsonl")
    parser.add_argument("--audit-output", type=Path, default=repo_root / "data" / "audit_v2_90.jsonl")
    parser.add_argument("--langs", nargs="+", default=list(LANGS))
    parser.add_argument("--target-per-lang", type=int, default=600)
    parser.add_argument("--min-docs", type=int, default=80)
    parser.add_argument("--max-per-doc", type=int, default=8)
    parser.add_argument("--audit-per-lang", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.55, help="Global minimum interval between API requests (seconds)")
    parser.add_argument("--workers", type=int, default=9, help="Concurrent language worker threads")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    exclude_paths = [
        repo_root / "phase1" / "tier1_seed_raw.jsonl",
        repo_root / "data" / "val.jsonl",
        repo_root / "data" / "test.jsonl",
        repo_root / "data" / "raw_corpus.jsonl",
    ]
    exclusions = load_exclusions(exclude_paths)
    print(
        f"Loaded exclusions: {len(exclusions.titles)} titles, {len(exclusions.texts)} texts, "
        f"{len(exclusions.prefixes60)} 60-char prefixes.",
        flush=True,
    )
    print(
        f"Fetching {args.target_per_lang} paras/lang across {len(args.langs)} langs "
        f"(min_docs={args.min_docs}, max_per_doc={args.max_per_doc}, delay={args.delay}s, workers={args.workers})",
        flush=True,
    )

    pacer = GlobalPacer(min_interval=args.delay)
    t0 = time.monotonic()
    results_by_lang: dict[str, list[dict[str, Any]]] = {}
    stats_by_lang: dict[str, dict[str, int]] = {}

    with ThreadPoolExecutor(max_workers=min(args.workers, len(args.langs))) as pool:
        futs = {
            pool.submit(
                fetch_language_corpus,
                lang,
                args.target_per_lang,
                args.min_docs,
                args.max_per_doc,
                exclusions,
                pacer,
            ): lang
            for lang in args.langs
        }
        for fut in as_completed(futs):
            lang = futs[fut]
            recs, st = fut.result()
            results_by_lang[lang] = recs
            stats_by_lang[lang] = st
            print(
                f"[{lang}] DONE: {len(recs)} paras, {st['docs']} docs "
                f"(reqs={st['requests']}, 429s={st['retries_429']})",
                flush=True,
            )

    all_records: list[dict[str, Any]] = []
    for lang in args.langs:
        all_records.extend(results_by_lang.get(lang, []))

    audit_records = select_audit_slice(
        all_records,
        langs=args.langs,
        per_lang=args.audit_per_lang,
        seed=args.seed,
    )

    write_jsonl_lf(args.output, all_records)
    write_jsonl_lf(args.audit_output, audit_records)
    elapsed = time.monotonic() - t0
    print(f"\nWrote {len(all_records)} records to {args.output} and {len(audit_records)} to {args.audit_output} in {elapsed:.1f}s")

    ok = verify_and_report(all_records, audit_records, exclusions, args.langs)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
