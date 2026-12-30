#!/usr/bin/env python3
"""Fetch a clean, multi-register 9-language Phase 3 corpus via Wikimedia Action APIs.

Stdlib only. Collects 700 paragraphs per language (6,300 total) targeting >=75%
non-Wikipedia prose across Wikisource, Wikiversity, Wikibooks, Wikivoyage, and
Wikinews, with strict zero-leakage deduplication against all v1/v2/seed splits
and a 90-paragraph 100% non-Wikipedia audit slice (10 per language, distinct doc_ids).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import html
import json
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "ChunkCorpusV3/3.0 (https://github.com/research/chunker; nlp-research@example.org)"

LANGS: tuple[str, ...] = ("en", "es", "fr", "ja", "ko", "de", "zh", "it", "pt")
BOTTLENECK_LANGS: frozenset[str] = frozenset({"zh", "es", "en", "pt", "ko"})
NON_WIKI_DOMAINS: tuple[str, ...] = (
    "wikisource",
    "wikiversity",
    "wikibooks",
    "wikivoyage",
    "wikinews",
)

DOMAIN_LABELS: dict[str, str] = {
    "wikisource": "Wikisource",
    "wikiversity": "Wikiversity",
    "wikibooks": "Wikibooks",
    "wikivoyage": "Wikivoyage",
    "wikinews": "Wikinews",
    "wikipedia": "Wikipedia",
}

EXPLICIT_EXCLUDED_TITLES: frozenset[str] = frozenset({
    "sleep", "coffee", "typography", "bicycle", "memory",
    "图书馆", "圖書館", "文字", "咖啡", "记忆", "記憶", "自行车", "自行車",
    "コーヒー", "図書館", "自転車", "映画",
    "biblioteca", "bicicleta", "café", "cafe", "internet",
})

WIKISOURCE_SEARCH_QUERIES: dict[str, tuple[str, ...]] = {
    "zh": (
        "我们 因为 但是 时候 -判决书 -裁定书 -法院 -决定书 -条例",
        "孩子 母亲 父亲 朋友 心里 -判决书 -裁定书 -法院",
        "先生 说道 笑了 于是 忽然 -判决书 -裁定书 -法院",
        "生活 社会 思想 教育 历史 文化 -判决书 -裁定书 -法院",
        "城市 乡村 道路 灯光 夜晚 声音 -判决书 -裁定书 -法院",
        "鲁迅 OR 朱自清 OR 冰心 OR 老舍 OR 郁达夫 OR 沈从文 -判决书",
        "胡适 OR 蔡元培 OR 梁启超 OR 丰子恺 OR 夏丏尊 OR 叶圣陶 -判决书",
        "翻译 小说 散文 日记 书信 回忆 -判决书 -裁定书 -法院",
        "虽然 不过 如果 那么 已经 知道 -判决书 -裁定书 -法院",
        "故事 世界 眼睛 看着 回答 问他 -判决书 -裁定书 -法院",
    ),
    "ja": (
        "しかし ている だった けれども -決議 -告示 -省令 -条約 -法律",
        "私 あなた 彼女 彼 思った 言った -決議 -告示 -省令",
        "夏目漱石 OR 芥川龍之介 OR 森鴎外 OR 太宰治 OR 宮沢賢治",
        "島崎藤村 OR 志賀直哉 OR 谷崎潤一郎 OR 寺田寅彦 OR 坂口安吾",
        "物語 小説 随筆 日記 手紙 -決議 -告示 -省令 -条約",
        "そして だから けれど ながら ように -決議 -告示 -省令",
        "子供 母親 友達 学校 仕事 生活 -決議 -告示 -省令",
        "夜 朝 道 部屋 声 顔 -決議 -告示 -省令 -条約",
    ),
    "ko": (
        "그러나 그리고 하지만 그래서 -법률 -시행령 -조례 -규칙 -판결",
        "나는 그는 그녀는 우리는 말하였다 -법률 -시행령 -조례",
        "소설 단편 수필 이야기 기억 -법률 -시행령 -조례",
        "어머니 아버지 친구 집 길 밤 -법률 -시행령 -조례",
        "생각 마음 눈물 웃음 목소리 -법률 -시행령 -조례",
    ),
    "en": (
        "Chapter said replied thought walked",
        "however although therefore because suddenly",
        "essay memoir letter travel narrative",
        "morning evening street house room voice",
        "conversation friend journey story memory",
    ),
    "es": (
        "Capítulo dijo respondió pensó mientras",
        "sin embargo aunque porque entonces después",
        "cuento novela ensayo memoria carta",
        "mañana tarde noche calle casa puerta",
    ),
    "fr": (
        "Chapitre dit répondit pensa pendant",
        "cependant pourtant lorsque puisque alors",
        "roman nouvelle récit lettre mémoire",
        "matin soir rue maison chambre voix",
    ),
    "de": (
        "Kapitel sagte antwortete dachte während",
        "jedoch obwohl weil deshalb plötzlich",
        "Erzählung Roman Novelle Brief Erinnerung",
        "Morgen Abend Straße Haus Zimmer Stimme",
    ),
    "it": (
        "Capitolo disse rispose pensò mentre",
        "tuttavia sebbene perché quindi improvvisamente",
        "racconto romanzo novella lettera memoria",
        "mattina sera strada casa stanza voce",
    ),
    "pt": (
        "Capítulo disse respondeu pensou enquanto",
        "porém embora porque então depois",
        "conto romance crônica carta memória",
        "manhã tarde noite rua casa porta",
    ),
}


@dataclass(frozen=True, slots=True)
class DomainSpec:
    domain: str
    target: int
    strategy: str = "revisions"
    skip_lead: bool = False
    min_byte_len: int = 2000
    max_rounds: int = 12


def build_domain_plan(lang: str, target_per_lang: int) -> list[DomainSpec]:
    scale = target_per_lang / 700.0

    def q(n: int) -> int:
        return max(1, round(n * scale))

    if lang == "zh":
        return [
            DomainSpec("wikisource", q(230), strategy="search_extracts", min_byte_len=1500, max_rounds=14),
            DomainSpec("wikiversity", q(95), strategy="extracts_intro", min_byte_len=1200, max_rounds=14),
            DomainSpec("wikibooks", q(135), strategy="extracts_full", min_byte_len=1800, max_rounds=10),
            DomainSpec("wikivoyage", q(130), strategy="extracts_full", min_byte_len=2000, max_rounds=10),
            DomainSpec("wikinews", q(110), strategy="extracts_intro", min_byte_len=1000, max_rounds=16),
            DomainSpec("wikipedia", q(140), strategy="extracts_full", skip_lead=True, min_byte_len=5000, max_rounds=10),
        ]
    if lang == "ja":
        return [
            DomainSpec("wikisource", q(210), strategy="search_revisions", min_byte_len=1500, max_rounds=14),
            DomainSpec("wikiversity", q(35), strategy="revisions", min_byte_len=800, max_rounds=8),
            DomainSpec("wikibooks", q(185), strategy="revisions", min_byte_len=1800, max_rounds=16),
            DomainSpec("wikivoyage", q(135), strategy="revisions", min_byte_len=1800, max_rounds=14),
            DomainSpec("wikinews", q(135), strategy="revisions", min_byte_len=1000, max_rounds=16),
            DomainSpec("wikipedia", q(140), strategy="revisions", skip_lead=True, min_byte_len=5000, max_rounds=12),
        ]
    if lang == "ko":
        return [
            DomainSpec("wikisource", q(310), strategy="search_and_random_revisions", min_byte_len=1500, max_rounds=18),
            DomainSpec("wikiversity", q(35), strategy="revisions", min_byte_len=800, max_rounds=8),
            DomainSpec("wikibooks", q(160), strategy="revisions", min_byte_len=1200, max_rounds=18),
            DomainSpec("wikinews", q(195), strategy="revisions", min_byte_len=900, max_rounds=20),
            DomainSpec("wikipedia", q(140), strategy="revisions", skip_lead=True, min_byte_len=5000, max_rounds=12),
        ]
    if lang in ("en", "fr", "de"):
        return [
            DomainSpec("wikisource", q(210), strategy="search_extracts", min_byte_len=1500, max_rounds=14),
            DomainSpec("wikiversity", q(125), strategy="revisions", min_byte_len=1500, max_rounds=16),
            DomainSpec("wikibooks", q(135), strategy="revisions", min_byte_len=1800, max_rounds=14),
            DomainSpec("wikivoyage", q(120), strategy="revisions", min_byte_len=2000, max_rounds=14),
            DomainSpec("wikinews", q(110), strategy="revisions", min_byte_len=1000, max_rounds=14),
            DomainSpec("wikipedia", q(140), strategy="revisions", skip_lead=True, min_byte_len=5000, max_rounds=12),
        ]
    return [
        DomainSpec("wikisource", q(210), strategy="search_extracts", min_byte_len=1500, max_rounds=14),
        DomainSpec("wikiversity", q(85), strategy="revisions", min_byte_len=1200, max_rounds=14),
        DomainSpec("wikibooks", q(150), strategy="revisions", min_byte_len=1600, max_rounds=16),
        DomainSpec("wikivoyage", q(130), strategy="revisions", min_byte_len=1800, max_rounds=16),
        DomainSpec("wikinews", q(125), strategy="revisions", min_byte_len=1000, max_rounds=16),
        DomainSpec("wikipedia", q(140), strategy="revisions", skip_lead=True, min_byte_len=5000, max_rounds=12),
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
    r"\bCategory:|\bFile:|\bImage:|\bTemplate:|\bWikipedia:|\bWikinews:|"
    r"\bWikibooks:|\bWikivoyage:|\bWikisource:|\bWikiversity:)",
    re.IGNORECASE,
)
SENTENCE_END_RE = re.compile(r"[.!?。！？…][\"'”’»」』）\)\]]*$")
SENTENCE_SPLIT_RE = re.compile(r"[.!?。！？]+[\"”’»」』\)\]]*(?:\s+|$|(?=[\u3000-\u9fff「『“]))")
LIST_START_RE = re.compile(r"^(?:[\*\-•·‣#:;!|]\s*|\d+[.\)]\s+|\d+\s+[\u4e00-\u9fff])")
POI_CARD_RE = re.compile(r"[🕘💰📞🧭🕒☎]|，地址[^。]+。(?:简介|入住)")
DISAMBIG_RE = re.compile(
    r"(may refer to:|puede referirse a:|peut désigner\s*:|kann bedeuten:|"
    r"può riferirsi a:|pode referir-se a:|은 다음을 가리킨다|의 다른 뜻은|"
    r"の曖昧さ回避|可以指：|可以指:|消歧义|REDIRECT\b|#REDIRECT)",
    re.IGNORECASE,
)
BAD_TITLE_PREFIX_RE = re.compile(
    r"^(List of |Index of |Timeline of |Outline of |Category:|Template:|Portal:|"
    r"Anexo:|Liste de |Liste der |Lista di |Lista de |一覧|목록|列表|"
    r"Author:|Index:|Page:|Portal:|Help:|User:|Talk:)",
    re.IGNORECASE,
)
ZH_LEGAL_TITLE_RE = re.compile(
    r"(判决书|裁定书|决定书|调解书|通知书|裁判文书|民事一审|民事二审|刑事|行政|执行|法典|条例|办法|通告|公报|四部叢刊|四部丛刊|全唐文|全宋|欽定|钦定|二十四史|本草|醫|医|卷[零一二三四五六七八九十百千万0-9])"
)
ZH_LEGAL_TEXT_RE = re.compile(
    r"(原告|被告|上诉人|被上诉人|本院认为|诉讼费|审判长|审判员|书记员|案号|依照《中华人民共和国民事|申请执行人|被执行人|一审判决|二审判决)"
)
ZH_MODERN_PARTICLES: frozenset[str] = frozenset("的了在是不有这那们着过就也都和与会到对把被但说他她我")

JA_LEGAL_TITLE_RE = re.compile(r"(告示|省令|政令|勅令|決議|条約|法律|規則|訓令|官報|御命名|公文書)")
JA_LEGAL_TEXT_RE = re.compile(r"(第[一二三四五六七八九十百千0-9]+条|施行する|公布する|省令第|告示第|安全保障理事会)")

KO_LEGAL_TITLE_RE = re.compile(r"(법률|시행령|시행규칙|조례|규정|판결|헌법|명령|규범집|훈령)")
KO_LEGAL_TEXT_RE = re.compile(r"(제\d+조|시행한다|각 호의 어느 하나|대통령령|부칙\s*<|법률 제\d+호)")

QUOTE_CHARS_RE = re.compile(r"[“”「」『』«»\"]|：“|。「|。”")
TEMPLATE_SENTINEL = "\u0000TPL\u0000"

DROP_BLOCK_TAG_RE = re.compile(
    r"<(ref|style|script|noinclude|indicator|templatestyles)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
SENTINEL_BLOCK_TAG_RE = re.compile(
    r"<(math|chem|score|gallery|timeline|syntaxhighlight|source|code|pre|"
    r"table|imagemap|mapframe|poem)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
SELF_CLOSING_TAG_RE = re.compile(
    r"<(?:ref|br|hr|references|section|pages|pagequality)\b[^>]*/\s*>",
    re.IGNORECASE,
)
WRAPPER_TAG_RE = re.compile(r"</?(?:onlyinclude|includeonly|section|pages)\b[^>]*>", re.IGNORECASE)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
INLINE_TAG_RE = re.compile(
    r"</?(?:i|b|em|strong|u|s|del|ins|sub|sup|small|big|span|nowiki|abbr|cite|dfn|mark|q|ruby|rb|rt|rp|p|center|font|div|br)\b[^>]*>",
    re.IGNORECASE,
)
FOOTNOTE_TPL_RE = re.compile(
    r"^(?:sfn|sfnp|efn|refn|cite\b|citation|cn|fact|citation needed|clarify|who|when|where|"
    r"page needed|verification needed|better source|anchor|r|rp|harv|harvnb|dead link|date|"
    r"publish|haveyoursay|social bookmarks|original|source|wikinews|commonscat|commons|"
    r"audio|ipa|respell|toc|clear|nowrap|nbsp|snd|mdash|ndash|header|textquality|머리말|"
    r"license|pd-|copyright|'|\"|\-)$",
    re.IGNORECASE,
)
WIKILINK_TPL_RE = re.compile(r"^(?:w|wp|wikipedia)$", re.IGNORECASE)
EXT_LINK_RE = re.compile(r"\[(?:https?://|ftp://|//)[^\]]+\]", re.IGNORECASE)
INTERWIKI_PREFIX_RE = re.compile(
    r"^(?:w|wp|wikipedia|wikivoyage|wikibooks|wikinews|wikisource|wikiversity|wikt|wiktionary):(.*)$",
    re.IGNORECASE,
)
DOC_ID_SPLIT_RE = re.compile(r"^([a-z]+)[:\-]([a-z]{2,3})[:\-](.+)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ExclusionIndex:
    raw_doc_ids: frozenset[str]
    canon_doc_keys: frozenset[tuple[str, str, str]]
    titles: frozenset[str]
    norm_texts: frozenset[str]
    prefixes60: frozenset[str]


def canonicalize_doc_id(doc_id: str) -> tuple[str, str, str] | None:
    if not doc_id:
        return None
    m = DOC_ID_SPLIT_RE.match(doc_id.strip().lower())
    if not m:
        return None
    dom, lang, pid = m.group(1), m.group(2), m.group(3)
    if dom == "wiki":
        dom = "wikipedia"
    return (dom, lang, pid)


def normalize_title(title: str) -> str:
    return unicodedata.normalize("NFC", title).strip().lower()


def normalize_text_for_dedup(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = ZERO_WIDTH_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _extract_title_from_record(rec: dict[str, Any]) -> str:
    title = (rec.get("title") or "").strip()
    if title:
        return title
    src = (rec.get("source") or "").strip()
    if ": " in src:
        return src.split(": ", 1)[1].strip()
    return src


def load_exclusions(paths: list[Path]) -> ExclusionIndex:
    raw_doc_ids: set[str] = set()
    canon_doc_keys: set[tuple[str, str, str]] = set()
    titles: set[str] = {normalize_title(t) for t in EXPLICIT_EXCLUDED_TITLES}
    norm_texts: set[str] = set()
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
                did = (rec.get("doc_id") or "").strip()
                if did:
                    raw_doc_ids.add(did)
                    ck = canonicalize_doc_id(did)
                    if ck is not None:
                        canon_doc_keys.add(ck)
                t = _extract_title_from_record(rec)
                if t:
                    titles.add(normalize_title(t))
                txt = (rec.get("text") or "").strip()
                if txt:
                    nt = normalize_text_for_dedup(txt)
                    norm_texts.add(nt)
                    if len(nt) >= 60:
                        prefixes60.add(nt[:60])

    return ExclusionIndex(
        raw_doc_ids=frozenset(raw_doc_ids),
        canon_doc_keys=frozenset(canon_doc_keys),
        titles=frozenset(titles),
        norm_texts=frozenset(norm_texts),
        prefixes60=frozenset(prefixes60),
    )


def has_lone_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def clean_paragraph(raw: str, lang: str) -> str:
    if not raw:
        return ""
    s = unicodedata.normalize("NFC", raw)
    s = ZERO_WIDTH_RE.sub("", s)
    s = s.replace("\xa0", " ").replace("\u3000", " ").replace("\r", " ").replace("\n", " ")
    s = MULTISPACE_RE.sub(" ", s).strip()
    if lang in ("zh", "ja"):
        s = CJK_SPACE_RE.sub("", s)
    return MULTISPACE_RE.sub(" ", s).strip()


def estimate_sentence_count(text: str) -> int:
    matches = SENTENCE_SPLIT_RE.findall(text)
    return max(1, len(matches))


def is_low_comma_long_clause(text: str, lang: str) -> bool:
    if lang in ("zh", "ja"):
        comma_count = text.count("，") + text.count("、") + text.count(",")
        if len(text) >= 110 and comma_count <= max(1, len(text) // 90):
            return True
        max_span = max((len(seg) for seg in re.split(r"[，、,。！？.!?]", text)), default=0)
        return max_span >= 42
    comma_count = text.count(",")
    words = text.split()
    if len(words) >= 35 and comma_count <= 1:
        return True
    max_span_words = max((len(seg.split()) for seg in re.split(r"[,.;:!?]", text)), default=0)
    return max_span_words >= 18


def score_paragraph(text: str, lang: str) -> float:
    score = 0.0
    n = len(text)
    sents = estimate_sentence_count(text)
    if 2 <= sents <= 5:
        score += 3.0
    elif sents >= 6:
        score += 1.0

    if lang in ("zh", "ja"):
        if 120 <= n <= 450:
            score += 2.5
    else:
        if 180 <= n <= 650:
            score += 2.5

    if QUOTE_CHARS_RE.search(text):
        score += 2.5
    if is_low_comma_long_clause(text, lang):
        score += 2.5
    if lang in BOTTLENECK_LANGS and 2 <= sents <= 5:
        score += 1.0
    return score


def is_valid_paragraph(text: str, lang: str, domain: str) -> bool:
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

    n = len(text)
    if lang == "zh":
        if n < 80 or n > 450:
            return False
        if ZH_LEGAL_TEXT_RE.search(text):
            return False
        cjk_count = sum(1 for c in text if "\u3400" <= c <= "\u9fff")
        if cjk_count / n < 0.50:
            return False
        if domain == "wikisource":
            modern_hits = sum(1 for c in text if c in ZH_MODERN_PARTICLES)
            if modern_hits / max(cjk_count, 1) < 0.06:
                return False
    elif lang == "ja":
        if n < 80 or n > 450:
            return False
        if domain == "wikisource" and JA_LEGAL_TEXT_RE.search(text):
            return False
        cjk_count = sum(
            1 for c in text
            if ("\u3040" <= c <= "\u30ff") or ("\u3400" <= c <= "\u9fff")
        )
        if cjk_count / n < 0.50:
            return False
        hira = sum(1 for c in text if "\u3040" <= c <= "\u309f")
        kata = sum(1 for c in text if "\u30a0" <= c <= "\u30ff")
        if (hira + kata) / n < 0.18:
            return False
        if domain == "wikisource" and (hira / n < 0.22 or hira <= kata):
            return False
    elif lang == "ko":
        words = text.split()
        if n < 120 or n > 580 or len(words) < 20 or len(words) > 100:
            return False
        if domain == "wikisource" and KO_LEGAL_TEXT_RE.search(text):
            return False
        hangul_count = sum(1 for c in text if "\uac00" <= c <= "\ud7a3")
        if hangul_count / max(n, 1) < 0.40:
            return False
    else:
        words = text.split()
        if n < 150 or n > 680 or len(words) < 24 or len(words) > 120:
            return False
        alpha_count = sum(1 for c in text if c.isalpha())
        if alpha_count / max(n, 1) < 0.58:
            return False
    return True


def is_bad_title(title: str, lang: str, domain: str) -> bool:
    if not title or BAD_TITLE_PREFIX_RE.match(title):
        return True
    if domain == "wikisource":
        if lang == "zh" and ZH_LEGAL_TITLE_RE.search(title):
            return True
        if lang == "ja" and JA_LEGAL_TITLE_RE.search(title):
            return True
        if lang == "ko" and KO_LEGAL_TITLE_RE.search(title):
            return True
    return False


def _strip_nested_blocks(text: str, open_tok: str, close_tok: str, keep_fn=None) -> str:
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
    s = SELF_CLOSING_TAG_RE.sub(" ", s)
    s = WRAPPER_TAG_RE.sub("", s)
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
    domain: str,
    *,
    skip_lead: bool = False,
) -> list[str]:
    if not plaintext:
        return []
    candidates: list[str] = []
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
        if is_valid_paragraph(cleaned, lang, domain):
            candidates.append(cleaned)
    candidates.sort(key=lambda p: score_paragraph(p, lang), reverse=True)
    return candidates


class GlobalPacer:
    def __init__(self, min_interval: float = 0.65) -> None:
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
        max_retries: int = 6,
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
                    try:
                        base_wait = float(ra) if ra else (2.5 ** attempt)
                    except ValueError:
                        base_wait = 2.5 ** attempt
                    wait = max(base_wait, 2.5) + random.uniform(0.4, 1.2)
                    self.pacer.backoff(wait)
                    time.sleep(wait)
                    continue
                if exc.code in (500, 502, 503, 504) and attempt < max_retries:
                    wait = (2.0 ** attempt) + random.uniform(0.3, 1.0)
                    time.sleep(wait)
                    continue
                if exc.code in (400, 404):
                    return {}
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                if attempt < max_retries:
                    time.sleep((1.5 ** attempt) + random.uniform(0.3, 1.0))
                    continue
                return {}
        return {}


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def fetch_language_corpus(
    lang: str,
    target_per_lang: int,
    min_docs: int,
    max_per_doc: int,
    max_wiki_ratio: float,
    exclusions: ExclusionIndex,
    pacer: GlobalPacer,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if checkpoint_path and checkpoint_path.exists():
        cached = [
            json.loads(line)
            for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(cached) == target_per_lang:
            return cached, {
                "requests": 0,
                "retries_429": 0,
                "docs": len({r["doc_id"] for r in cached}),
                "from_cache": 1,
            }

    client = WikimediaClient(pacer=pacer)
    plan = build_domain_plan(lang, target_per_lang)
    max_wiki = int(target_per_lang * max_wiki_ratio)

    records: list[dict[str, Any]] = []
    doc_counts: dict[str, int] = defaultdict(int)
    seen_norm_texts: set[str] = set()
    seen_prefixes60: set[str] = set()
    seen_pageids: dict[str, set[int]] = defaultdict(set)
    domain_counts: dict[str, int] = defaultdict(int)

    def try_add_page(domain: str, pageid: int, title: str, paras: list[str], domain_limit: int) -> int:
        if not pageid or not title or is_bad_title(title, lang, domain):
            return 0
        if normalize_title(title) in exclusions.titles:
            return 0
        doc_id = f"{domain}:{lang}:{pageid}"
        canon_key = (domain, lang, str(pageid))
        if doc_id in exclusions.raw_doc_ids or canon_key in exclusions.canon_doc_keys:
            return 0
        label = DOMAIN_LABELS[domain]
        added = 0
        for p in paras:
            if len(records) >= target_per_lang:
                if len(doc_counts) >= min_docs or doc_counts[doc_id] > 0:
                    break
            if domain_counts[domain] >= domain_limit:
                break
            if domain == "wikipedia" and domain_counts["wikipedia"] >= max_wiki:
                break
            if doc_counts[doc_id] >= max_per_doc:
                break
            nt = normalize_text_for_dedup(p)
            prefix = nt[:60]
            if (
                nt in seen_norm_texts
                or nt in exclusions.norm_texts
                or (len(prefix) == 60 and (prefix in seen_prefixes60 or prefix in exclusions.prefixes60))
            ):
                continue
            seen_norm_texts.add(nt)
            if len(prefix) == 60:
                seen_prefixes60.add(prefix)
            doc_counts[doc_id] += 1
            domain_counts[domain] += 1
            records.append({
                "doc_id": doc_id,
                "source_domain": domain,
                "domain": domain,
                "title": title,
                "source": f"{label}: {title}",
                "lang": lang,
                "text": p,
            })
            added += 1
        return added

    def fetch_revisions_random(domain: str, skip_lead: bool, domain_limit: int, max_rounds: int) -> None:
        empty_streak = 0
        for _ in range(max_rounds):
            if domain_counts[domain] >= domain_limit:
                break
            if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                break
            data = client.get_json(lang, domain, {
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
                if not pid or pid in seen_pageids[domain]:
                    continue
                seen_pageids[domain].add(pid)
                revs = page.get("revisions") or []
                if not revs:
                    continue
                content = revs[0].get("slots", {}).get("main", {}).get("content", "")
                if len(content) < 400:
                    continue
                plain = wikitext_to_plaintext(content)
                paras = extract_paragraphs_from_plaintext(plain, lang, domain, skip_lead=skip_lead)
                round_added += try_add_page(domain, pid, title, paras, domain_limit)
            if round_added == 0:
                empty_streak += 1
                if empty_streak >= 4:
                    break
            else:
                empty_streak = 0

    def fetch_search_extracts(domain: str, domain_limit: int, max_rounds: int) -> None:
        queries = WIKISOURCE_SEARCH_QUERIES.get(lang, ("chapter",))
        offsets = {q: 0 for q in queries}
        q_idx = 0
        empty_streak = 0
        for _ in range(max_rounds):
            if domain_counts[domain] >= domain_limit:
                break
            if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                break
            query_str = queries[q_idx % len(queries)]
            offset = offsets[query_str]
            q_idx += 1
            data = client.get_json(lang, domain, {
                "action": "query",
                "generator": "search",
                "gsrsearch": query_str,
                "gsrnamespace": "0",
                "gsrlimit": "20",
                "gsroffset": str(offset),
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "exlimit": "20",
                "exchars": "3500",
            })
            offsets[query_str] = offset + 20
            pages = data.get("query", {}).get("pages", [])
            round_added = 0
            for page in pages:
                pid = page.get("pageid")
                title = (page.get("title") or "").strip()
                if not pid or pid in seen_pageids[domain]:
                    continue
                seen_pageids[domain].add(pid)
                paras = extract_paragraphs_from_plaintext(page.get("extract", ""), lang, domain, skip_lead=False)
                round_added += try_add_page(domain, pid, title, paras, domain_limit)
            if round_added == 0:
                empty_streak += 1
                if empty_streak >= 5:
                    break
            else:
                empty_streak = 0

    def fetch_search_revisions(domain: str, domain_limit: int, max_rounds: int) -> None:
        queries = WIKISOURCE_SEARCH_QUERIES.get(lang, ("chapter",))
        offsets = {q: 0 for q in queries}
        q_idx = 0
        empty_streak = 0
        for _ in range(max_rounds):
            if domain_counts[domain] >= domain_limit:
                break
            if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                break
            query_str = queries[q_idx % len(queries)]
            offset = offsets[query_str]
            q_idx += 1
            data = client.get_json(lang, domain, {
                "action": "query",
                "generator": "search",
                "gsrsearch": query_str,
                "gsrnamespace": "0",
                "gsrlimit": "25",
                "gsroffset": str(offset),
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
            })
            offsets[query_str] = offset + 25
            pages = data.get("query", {}).get("pages", [])
            round_added = 0
            for page in pages:
                pid = page.get("pageid")
                title = (page.get("title") or "").strip()
                if not pid or pid in seen_pageids[domain]:
                    continue
                seen_pageids[domain].add(pid)
                revs = page.get("revisions") or []
                if not revs:
                    continue
                content = revs[0].get("slots", {}).get("main", {}).get("content", "")
                if len(content) < 400:
                    continue
                plain = wikitext_to_plaintext(content)
                paras = extract_paragraphs_from_plaintext(plain, lang, domain, skip_lead=False)
                round_added += try_add_page(domain, pid, title, paras, domain_limit)
            if round_added == 0:
                empty_streak += 1
                if empty_streak >= 5:
                    break
            else:
                empty_streak = 0

    def fetch_extracts_intro_random(domain: str, domain_limit: int, max_rounds: int) -> None:
        empty_streak = 0
        for _ in range(max_rounds):
            if domain_counts[domain] >= domain_limit:
                break
            if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                break
            data = client.get_json(lang, domain, {
                "action": "query",
                "generator": "random",
                "grnnamespace": "0",
                "grnfilterredir": "nonredirects",
                "grnlimit": "20",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "exlimit": "20",
                "exchars": "3000",
            })
            pages = data.get("query", {}).get("pages", [])
            round_added = 0
            for page in pages:
                pid = page.get("pageid")
                title = (page.get("title") or "").strip()
                if not pid or pid in seen_pageids[domain]:
                    continue
                seen_pageids[domain].add(pid)
                paras = extract_paragraphs_from_plaintext(page.get("extract", ""), lang, domain, skip_lead=False)
                round_added += try_add_page(domain, pid, title, paras, domain_limit)
            if round_added == 0:
                empty_streak += 1
                if empty_streak >= 4:
                    break
            else:
                empty_streak = 0

    def fetch_extracts_full_random(domain: str, skip_lead: bool, min_byte_len: int, domain_limit: int, max_rounds: int) -> None:
        empty_rounds = 0
        for _ in range(max_rounds):
            if domain_counts[domain] >= domain_limit:
                break
            if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                break
            info = client.get_json(lang, domain, {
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
                and p["pageid"] not in seen_pageids[domain]
                and int(p.get("length", 0)) >= min_byte_len
                and not is_bad_title((p.get("title") or "").strip(), lang, domain)
                and normalize_title(p.get("title") or "") not in exclusions.titles
                and (domain, lang, str(p["pageid"])) not in exclusions.canon_doc_keys
            ]
            candidates.sort(key=lambda p: int(p.get("length", 0)), reverse=True)
            round_added = 0
            for cand in candidates[:18]:
                if domain_counts[domain] >= domain_limit:
                    break
                if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
                    break
                pid = cand["pageid"]
                seen_pageids[domain].add(pid)
                data = client.get_json(lang, domain, {
                    "action": "query",
                    "pageids": str(pid),
                    "prop": "extracts",
                    "explaintext": "1",
                })
                for page in data.get("query", {}).get("pages", []):
                    title = (page.get("title") or "").strip()
                    paras = extract_paragraphs_from_plaintext(
                        page.get("extract", ""), lang, domain, skip_lead=skip_lead
                    )
                    round_added += try_add_page(domain, pid, title, paras, domain_limit)
            if round_added == 0:
                empty_rounds += 1
                if empty_rounds >= 3:
                    break
            else:
                empty_rounds = 0

    def run_spec(spec: DomainSpec, domain_limit: int, rounds: int) -> None:
        if spec.strategy == "search_extracts":
            fetch_search_extracts(spec.domain, domain_limit, rounds)
            if domain_counts[spec.domain] < domain_limit and lang != "zh":
                fetch_revisions_random(spec.domain, False, domain_limit, max(4, rounds // 2))
        elif spec.strategy == "search_revisions":
            fetch_search_revisions(spec.domain, domain_limit, rounds)
            if domain_counts[spec.domain] < domain_limit:
                fetch_search_extracts(spec.domain, domain_limit, max(4, rounds // 2))
        elif spec.strategy == "search_and_random_revisions":
            fetch_search_revisions(spec.domain, domain_limit, max(6, rounds // 2))
            if domain_counts[spec.domain] < domain_limit:
                fetch_revisions_random(spec.domain, False, domain_limit, rounds)
        elif spec.strategy == "extracts_intro":
            fetch_extracts_intro_random(spec.domain, domain_limit, rounds)
        elif spec.strategy == "extracts_full":
            fetch_extracts_full_random(spec.domain, spec.skip_lead, spec.min_byte_len, domain_limit, rounds)
        else:
            fetch_revisions_random(spec.domain, spec.skip_lead, domain_limit, rounds)

    non_wiki_specs = [s for s in plan if s.domain != "wikipedia"]
    wiki_spec = next(s for s in plan if s.domain == "wikipedia")

    for spec in non_wiki_specs:
        if len(records) >= target_per_lang and len(doc_counts) >= min_docs:
            break
        run_spec(spec, spec.target, spec.max_rounds)
        print(
            f"  [{lang}] {spec.domain:<11} -> {domain_counts[spec.domain]:>3} paras "
            f"(lang total={len(records):>3}/{target_per_lang}, docs={len(doc_counts):>3}, "
            f"reqs={client.request_count}, 429s={client.retry_429_count})",
            flush=True,
        )

    # Overflow pass across productive non-Wikipedia domains before touching Wikipedia.
    if len(records) < target_per_lang:
        for spec in non_wiki_specs:
            if len(records) >= target_per_lang:
                break
            if spec.domain == "wikiversity" and lang in ("ja", "ko", "es"):
                continue
            deficit = target_per_lang - len(records)
            boost_limit = domain_counts[spec.domain] + min(deficit, max(80, target_per_lang // 5))
            run_spec(spec, boost_limit, max(8, spec.max_rounds))
            print(
                f"  [{lang}] overflow {spec.domain:<11} -> {domain_counts[spec.domain]:>3} paras "
                f"(lang total={len(records):>3}/{target_per_lang}, docs={len(doc_counts):>3})",
                flush=True,
            )

    # Capped Wikipedia non-lead backfill only if non-Wikipedia did not reach target or min_docs.
    if len(records) < target_per_lang or len(doc_counts) < min_docs:
        remaining = max(target_per_lang - len(records), (min_docs - len(doc_counts)) * 2, 0)
        wiki_limit = min(max_wiki, domain_counts["wikipedia"] + remaining)
        if wiki_limit > domain_counts["wikipedia"]:
            run_spec(wiki_spec, wiki_limit, wiki_spec.max_rounds)
            print(
                f"  [{lang}] wikipedia   -> {domain_counts['wikipedia']:>3} paras "
                f"(lang total={len(records):>3}/{target_per_lang}, docs={len(doc_counts):>3})",
                flush=True,
            )

    # Trim excess from heaviest docs while preserving doc_id diversity.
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
            "id": f"v3-{lang}-{idx:04d}",
            "doc_id": rec["doc_id"],
            "source_domain": rec["source_domain"],
            "domain": rec["domain"],
            "title": rec["title"],
            "source": rec["source"],
            "lang": rec["lang"],
            "text": rec["text"],
        })

    if checkpoint_path and len(final_records) == target_per_lang:
        write_jsonl_atomic(checkpoint_path, final_records)

    stats = {
        "requests": client.request_count,
        "retries_429": client.retry_429_count,
        "docs": len({r["doc_id"] for r in final_records}),
        "from_cache": 0,
    }
    return final_records, stats


def select_audit_slice(
    records: list[dict[str, Any]],
    langs: list[str],
    per_lang: int = 10,
    seed: int = 202603,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lang[r["lang"]].append(r)

    audit: list[dict[str, Any]] = []
    for lang in langs:
        rows = by_lang.get(lang, [])
        by_domain_doc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            dom = r["source_domain"]
            if dom != "wikipedia":
                by_domain_doc[dom][r["doc_id"]].append(r)

        chosen: list[dict[str, Any]] = []
        used_docs: set[str] = set()
        domain_queues: dict[str, list[str]] = {}
        for dom in NON_WIKI_DOMAINS:
            doc_ids = list(by_domain_doc[dom].keys())
            rng.shuffle(doc_ids)
            if doc_ids:
                domain_queues[dom] = doc_ids

        while len(chosen) < per_lang and domain_queues:
            progressed = False
            for dom in NON_WIKI_DOMAINS:
                if len(chosen) >= per_lang:
                    break
                q = domain_queues.get(dom)
                if not q:
                    continue
                doc_id = q.pop()
                if doc_id in used_docs:
                    continue
                used_docs.add(doc_id)
                cands = sorted(by_domain_doc[dom][doc_id], key=lambda x: score_paragraph(x["text"], lang), reverse=True)
                chosen.append(cands[0])
                progressed = True
                if not q:
                    del domain_queues[dom]
            if not progressed:
                break

        audit.extend(chosen)
    return audit


def verify_and_report(
    records: list[dict[str, Any]],
    audit_records: list[dict[str, Any]],
    exclusions: ExclusionIndex,
    langs: list[str],
    target_per_lang: int,
    audit_per_lang: int,
) -> bool:
    print("\n=== CORPUS V3 VERIFICATION REPORT ===")
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lang[r["lang"]].append(r)

    header = (
        f"{'Lang':<5} {'Total':>5} {'Docs':>5} {'Src':>5} {'Univ':>5} {'Book':>5} "
        f"{'Voy':>5} {'News':>5} {'Wiki':>5} {'NonWiki%':>8} {'Quote%':>7} {'LowCom%':>8} {'MedChr':>7}"
    )
    print(header)
    print("-" * len(header))

    bad_chars = 0
    surrogate_count = 0
    overlap_doc_ids = 0
    overlap_texts = 0
    overlap_prefixes = 0
    overlap_titles = 0
    dup_texts = 0
    seen_texts: set[str] = set()
    all_langs_hit_target = True

    for lang in langs:
        rows = by_lang.get(lang, [])
        if len(rows) != target_per_lang:
            all_langs_hit_target = False
        docs = {r["doc_id"] for r in rows}
        dom = defaultdict(int)
        quote_hits = 0
        low_comma_hits = 0
        for r in rows:
            d = r["source_domain"]
            dom[d] += 1
            txt = r["text"]
            title = r["title"]
            if any(bad in txt for bad in ("|", "==", "\t")):
                bad_chars += 1
            if has_lone_surrogate(txt):
                surrogate_count += 1
            ck = canonicalize_doc_id(r["doc_id"])
            if r["doc_id"] in exclusions.raw_doc_ids or (ck and ck in exclusions.canon_doc_keys):
                overlap_doc_ids += 1
            nt = normalize_text_for_dedup(txt)
            if nt in exclusions.norm_texts:
                overlap_texts += 1
            if len(nt) >= 60 and nt[:60] in exclusions.prefixes60:
                overlap_prefixes += 1
            if normalize_title(title) in exclusions.titles:
                overlap_titles += 1
            if nt in seen_texts:
                dup_texts += 1
            seen_texts.add(nt)
            if QUOTE_CHARS_RE.search(txt):
                quote_hits += 1
            if is_low_comma_long_clause(txt, lang):
                low_comma_hits += 1

        non_wiki = len(rows) - dom["wikipedia"]
        non_wiki_pct = (100.0 * non_wiki / len(rows)) if rows else 0.0
        quote_pct = (100.0 * quote_hits / len(rows)) if rows else 0.0
        low_comma_pct = (100.0 * low_comma_hits / len(rows)) if rows else 0.0
        med_chr = statistics.median([len(r["text"]) for r in rows]) if rows else 0.0
        print(
            f"{lang:<5} {len(rows):>5} {len(docs):>5} "
            f"{dom['wikisource']:>5} {dom['wikiversity']:>5} {dom['wikibooks']:>5} "
            f"{dom['wikivoyage']:>5} {dom['wikinews']:>5} {dom['wikipedia']:>5} "
            f"{non_wiki_pct:>7.1f}% {quote_pct:>6.1f}% {low_comma_pct:>7.1f}% {med_chr:>7.1f}"
        )

    total_non_wiki = sum(1 for r in records if r["source_domain"] != "wikipedia")
    overall_non_wiki_pct = 100.0 * total_non_wiki / max(len(records), 1)
    print("-" * len(header))
    print(f"Total records:          {len(records)} (expected {target_per_lang * len(langs)})")
    print(f"Total distinct docs:    {len({r['doc_id'] for r in records})}")
    print(f"Overall non-Wikipedia:  {total_non_wiki}/{len(records)} ({overall_non_wiki_pct:.1f}%)")
    print(f"Bad chars (|,==,\\t):    {bad_chars}")
    print(f"Lone surrogates:        {surrogate_count}")
    print(f"Internal duplicates:    {dup_texts}")
    print(f"Excluded doc_id hits:   {overlap_doc_ids}")
    print(f"Excluded text overlaps: {overlap_texts}")
    print(f"Excluded 60ch overlaps: {overlap_prefixes}")
    print(f"Excluded title overlap: {overlap_titles}")

    audit_non_wiki = sum(1 for r in audit_records if r["source_domain"] != "wikipedia")
    audit_docs = len({r["doc_id"] for r in audit_records})
    expected_audit = audit_per_lang * len(langs)
    print(
        f"Audit slice:            {len(audit_records)}/{expected_audit} records, "
        f"{audit_docs} distinct docs, {audit_non_wiki} non-Wikipedia"
    )

    return (
        all_langs_hit_target
        and overall_non_wiki_pct >= 75.0
        and bad_chars == 0
        and surrogate_count == 0
        and dup_texts == 0
        and overlap_doc_ids == 0
        and overlap_texts == 0
        and overlap_prefixes == 0
        and overlap_titles == 0
        and len(audit_records) == expected_audit
        and audit_docs == expected_audit
        and audit_non_wiki == expected_audit
    )


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Fetch multi-register 9-language Phase 3 corpus.")
    parser.add_argument("--output", type=Path, default=repo_root / "data" / "raw_corpus_v3.jsonl")
    parser.add_argument("--audit-output", type=Path, default=repo_root / "data" / "audit_v3_90.jsonl")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional per-lang resume checkpoint dir")
    parser.add_argument("--langs", nargs="+", default=list(LANGS))
    parser.add_argument("--target-per-lang", type=int, default=700)
    parser.add_argument("--min-docs", type=int, default=100)
    parser.add_argument("--max-per-doc", type=int, default=6)
    parser.add_argument("--max-wiki-ratio", type=float, default=0.20)
    parser.add_argument("--audit-per-lang", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.65, help="Global minimum interval between API requests (seconds)")
    parser.add_argument("--workers", type=int, default=9, help="Concurrent language worker threads")
    parser.add_argument("--seed", type=int, default=202603)
    args = parser.parse_args(argv)

    exclude_paths = [
        repo_root / "data" / "raw_corpus.jsonl",
        repo_root / "data" / "raw_corpus_v2.jsonl",
        repo_root / "data" / "train.jsonl",
        repo_root / "data" / "val.jsonl",
        repo_root / "data" / "test.jsonl",
        repo_root / "data" / "train_v2.jsonl",
        repo_root / "data" / "val_v2.jsonl",
        repo_root / "data" / "test_v2.jsonl",
        repo_root / "phase1" / "tier1_seed_golden.jsonl",
        repo_root / "phase1" / "tier1_seed_raw.jsonl",
    ]
    exclusions = load_exclusions(exclude_paths)
    print(
        f"Loaded exclusions: {len(exclusions.raw_doc_ids)} raw doc_ids, "
        f"{len(exclusions.canon_doc_keys)} canonical doc keys, "
        f"{len(exclusions.titles)} titles, {len(exclusions.norm_texts)} texts, "
        f"{len(exclusions.prefixes60)} 60-char prefixes.",
        flush=True,
    )
    print(
        f"Fetching {args.target_per_lang} paras/lang across {len(args.langs)} langs "
        f"(min_docs={args.min_docs}, max_per_doc={args.max_per_doc}, "
        f"max_wiki_ratio={args.max_wiki_ratio:.2f}, delay={args.delay}s, workers={args.workers})",
        flush=True,
    )

    pacer = GlobalPacer(min_interval=args.delay)
    t0 = time.monotonic()
    results_by_lang: dict[str, list[dict[str, Any]]] = {}

    with ThreadPoolExecutor(max_workers=min(args.workers, len(args.langs))) as pool:
        futs = {
            pool.submit(
                fetch_language_corpus,
                lang,
                args.target_per_lang,
                args.min_docs,
                args.max_per_doc,
                args.max_wiki_ratio,
                exclusions,
                pacer,
                (args.checkpoint_dir / f"raw_corpus_v3_{lang}.jsonl") if args.checkpoint_dir else None,
            ): lang
            for lang in args.langs
        }
        for fut in as_completed(futs):
            lang = futs[fut]
            recs, st = fut.result()
            results_by_lang[lang] = recs
            print(
                f"[{lang}] DONE: {len(recs)} paras, {st['docs']} docs "
                f"(reqs={st['requests']}, 429s={st['retries_429']}, cache={st['from_cache']})",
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

    write_jsonl_atomic(args.output, all_records)
    write_jsonl_atomic(args.audit_output, audit_records)
    elapsed = time.monotonic() - t0
    print(
        f"\nWrote {len(all_records)} records to {args.output} and "
        f"{len(audit_records)} to {args.audit_output} in {elapsed:.1f}s",
        flush=True,
    )

    ok = verify_and_report(
        all_records,
        audit_records,
        exclusions,
        args.langs,
        args.target_per_lang,
        args.audit_per_lang,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
