#!/usr/bin/env python3
"""Fetch a clean, diverse 9-language Wikipedia paragraph corpus via MediaWiki Action API.

Stdlib only. Outputs UTF-8 LF JSONL with zero overlap against Tier 1 golden seed articles.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

USER_AGENT = "ChunkCorpusBuilder/1.0 (https://example.org; research)"

LANGS = ["en", "es", "fr", "ja", "ko", "de", "zh", "it", "pt"]

# Explicit Tier 1 golden seed titles to exclude across all languages (case-insensitive)
EXPLICIT_EXCLUDED_TITLES: Set[str] = {
    "sleep",
    "coffee",
    "typography",
    "bicycle",
    "memory",
    "图书馆",
    "圖書館",
    "文字",
    "咖啡",
    "记忆",
    "記憶",
    "自行车",
    "自行車",
    "コーヒー",
    "図書館",
    "自転車",
    "映画",
    "biblioteca",
    "bicicleta",
    "café",
    "cafe",
    "internet",
}

# Diverse curated article titles per language (none overlap with Tier 1 seed titles)
CURATED_TITLES: Dict[str, List[str]] = {
    "en": [
        "Photosynthesis", "Plate tectonics", "Roman Empire", "Renaissance", "Jazz",
        "Chess", "Origami", "Volcano", "Aurora", "Coral reef",
        "Symphony", "Bread", "Silk Road", "Industrial Revolution", "Impressionism",
        "Antarctica", "Rainforest", "Honeybee", "Octopus", "Mushroom",
        "Astronomy", "Cartography", "Architecture", "Porcelain", "Chocolate",
        "Tea", "Lighthouse", "Canal", "Bridge", "Glacier",
        "Linguistics", "Calligraphy", "Theatre", "Folklore", "Botany",
        "Meteorology", "Oceanography", "Archaeology", "Mathematics", "Music",
        "Opera", "Sculpture", "Fossil", "Desert", "Monsoon",
    ],
    "es": [
        "Fotosíntesis", "Tectónica de placas", "Imperio romano", "Renacimiento", "Jazz",
        "Ajedrez", "Origami", "Volcán", "Aurora polar", "Arrecife de coral",
        "Sinfonía", "Pan", "Ruta de la Seda", "Revolución Industrial", "Impresionismo",
        "Antártida", "Selva tropical", "Abeja", "Octopoda", "Hongo",
        "Astronomía", "Cartografía", "Arquitectura", "Porcelana", "Chocolate",
        "Té", "Faro", "Canal (ingeniería)", "Puente", "Glaciar",
        "Lingüística", "Caligrafía", "Teatro", "Folclore", "Botánica",
        "Meteorología", "Oceanografía", "Arqueología", "Matemáticas", "Música",
        "Ópera", "Escultura", "Fósil", "Desierto", "Monzón",
    ],
    "fr": [
        "Photosynthèse", "Tectonique des plaques", "Empire romain", "Renaissance", "Jazz",
        "Échecs", "Origami", "Volcan", "Aurore polaire", "Récif corallien",
        "Symphonie", "Pain", "Route de la soie", "Révolution industrielle", "Impressionnisme",
        "Antarctique", "Forêt tropicale", "Abeille", "Octopoda", "Champignon",
        "Astronomie", "Cartographie", "Architecture", "Porcelaine", "Chocolat",
        "Thé", "Phare", "Canal (voie d'eau)", "Pont", "Glacier",
        "Linguistique", "Calligraphie", "Théâtre", "Folklore", "Botanique",
        "Météorologie", "Océanographie", "Archéologie", "Mathématiques", "Musique",
        "Opéra", "Sculpture", "Fossile", "Désert", "Mousson",
    ],
    "ja": [
        "光合成", "プレートテクトニクス", "ローマ帝国", "ルネサンス", "ジャズ",
        "チェス", "折り紙", "火山", "オーロラ", "サンゴ礁",
        "交響曲", "パン", "シルクロード", "産業革命", "印象派",
        "南極大陸", "熱帯雨林", "ミツバチ", "タコ", "キノコ",
        "天文学", "地図学", "建築", "磁器", "チョコレート",
        "茶", "灯台", "運河", "橋", "氷河",
        "言語学", "書道", "演劇", "民話", "植物学",
        "気象学", "海洋学", "考古学", "数学", "音楽",
        "オペラ", "彫刻", "化石", "砂漠", "モンスーン",
    ],
    "ko": [
        "광합성", "판 구조론", "로마 제국", "르네상스", "재즈",
        "체스", "종이접기", "화산", "오로라", "산호초",
        "교향곡", "빵", "비단길", "산업 혁명", "인상주의",
        "남극", "열대 우림", "꿀벌", "문어", "버섯",
        "천문학", "지도학", "건축", "자기", "초콜릿",
        "차 (음료)", "등대", "운하", "교량", "빙하",
        "언어학", "서예", "연극", "민속", "식물학",
        "기상학", "해양학", "고고학", "수학", "음악",
        "오페라", "조각", "화석", "사막", "계절풍",
    ],
    "de": [
        "Photosynthese", "Plattentektonik", "Römisches Reich", "Renaissance", "Jazz",
        "Schach", "Origami", "Vulkan", "Polarlicht", "Korallenriff",
        "Sinfonie", "Brot", "Seidenstraße", "Industrielle Revolution", "Impressionismus",
        "Antarktika", "Tropischer Regenwald", "Honigbienen", "Kraken", "Pilze",
        "Astronomie", "Kartografie", "Architektur", "Porzellan", "Schokolade",
        "Tee", "Leuchtturm", "Kanal (Wasserbau)", "Brücke", "Gletscher",
        "Linguistik", "Kalligrafie", "Theater", "Folklore", "Botanik",
        "Meteorologie", "Ozeanografie", "Archäologie", "Mathematik", "Musik",
        "Oper", "Bildhauerei", "Fossil", "Wüste", "Monsun",
    ],
    "zh": [
        "光合作用", "板块构造论", "罗马帝国", "文艺复兴", "爵士乐",
        "国际象棋", "折纸", "火山", "极光", "珊瑚礁",
        "交响曲", "面包", "丝绸之路", "工业革命", "印象派",
        "南极洲", "热带雨林", "蜜蜂", "章鱼", "蘑菇",
        "天文学", "地图学", "建筑", "瓷器", "巧克力",
        "茶", "灯塔", "运河", "桥", "冰川",
        "语言学", "书法", "戏剧", "民俗", "植物学",
        "气象学", "海洋学", "考古学", "数学", "音乐",
        "歌剧", "雕塑", "化石", "沙漠", "季风",
    ],
    "it": [
        "Fotosintesi clorofilliana", "Tettonica delle placche", "Impero romano", "Rinascimento", "Jazz",
        "Scacchi", "Origami", "Vulcano", "Aurora polare", "Barriera corallina",
        "Sinfonia", "Pane", "Via della seta", "Rivoluzione industriale", "Impressionismo",
        "Antartide", "Foresta pluviale", "Ape", "Octopoda", "Fungo",
        "Astronomia", "Cartografia", "Architettura", "Porcellana", "Cioccolato",
        "Tè", "Faro", "Canale (idraulica)", "Ponte", "Ghiacciaio",
        "Linguistica", "Calligrafia", "Teatro", "Folclore", "Botanica",
        "Meteorologia", "Oceanografia", "Archeologia", "Matematica", "Musica",
        "Opera", "Scultura", "Fossile", "Deserto", "Monsone",
    ],
    "pt": [
        "Fotossíntese", "Tectónica de placas", "Império Romano", "Renascimento", "Jazz",
        "Xadrez", "Origami", "Vulcão", "Aurora polar", "Recife de coral",
        "Sinfonia", "Pão", "Rota da Seda", "Revolução Industrial", "Impressionismo",
        "Antártida", "Floresta tropical", "Abelha", "Polvo", "Cogumelo",
        "Astronomia", "Cartografia", "Arquitetura", "Porcelana", "Chocolate",
        "Chá", "Farol", "Canal", "Ponte", "Glaciar",
        "Linguística", "Caligrafia", "Teatro", "Folclore", "Botânica",
        "Meteorologia", "Oceanografia", "Arqueologia", "Matemática", "Música",
        "Ópera", "Escultura", "Fóssil", "Deserto", "Monção",
    ],
}

# Back-matter section headings where we stop reading body prose
STOP_SECTIONS = {
    "references", "see also", "external links", "notes", "further reading",
    "bibliography", "sources", "citations", "footnotes", "gallery",
    "referencias", "véase también", "enlaces externos", "notas", "bibliografía",
    "lecturas recomendadas", "galería", "notas y referencias", "fuentes",
    "voir aussi", "références", "liens externes", "notes et références",
    "bibliographie", "annexes", "sources et références", "galerie",
    "関連項目", "脚注", "参考文献", "外部リンク", "出典", "ギャラリー", "読書案内",
    "각주", "참고 문헌", "같이 보기", "외부 링크", "주석", "더 읽기", "갤러리",
    "einzelnachweise", "siehe auch", "literatur", "weblinks", "anmerkungen",
    "quellen", "galerie", "hinweise", "belege",
    "参见", "参看", "参考文献", "参考资料", "外部链接", "注释", "延伸阅读", "图库", "来源",
    "參見", "參考文獻", "參考資料", "外部連結", "注釋", "延伸閱讀", "來源",
    "note", "bibliografia", "voci correlate", "collegamenti esterni", "altri progetti",
    "fonti", "galleria", "approfondimenti",
    "referências", "ver também", "ligações externas", "notas", "bibliografia",
    "leitura adicional", "fontes", "galeria",
}

ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff\u200c\u200d]")
MULTISPACE_RE = re.compile(r" {2,}")
# Remove stray spaces between CJK / Japanese / fullwidth characters (lead-bold artifacts)
CJK_SPACE_RE = re.compile(
    r"(?<=[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef])"
    r" +"
    r"(?=[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef])"
)
HEADER_RE = re.compile(r"^={2,}\s*(.*?)\s*={2,}$")
URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
JUNK_RE = re.compile(
    r"(\bISBN\b|\bISSN\b|\bDOI\s*:|\bdoi\s*:|\bPMID\b|\barXiv\s*:|"
    r"\[citation needed\]|\{\\displaystyle|\\displaystyle|\\frac\{|\\sum_|\\int_|"
    r"\\begin\{|<math|</math>|<ref|</ref>|\{\{|\}\}|-\{|\}-|↑)",
    re.IGNORECASE,
)
SENTENCE_END_RE = re.compile(r"[.!?。！？…]")
LIST_START_RE = re.compile(r"^[\*\-•·‣#]\s+")
# Common disambiguation / stub indicators in lead text
DISAMBIG_RE = re.compile(
    r"(may refer to:|puede referirse a:|peut désigner\s*:|kann bedeuten:|"
    r"può riferirsi a:|pode referir-se a:|은 다음을 가리킨다|의 다른 뜻は|"
    r"の曖昧さ回避|可以指：|可以指:|消歧义)",
    re.IGNORECASE,
)


def load_excluded_seeds(seed_path: Path) -> Tuple[Set[str], Set[str]]:
    """Load titles and exact texts from phase1/tier1_seed_raw.jsonl."""
    titles = set(EXPLICIT_EXCLUDED_TITLES)
    texts: Set[str] = set()
    if seed_path.exists():
        with seed_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                src = obj.get("source", "")
                if src.startswith("Wikipedia: "):
                    t = src[len("Wikipedia: "):].strip()
                    if t:
                        titles.add(t.lower())
                        titles.add(unicodedata.normalize("NFC", t).lower())
                txt = obj.get("text", "").strip()
                if txt:
                    texts.add(txt)
    return titles, texts


def has_lone_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def clean_paragraph(raw: str, lang: str) -> str:
    """Normalize whitespace and fix Wikipedia artifacts for a candidate paragraph."""
    if not raw:
        return ""
    s = ZERO_WIDTH_RE.sub("", raw)
    s = s.replace("\xa0", " ").replace("\r", " ").replace("\n", " ")
    s = MULTISPACE_RE.sub(" ", s).strip()
    if lang in ("zh", "ja"):
        s = CJK_SPACE_RE.sub("", s)
    s = MULTISPACE_RE.sub(" ", s).strip()
    return s


def is_valid_paragraph(text: str, lang: str) -> bool:
    """Apply strict quality, junk, and length filters."""
    if not text:
        return False
    if has_lone_surrogate(text):
        return False
    if "|" in text or "==" in text or "\t" in text:
        return False
    if URL_RE.search(text):
        return False
    if JUNK_RE.search(text):
        return False
    if DISAMBIG_RE.search(text):
        return False
    if LIST_START_RE.match(text):
        return False
    if text.endswith(":"):
        return False
    # Reject bare brackets leftover from templates or malformed wiki links
    if "[[" in text or "]]" in text:
        return False
    # Require sentence-ending punctuation
    if not SENTENCE_END_RE.search(text):
        return False
    # Check length bounds per language
    if lang in ("zh", "ja"):
        n = len(text)
        if n < 50 or n > 240:
            return False
        # Require reasonable ratio of CJK/kana characters so we don't keep Latin tables/refs
        cjk_count = sum(
            1 for c in text
            if ("\u3040" <= c <= "\u30ff") or ("\u3400" <= c <= "\u9fff")
        )
        if cjk_count / max(n, 1) < 0.45:
            return False
        # For zh, avoid overly Traditional-only snippets if conversion missed something
        # (variant=zh-cn already handles conversion reliably.)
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
    # Reject lines with excessive bracketed footnotes like [1][2][3]
    if len(re.findall(r"\[\d+\]", text)) >= 2:
        return False
    # Reject lines with abnormal math/symbol density
    sym_count = sum(1 for c in text if c in "=+<>{}^_\\~@#$%*")
    if sym_count >= 3:
        return False
    return True


def extract_paragraphs_from_text(extract: str, lang: str) -> List[str]:
    """Split a plaintext MediaWiki extract into clean reading paragraphs, stopping at back-matter."""
    if not extract:
        return []
    out: List[str] = []
    # MediaWiki explaintext separates paragraphs and section headers with newlines.
    lines = extract.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        m = HEADER_RE.match(stripped)
        if m:
            sec = m.group(1).strip().lower()
            if sec in STOP_SECTIONS:
                break
            continue
        # Skip sub-headings that are very short lines without punctuation
        cleaned = clean_paragraph(stripped, lang)
        if is_valid_paragraph(cleaned, lang):
            out.append(cleaned)
    return out


class WikiClient:
    """Polite MediaWiki Action API client with fixed delay and retry/backoff."""

    def __init__(self, delay: float = 0.8, timeout: float = 25.0):
        self.delay = delay
        self.timeout = timeout
        self._last_req = 0.0

    def get_json(self, lang: str, params: Dict[str, str], max_retries: int = 4) -> Dict:
        base_url = f"https://{lang}.wikipedia.org/w/api.php"
        q = dict(params)
        q.setdefault("format", "json")
        q.setdefault("formatversion", "2")
        if lang == "zh":
            q.setdefault("variant", "zh-cn")
        url = f"{base_url}?{urllib.parse.urlencode(q)}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

        for attempt in range(1, max_retries + 1):
            elapsed = time.monotonic() - self._last_req
            if self._last_req > 0 and elapsed < self.delay:
                time.sleep(self.delay - elapsed)
            try:
                self._last_req = time.monotonic()
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read().decode("utf-8")
                    return json.loads(data)
            except urllib.error.HTTPError as e:
                if e.code in (429, 502, 503, 504) and attempt < max_retries:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else (2.0 ** attempt)
                    print(f"  [{lang}] HTTP {e.code}, backing off {wait:.1f}s (attempt {attempt}/{max_retries})", flush=True)
                    time.sleep(wait)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                if attempt < max_retries:
                    wait = 2.0 ** attempt
                    print(f"  [{lang}] Error {e}, retrying in {wait:.1f}s (attempt {attempt}/{max_retries})", flush=True)
                    time.sleep(wait)
                    continue
                raise
        return {}


def is_excluded_title(title: str, excluded_titles: Set[str]) -> bool:
    t_norm = unicodedata.normalize("NFC", title).strip().lower()
    return t_norm in excluded_titles or title.strip().lower() in excluded_titles


def fetch_language(
    client: WikiClient,
    lang: str,
    target_paragraphs: int,
    min_docs: int,
    max_per_doc: int,
    excluded_titles: Set[str],
    excluded_texts: Set[str],
    seen_texts: Set[str],
) -> List[Dict]:
    """Fetch clean paragraphs for one language from curated titles + random fallback."""
    titles = list(CURATED_TITLES.get(lang, []))
    records: List[Dict] = []
    doc_counts: Dict[int, int] = defaultdict(int)
    doc_titles: Dict[int, str] = {}
    fetched_full_pageids: Set[int] = set()
    fetched_full_titles: Set[str] = set()

    def add_paragraphs(page: Dict, paras: List[str]) -> int:
        pageid = page.get("pageid")
        title = (page.get("title") or "").strip()
        if not pageid or not title or page.get("missing"):
            return 0
        if is_excluded_title(title, excluded_titles):
            return 0
        doc_titles[pageid] = title
        added = 0
        for p in paras:
            if len(records) >= target_paragraphs and len(doc_counts) >= min_docs:
                break
            if doc_counts[pageid] >= max_per_doc:
                break
            if p in seen_texts or p in excluded_texts:
                continue
            seen_texts.add(p)
            doc_counts[pageid] += 1
            records.append({
                "doc_id": f"wiki-{lang}-{pageid}",
                "lang": lang,
                "source": f"Wikipedia: {title}",
                "text": p,
                "_pageid": pageid,
                "_title": title,
            })
            added += 1
        return added

    # Step 1: Fetch intros in batches of 20 for quick doc_id diversity
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        if not batch:
            continue
        try:
            data = client.get_json(lang, {
                "action": "query",
                "titles": "|".join(batch),
                "redirects": "1",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "exlimit": "20",
            })
        except Exception as e:
            print(f"  [{lang}] intro batch failed: {e}", flush=True)
            continue
        pages = data.get("query", {}).get("pages", [])
        for page in pages:
            title = (page.get("title") or "").strip()
            if not title or page.get("missing") or is_excluded_title(title, excluded_titles):
                continue
            extract = page.get("extract", "")
            paras = extract_paragraphs_from_text(extract, lang)
            add_paragraphs(page, paras)

    print(
        f"  [{lang}] after intro batches: {len(records)} paras, {len(doc_counts)} docs",
        flush=True,
    )

    # Step 2: Fetch full plaintext extracts for curated titles until target reached
    for title in titles:
        if len(records) >= target_paragraphs and len(doc_counts) >= min_docs:
            break
        if is_excluded_title(title, excluded_titles):
            continue
        if title.lower() in fetched_full_titles:
            continue
        # If we already maxed out this doc from its intro, skip
        already_maxed = any(
            t.lower() == title.lower() and doc_counts[pid] >= max_per_doc
            for pid, t in doc_titles.items()
        )
        if already_maxed:
            continue
        fetched_full_titles.add(title.lower())
        try:
            data = client.get_json(lang, {
                "action": "query",
                "titles": title,
                "redirects": "1",
                "prop": "extracts",
                "explaintext": "1",
            })
        except Exception as e:
            print(f"  [{lang}] full fetch '{title}' failed: {e}", flush=True)
            continue
        pages = data.get("query", {}).get("pages", [])
        for page in pages:
            pid = page.get("pageid")
            ptitle = (page.get("title") or "").strip()
            if not pid or not ptitle or page.get("missing"):
                continue
            if pid in fetched_full_pageids or is_excluded_title(ptitle, excluded_titles):
                continue
            fetched_full_pageids.add(pid)
            fetched_full_titles.add(ptitle.lower())
            paras = extract_paragraphs_from_text(page.get("extract", ""), lang)
            add_paragraphs(page, paras)

    print(
        f"  [{lang}] after curated full extracts: {len(records)} paras, {len(doc_counts)} docs",
        flush=True,
    )

    # Step 3: Fallback — random non-stub intros if still below target or min_docs
    random_rounds = 0
    while (len(records) < target_paragraphs or len(doc_counts) < min_docs) and random_rounds < 15:
        random_rounds += 1
        try:
            data = client.get_json(lang, {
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
        except Exception as e:
            print(f"  [{lang}] random batch {random_rounds} failed: {e}", flush=True)
            continue
        pages = data.get("query", {}).get("pages", [])
        added_this_round = 0
        for page in pages:
            if len(records) >= target_paragraphs and len(doc_counts) >= min_docs:
                break
            ptitle = (page.get("title") or "").strip()
            if not ptitle or is_excluded_title(ptitle, excluded_titles):
                continue
            paras = extract_paragraphs_from_text(page.get("extract", ""), lang)
            added_this_round += add_paragraphs(page, paras)
        print(
            f"  [{lang}] random round {random_rounds}: +{added_this_round} paras "
            f"(total {len(records)} paras, {len(doc_counts)} docs)",
            flush=True,
        )

    # Assign sequential IDs and strip internal helper fields
    final_records: List[Dict] = []
    for idx, rec in enumerate(records, start=1):
        final_records.append({
            "id": f"{lang}-{idx:04d}",
            "doc_id": rec["doc_id"],
            "lang": rec["lang"],
            "source": rec["source"],
            "text": rec["text"],
        })
    return final_records


def print_verification_report(
    records: List[Dict],
    excluded_titles: Set[str],
    excluded_texts: Set[str],
    langs: List[str],
) -> None:
    print("\n=== CORPUS VERIFICATION REPORT ===")
    by_lang: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_lang[r["lang"]].append(r)

    pipe_count = 0
    empty_count = 0
    overlap_titles: List[str] = []
    overlap_texts = 0
    surrogate_count = 0
    tab_count = 0
    header_count = 0
    seen_all_texts: Set[str] = set()
    dup_texts = 0

    print(
        f"{'Lang':<5} {'Paras':>6} {'Docs':>6} {'Unit':<6} {'Min':>5} {'Med':>6} {'Max':>5}"
    )
    print("-" * 46)
    for lang in langs:
        rows = by_lang.get(lang, [])
        docs = {r["doc_id"] for r in rows}
        if lang in ("zh", "ja"):
            lengths = [len(r["text"]) for r in rows]
            unit = "chars"
        elif lang == "ko":
            lengths = [len(r["text"].split()) for r in rows]
            unit = "eojeol"
        else:
            lengths = [len(r["text"].split()) for r in rows]
            unit = "words"
        if lengths:
            mn, md, mx = min(lengths), statistics.median(lengths), max(lengths)
        else:
            mn, md, mx = 0, 0, 0
        print(f"{lang:<5} {len(rows):>6} {len(docs):>6} {unit:<6} {mn:>5} {md:>6.1f} {mx:>5}")

        for r in rows:
            txt = r["text"]
            src = r["source"]
            title = src[len("Wikipedia: "):].strip() if src.startswith("Wikipedia: ") else src
            if not txt.strip():
                empty_count += 1
            if "|" in txt:
                pipe_count += 1
            if "==" in txt:
                header_count += 1
            if "\t" in txt:
                tab_count += 1
            if has_lone_surrogate(txt):
                surrogate_count += 1
            if is_excluded_title(title, excluded_titles):
                overlap_titles.append(f"{lang}:{title}")
            if txt in excluded_texts:
                overlap_texts += 1
            if txt in seen_all_texts:
                dup_texts += 1
            seen_all_texts.add(txt)

    print("-" * 46)
    print(f"Total paragraphs:      {len(records)}")
    print(f"Total distinct docs:   {len({r['doc_id'] for r in records})}")
    print(f"Empty texts:           {empty_count}")
    print(f"Contains '|':          {pipe_count}")
    print(f"Contains '==':         {header_count}")
    print(f"Contains '\\t':         {tab_count}")
    print(f"Lone surrogates:       {surrogate_count}")
    print(f"Duplicate texts:       {dup_texts}")
    print(f"Seed title overlaps:   {len(overlap_titles)} {overlap_titles[:10]}")
    print(f"Seed text overlaps:    {overlap_texts}")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Fetch 9-language Wikipedia paragraph corpus.")
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "raw_corpus.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--seed-file",
        type=Path,
        default=repo_root / "phase1" / "tier1_seed_raw.jsonl",
        help="Path to Tier 1 seed raw JSONL for zero-overlap exclusion",
    )
    parser.add_argument("--langs", nargs="+", default=LANGS, help="Languages to fetch")
    parser.add_argument("--target-per-lang", type=int, default=250, help="Target paragraphs per language")
    parser.add_argument("--min-docs", type=int, default=28, help="Minimum distinct doc_ids per language")
    parser.add_argument("--max-per-doc", type=int, default=9, help="Maximum paragraphs per article")
    parser.add_argument("--delay", type=float, default=0.8, help="Minimum delay in seconds between API requests")
    args = parser.parse_args()

    excluded_titles, excluded_texts = load_excluded_seeds(args.seed_file)
    print(f"Loaded {len(excluded_titles)} excluded seed titles and {len(excluded_texts)} excluded seed texts.", flush=True)
    print(f"Target: {args.target_per_lang} paras/lang, >= {args.min_docs} docs/lang, max {args.max_per_doc}/doc, delay {args.delay}s", flush=True)

    client = WikiClient(delay=args.delay)
    seen_texts: Set[str] = set()
    all_records: List[Dict] = []

    t0 = time.monotonic()
    for lang in args.langs:
        print(f"\n[{lang}] Fetching Wikipedia corpus...", flush=True)
        lt0 = time.monotonic()
        recs = fetch_language(
            client=client,
            lang=lang,
            target_paragraphs=args.target_per_lang,
            min_docs=args.min_docs,
            max_per_doc=args.max_per_doc,
            excluded_titles=excluded_titles,
            excluded_texts=excluded_texts,
            seen_texts=seen_texts,
        )
        all_records.extend(recs)
        print(f"[{lang}] Done: {len(recs)} paragraphs in {time.monotonic() - lt0:.1f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(all_records)} records to {args.output} in {time.monotonic() - t0:.1f}s")
    print_verification_report(all_records, excluded_titles, excluded_texts, args.langs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
