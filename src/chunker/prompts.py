from __future__ import annotations

from dataclasses import dataclass
import hashlib

from .schema import SUPPORTED_LANGS

BASE_PROMPT = """\
You are a linguistic reading-rhythm annotator. Segment the user's paragraph into natural, learner-friendly idea units by inserting boundary markers `|` and `||`.

Strict rules:
1. Verbatim copy: NEVER add, remove, normalize, or alter any character, punctuation, or whitespace from the input. Removing every `|` from your output must reproduce the input character-for-character.
2. Two boundary levels:
   - `|` (level 1): secondary idea-unit boundary inside a clause (roughly 3-7 words for spaced languages, or 5-14 characters for Chinese/Japanese).
   - `||` (level 2): major clause shift, main/subordinate boundary, semicolon boundary, AND every internal sentence-end boundary (`.`, `!`, `?`, `。`, `！`, `？`).
3. Exact placement: place `|` or `||` immediately AFTER the chunk's final character (including any trailing punctuation such as `,`, `.`, `;`, `:`, `!`, `?`, `)`, `]`, `」`, `”`), and BEFORE any following space. Never place a marker at the start or end of the paragraph. Never output `|||`.
4. Anti-Orphan Rule: never isolate a single article, preposition, conjunction, or bound particle as a standalone chunk, never leave an article dangling at the end of a chunk, never detach a bound particle to the start of the next chunk, and never split inside a word or Korean eojeol.
5. Output ONLY the marked paragraph text. No markdown code fences, no labels, no explanations."""


@dataclass(frozen=True, slots=True)
class FewShotExample:
    input_text: str
    marked_text: str


@dataclass(frozen=True, slots=True)
class LangPromptSpec:
    lang: str
    name: str
    note: str
    examples: tuple[FewShotExample, ...]


FEW_SHOT_BY_LANG: dict[str, LangPromptSpec] = {
    "en": LangPromptSpec(
        lang="en",
        name="English",
        note="Keep articles, prepositions, and subordinating conjunctions attached to the phrase they introduce.",
        examples=(
            FewShotExample(
                input_text=(
                    "Although the weather turned cold overnight, the hikers reached the summit "
                    "before sunrise and photographed the valley below. They rested briefly "
                    "before beginning the long descent."
                ),
                marked_text=(
                    "Although the weather turned cold overnight,|| the hikers reached the summit| "
                    "before sunrise| and photographed the valley below.|| They rested briefly| "
                    "before beginning the long descent."
                ),
            ),
            FewShotExample(
                input_text=(
                    "Chunk Reader highlights one idea unit at a time; this visual rhythm helps "
                    "learners follow complex sentences without altering the page layout."
                ),
                marked_text=(
                    "Chunk Reader highlights| one idea unit at a time;|| this visual rhythm| "
                    "helps learners follow complex sentences| without altering the page layout."
                ),
            ),
            FewShotExample(
                input_text=(
                    "Public libraries preserve printed books and digital archives for future "
                    "generations, while also offering quiet spaces for community study."
                ),
                marked_text=(
                    "Public libraries preserve| printed books and digital archives| for future "
                    "generations,|| while also offering quiet spaces| for community study."
                ),
            ),
        ),
    ),
    "es": LangPromptSpec(
        lang="es",
        name="Spanish",
        note="Keep articles (el, la, un), contractions (del, al), and prepositions attached to the following noun phrase.",
        examples=(
            FewShotExample(
                input_text=(
                    "Aunque la lluvia retrasó la salida del tren, los pasajeros llegaron a "
                    "tiempo para la reunión de la tarde. La estación estaba llena de viajeros "
                    "que buscaban información."
                ),
                marked_text=(
                    "Aunque la lluvia retrasó| la salida del tren,|| los pasajeros llegaron a "
                    "tiempo| para la reunión de la tarde.|| La estación estaba llena de viajeros| "
                    "que buscaban información."
                ),
            ),
            FewShotExample(
                input_text=(
                    "El aceite de oliva virgen extra constituye la base de la cocina "
                    "mediterránea, además de aportar grasas saludables que benefician el "
                    "sistema cardiovascular."
                ),
                marked_text=(
                    "El aceite de oliva virgen extra| constituye la base| de la cocina "
                    "mediterránea,|| además de aportar grasas saludables| que benefician el "
                    "sistema cardiovascular."
                ),
            ),
        ),
    ),
    "fr": LangPromptSpec(
        lang="fr",
        name="French",
        note="Never split across apostrophe elisions (l', d', qu') or leave articles and prepositions stranded at chunk end.",
        examples=(
            FewShotExample(
                input_text=(
                    "Bien que l'hiver soit rigoureux dans cette région, les habitants continuent "
                    "de fréquenter les marchés en plein air chaque dimanche. Les étals "
                    "proposent des fromages artisanaux et du pain encore chaud."
                ),
                marked_text=(
                    "Bien que l'hiver soit rigoureux| dans cette région,|| les habitants "
                    "continuent de fréquenter| les marchés en plein air| chaque dimanche.|| Les "
                    "étals proposent| des fromages artisanaux| et du pain encore chaud."
                ),
            ),
            FewShotExample(
                input_text=(
                    "La lecture par groupes de sens permet de comprendre un texte plus "
                    "rapidement; elle réduit également la fatigue visuelle sur les écrans "
                    "modernes."
                ),
                marked_text=(
                    "La lecture par groupes de sens| permet de comprendre| un texte plus "
                    "rapidement;|| elle réduit également| la fatigue visuelle| sur les écrans "
                    "modernes."
                ),
            ),
        ),
    ),
    "ja": LangPromptSpec(
        lang="ja",
        name="Japanese",
        note="Keep particles (は・が・を・に・で・と・の・へ・も・や) attached to the end of the preceding phrase, never at the start of the next chunk.",
        examples=(
            FewShotExample(
                input_text=(
                    "日本の鉄道は定時運行の精度が高く、通勤や通学だけでなく観光の移動手段としても"
                    "広く利用されている。近年は多言語の案内表示も増え、海外からの旅行者にとって"
                    "さらに使いやすくなった。"
                ),
                marked_text=(
                    "日本の鉄道は|定時運行の精度が高く、||通勤や通学だけでなく|観光の移動手段としても|"
                    "広く利用されている。||近年は|多言語の案内表示も増え、||海外からの旅行者にとって|"
                    "さらに使いやすくなった。"
                ),
            ),
            FewShotExample(
                input_text=(
                    "文章を意味のまとまりごとに区切って読むと、長い文でも構造を素早く把握でき、"
                    "内容の理解が深まる。"
                ),
                marked_text=(
                    "文章を|意味のまとまりごとに|区切って読むと、||長い文でも|構造を素早く把握でき、||"
                    "内容の理解が深まる。"
                ),
            ),
        ),
    ),
    "ko": LangPromptSpec(
        lang="ko",
        name="Korean",
        note="Place boundaries strictly at spaces between eojeols; never split a noun from its attached particle (은/는/이/가/을/를/에/에서).",
        examples=(
            FewShotExample(
                input_text=(
                    "아침에 비가 많이 내렸지만 오후에는 하늘이 맑게 개어 산책하기 좋은 날씨가 "
                    "되었다. 공원에는 가족 단위 방문객들이 모여 여유로운 시간을 보냈다."
                ),
                marked_text=(
                    "아침에 비가 많이 내렸지만|| 오후에는 하늘이 맑게 개어| 산책하기 좋은 날씨가 "
                    "되었다.|| 공원에는 가족 단위 방문객들이 모여| 여유로운 시간을 보냈다."
                ),
            ),
            FewShotExample(
                input_text=(
                    "문장을 의미 단위로 나누어 읽으면 복잡한 구조도 쉽게 파악할 수 있으며, "
                    "외국어 독해 속도를 자연스럽게 높일 수 있다."
                ),
                marked_text=(
                    "문장을 의미 단위로| 나누어 읽으면|| 복잡한 구조도 쉽게 파악할 수 있으며,|| "
                    "외국어 독해 속도를| 자연스럽게 높일 수 있다."
                ),
            ),
        ),
    ),
    "de": LangPromptSpec(
        lang="de",
        name="German",
        note="Respect comma-separated subordinate clauses with `||` and keep articles (der, die, das, ein) and prepositions attached to their noun phrases.",
        examples=(
            FewShotExample(
                input_text=(
                    "Obwohl der Zug wegen eines Unwetters Verspätung hatte, erreichten die "
                    "Reisenden den Anschluss noch rechtzeitig. Am nächsten Morgen begann die "
                    "Konferenz pünktlich im großen Saal."
                ),
                marked_text=(
                    "Obwohl der Zug| wegen eines Unwetters| Verspätung hatte,|| erreichten die "
                    "Reisenden| den Anschluss noch rechtzeitig.|| Am nächsten Morgen| begann die "
                    "Konferenz pünktlich| im großen Saal."
                ),
            ),
            FewShotExample(
                input_text=(
                    "Öffentliche Bibliotheken bieten nicht nur kostenlosen Zugang zu Büchern, "
                    "sondern stellen auch ruhige Arbeitsplätze und digitale Medien zur Verfügung."
                ),
                marked_text=(
                    "Öffentliche Bibliotheken bieten| nicht nur kostenlosen Zugang| zu Büchern,|| "
                    "sondern stellen auch ruhige Arbeitsplätze| und digitale Medien zur Verfügung."
                ),
            ),
        ),
    ),
    "zh": LangPromptSpec(
        lang="zh",
        name="Chinese (Simplified)",
        note="Keep bound particles (的、了、着、过、得、地) attached to the preceding phrase and avoid 2-3 character fragments unless structurally necessary.",
        examples=(
            FewShotExample(
                input_text=(
                    "虽然清晨的海风带着一丝凉意，但沿着海岸线慢跑的市民依然络绎不绝。太阳升起后，"
                    "金色阳光洒在海面上，整个港湾显得格外宁静。"
                ),
                marked_text=(
                    "虽然清晨的海风|带着一丝凉意，||但沿着海岸线慢跑的市民|依然络绎不绝。||"
                    "太阳升起后，|金色阳光洒在海面上，||整个港湾显得格外宁静。"
                ),
            ),
            FewShotExample(
                input_text=(
                    "按意群切分阅读材料能够减轻工作记忆负担，使读者在面对长难句时更顺畅地把握主干与逻辑。"
                ),
                marked_text=(
                    "按意群切分阅读材料|能够减轻工作记忆负担，||使读者在面对长难句时|"
                    "更顺畅地把握主干与逻辑。"
                ),
            ),
        ),
    ),
    "it": LangPromptSpec(
        lang="it",
        name="Italian",
        note="Keep articulated prepositions (del, alla, nel), articles, and apostrophe elisions (l', dell') intact with the following noun.",
        examples=(
            FewShotExample(
                input_text=(
                    "Sebbene il centro storico sia chiuso al traffico privato, i visitatori "
                    "possono esplorare facilmente le piazze principali a piedi. Lungo le vie "
                    "laterali si trovano piccole librerie e botteghe artigiane."
                ),
                marked_text=(
                    "Sebbene il centro storico| sia chiuso al traffico privato,|| i visitatori "
                    "possono esplorare facilmente| le piazze principali a piedi.|| Lungo le vie "
                    "laterali| si trovano piccole librerie| e botteghe artigiane."
                ),
            ),
            FewShotExample(
                input_text=(
                    "Leggere per unità di significato aiuta a cogliere la struttura della frase "
                    "senza interrompere il ritmo naturale della comprensione."
                ),
                marked_text=(
                    "Leggere per unità di significato| aiuta a cogliere| la struttura della frase|| "
                    "senza interrompere il ritmo naturale| della comprensione."
                ),
            ),
        ),
    ),
    "pt": LangPromptSpec(
        lang="pt",
        name="Portuguese",
        note="Keep articles (o, a, um, uma) and contractions (do, da, no, na, pelo) attached to the phrase they introduce.",
        examples=(
            FewShotExample(
                input_text=(
                    "Embora a tempestade tenha derrubado algumas árvores no parque, as equipes "
                    "municipais liberaram as trilhas ainda durante a manhã. No fim da tarde, "
                    "os moradores voltaram a caminhar perto do lago."
                ),
                marked_text=(
                    "Embora a tempestade| tenha derrubado algumas árvores| no parque,|| as "
                    "equipes municipais| liberaram as trilhas| ainda durante a manhã.|| No fim "
                    "da tarde,| os moradores voltaram a caminhar| perto do lago."
                ),
            ),
            FewShotExample(
                input_text=(
                    "A leitura por blocos de sentido facilita a compreensão de períodos longos "
                    "e reduz o esforço necessário para acompanhar textos técnicos."
                ),
                marked_text=(
                    "A leitura por blocos de sentido| facilita a compreensão| de períodos longos|| "
                    "e reduz o esforço necessário| para acompanhar textos técnicos."
                ),
            ),
        ),
    ),
}


def render_prompt(lang: str, text: str) -> tuple[str, str]:
    if lang not in FEW_SHOT_BY_LANG:
        raise ValueError(f"unsupported language {lang!r}; expected one of {SUPPORTED_LANGS}")
    spec = FEW_SHOT_BY_LANG[lang]
    lines = [
        BASE_PROMPT,
        "",
        f"Language: {spec.name} (`{spec.lang}`). {spec.note}",
        "",
        "Examples:",
    ]
    for idx, ex in enumerate(spec.examples, start=1):
        lines.append(f"Example {idx} Input:")
        lines.append(ex.input_text)
        lines.append(f"Example {idx} Output:")
        lines.append(ex.marked_text)
        lines.append("")
    system_prompt = "\n".join(lines).rstrip()
    return system_prompt, text


def prompt_sha256(lang: str) -> str:
    system_prompt, _ = render_prompt(lang, "")
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
