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


ALT_MARKER_L1 = "⟪1⟫"
ALT_MARKER_L2 = "⟪2⟫"


def _build_base_prompt_v4(use_alt_delimiters: bool) -> str:
    m1 = ALT_MARKER_L1 if use_alt_delimiters else "|"
    m2 = ALT_MARKER_L2 if use_alt_delimiters else "||"
    if use_alt_delimiters:
        strip_rule = (
            f"Removing every `{m1}` and `{m2}` from your output must reproduce the input "
            "character-for-character. The input contains literal `|` characters; keep every "
            f"literal `|` untouched and NEVER use `|` as a boundary marker—use ONLY `{m1}` and `{m2}`."
        )
        no_triple = f"Never place adjacent markers like `{m1}{m2}` or `{m1}{m1}`."
    else:
        strip_rule = (
            "Removing every `|` from your output must reproduce the input character-for-character."
        )
        no_triple = "Never output `|||`."

    return f"""\
You are a linguistic reading-rhythm annotator. Segment the user's paragraph into natural, learner-friendly idea units by inserting boundary markers `{m1}` and `{m2}`.

Strict rules:
1. Verbatim copy: NEVER add, remove, normalize, or alter any character, punctuation, or whitespace from the input. {strip_rule} When spaces appear around embedded English terms inside Chinese or Japanese text (for example `だけ unit`), preserve those spaces verbatim after the marker (`だけ{m1} unit`, NEVER drop the space).
2. Two boundary levels:
   - `{m1}` (level 1): secondary idea-unit boundary inside a clause (roughly 3-7 words for spaced languages, 3-6 eojeols for Korean, or 8-18 characters for Chinese/Japanese).
   - `{m2}` (level 2): major clause shift, main/subordinate boundary, semicolon boundary, AND every internal sentence-end boundary (`.`, `!`, `?`, `。`, `！`, `？`).
3. Exact placement: place `{m1}` or `{m2}` immediately AFTER the chunk's final character (including any trailing punctuation such as `,`, `.`, `;`, `:`, `!`, `?`, `)`, `]`, `」`, `”`, `—`), and BEFORE any following space or newline. Never place a marker at the start or end of the paragraph. {no_triple}
4. Anti-Orphan Rule: never isolate a single article, preposition, conjunction, or bound particle as a standalone chunk, never leave an article dangling at the end of a chunk, never detach a bound particle to the start of the next chunk, and never split inside a word or Korean eojeol.
5. Mixed-Text Rule: A language or script switch (`CJK/Hangul <-> Latin`, `es/fr <-> en`) is NOT automatically a boundary. Treat embedded foreign terms as ordinary words inside the surrounding syntactic phrase. NEVER split a foreign term from its attached particle or matrix phrase (for example, never `Transformer{m1}的`, `architecture{m1}의`, `这篇{m1}paper`, `model{m1}이`, or `git gc{m1}来`).
6. Chinese/Japanese L1 vs L2 Calibration: In Chinese and Japanese prose, reserve `{m2}` (level 2) for sentence ends (`。`, `！`, `？`), major topic/clause turns (such as `但`, `然而`, `因此`, `不过`, `一方で`, `しかし`, `そのため`, or strong conditional/causal clauses), and explicit `\\n` paragraph breaks; use `{m1}` (level 1) for ordinary intra-sentence commas (`，`, `、`) and phrase pauses.
7. Modern-Prose Rule:
   - Cleanly separate paired em-dash parenthetical clauses at BOTH em-dash boundaries, placing `{m2}` immediately after each `—` (for example, `... agentic—{m2}and ... persona-like—{m2}for ...` or `... fine-tuning—{m2}for instance,{m1} on ...`).
   - Keep inline list markers like `(1)` and `(2)` attached to the item they introduce (never strand `(1)` at the end of the previous chunk).
   - Keep citations and abbreviations (`Wang et al. (2025)`, `Fig. 1`, `vs.`, `e.g.`, `i.e.`) intact without breaking inside them.
   - Avoid splitting tight coordinated verb pairs (`adapted and modified`) and avoid stranding a noun head before a short `of`-phrase (`as a model of AI assistant behavior`).
8. Bilingual Newline Rule: For multi-line bilingual blocks, mark the end of the first paragraph immediately before `\\n` with `{m2}` (level 2), and segment each paragraph naturally according to its own language.
9. Output ONLY the marked paragraph text. No markdown code fences, no labels, no explanations."""


def _convert_marked_to_alt(marked_text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(marked_text)
    while i < n:
        if marked_text[i] == "|":
            if i + 1 < n and marked_text[i + 1] == "|":
                out.append(ALT_MARKER_L2)
                i += 2
            else:
                out.append(ALT_MARKER_L1)
                i += 1
        else:
            out.append(marked_text[i])
            i += 1
    return "".join(out)


FEW_SHOT_V4_BY_LANG: dict[str, LangPromptSpec] = {
    "zh": LangPromptSpec(
        lang="zh",
        name="Chinese (Simplified)",
        note=(
            "Keep bound particles (的、了、着、过、得、地) attached to the preceding phrase, "
            "keep embedded English/Latin terms glued to their Chinese modifiers or particles, "
            "and use `|` for ordinary commas while reserving `||` for sentence ends and major clause turns."
        ),
        examples=(
            FewShotExample(
                input_text=(
                    "现代神经网络通常基于Transformer架构构建，但随着上下文长度增加，"
                    "标准self-attention的显存开销会按平方级增长。因此工程团队往往结合"
                    "FlashAttention和KV cache量化，在不明显损失accuracy的前提下降低推理延迟。"
                ),
                marked_text=(
                    "现代神经网络|通常基于Transformer架构构建，||但随着上下文长度增加，|"
                    "标准self-attention的显存开销|会按平方级增长。||因此工程团队|往往结合"
                    "FlashAttention和KV cache量化，|在不明显损失accuracy的前提下|降低推理延迟。"
                ),
            ),
            FewShotExample(
                input_text=(
                    "如果上游service的timeout设置得太短，重试请求就会把整个database连接池迅速打满。"
                    "建议先用circuit breaker拦截异常流量，同时在dashboard里观察p99 latency的变化趋势。"
                ),
                marked_text=(
                    "如果上游service的timeout|设置得太短，||重试请求就会把整个database连接池|"
                    "迅速打满。||建议先用circuit breaker|拦截异常流量，|同时在dashboard里|"
                    "观察p99 latency的变化趋势。"
                ),
            ),
        ),
    ),
    "ja": LangPromptSpec(
        lang="ja",
        name="Japanese",
        note=(
            "Keep particles (は・が・を・に・で・と・の・へ・も・や) attached to the end of the preceding phrase, "
            "do not split between Latin terms and Japanese particles/nouns, preserve every ASCII space around embedded "
            "English words verbatim, aim for natural 8-18 character idea units, and reserve `||` for sentence ends "
            "and major clause turns while using `|` for ordinary intra-sentence commas and phrases."
        ),
        examples=(
            FewShotExample(
                input_text=(
                    "大規模なTransformerモデルをエッジ端末で動かす場合、メモリ帯域がボトルネックになりやすい。"
                    "一方でINT8量子化やONNX Runtimeの最適化を組み合わせれば、精度を大きく損なわずに推論レイテンシを短縮できる。"
                ),
                marked_text=(
                    "大規模なTransformerモデルを|エッジ端末で動かす場合、|メモリ帯域がボトルネックになりやすい。||"
                    "一方でINT8量子化やONNX Runtimeの最適化を|組み合わせれば、||精度を大きく損なわずに|推論レイテンシを短縮できる。"
                ),
            ),
            FewShotExample(
                input_text=(
                    "本番環境の API サーバーで cache hit rate が低下したときは、まず monitoring dashboard で slow query の傾向を確認する。"
                    "しかし一時的なトラフィック急増が原因であれば、rate limit を調整しつつ read replica を増やす方が効果的である。"
                ),
                marked_text=(
                    "本番環境の API サーバーで| cache hit rate が低下したときは、|まず monitoring dashboard で| slow query の傾向を確認する。||"
                    "しかし一時的なトラフィック急増が原因であれば、||rate limit を調整しつつ| read replica を増やす方が効果的である。"
                ),
            ),
        ),
    ),
    "ko": LangPromptSpec(
        lang="ko",
        name="Korean",
        note=(
            "Place boundaries strictly at spaces between eojeols; never split a Latin or Korean word "
            "from its attached particle (은/는/이/가/을/를/에/에서/의/와/과). Group natural 3-6 eojeol idea units: "
            "do NOT isolate short 1-2 eojeol subjects or topics (such as `커널은|` or `저장소는|`) before an embedded "
            "English term, number, or short predicate."
        ),
        examples=(
            FewShotExample(
                input_text=(
                    "사전 학습된 Transformer의 가중치를 유지하면서 특정 domain dataset에 맞춰 "
                    "fine-tuning을 수행하면 적은 데이터로도 높은 성능을 얻을 수 있다. 다만 validation loss가 "
                    "급격히 흔들린다면 learning rate를 낮추고 gradient clipping을 적용해야 한다."
                ),
                marked_text=(
                    "사전 학습된 Transformer의 가중치를 유지하면서|| 특정 domain dataset에 맞춰 fine-tuning을 수행하면|| "
                    "적은 데이터로도 높은 성능을 얻을 수 있다.|| 다만 validation loss가 급격히 흔들린다면|| "
                    "learning rate를 낮추고| gradient clipping을 적용해야 한다."
                ),
            ),
            FewShotExample(
                input_text=(
                    "분산 환경에서 microservice 간 latency가 누적되면 전체 API의 응답 시간이 예상보다 크게 늘어난다. "
                    "따라서 자주 조회되는 결과는 Redis cache에 저장하고, 장애 전파를 막기 위해 timeout과 retry 정책을 명확히 설정해야 한다."
                ),
                marked_text=(
                    "분산 환경에서 microservice 간 latency가 누적되면|| 전체 API의 응답 시간이| 예상보다 크게 늘어난다.|| "
                    "따라서 자주 조회되는 결과는 Redis cache에 저장하고,|| 장애 전파를 막기 위해| timeout과 retry 정책을 명확히 설정해야 한다."
                ),
            ),
        ),
    ),
    "en": LangPromptSpec(
        lang="en",
        name="English",
        note=(
            "Separate paired em-dash asides at both em-dash boundaries with `||`, keep inline `(1)`/`(2)` "
            "markers attached to the item they introduce, keep citations (`et al. (2025)`, `Fig. 1`, `vs.`, `e.g.`) intact, "
            "and avoid breaking tight coordinated verb pairs or short `of`-phrases."
        ),
        examples=(
            FewShotExample(
                input_text=(
                    "In practice, teams can mitigate this drift by (1) auditing training batches for label noise "
                    "and (2) running nightly calibration checks—even when headline accuracy looks stable—before "
                    "promoting a checkpoint to production."
                ),
                marked_text=(
                    "In practice,| teams can mitigate this drift| by (1) auditing training batches for label noise|| "
                    "and (2) running nightly calibration checks—||even when headline accuracy looks stable—||before "
                    "promoting a checkpoint to production."
                ),
            ),
            FewShotExample(
                input_text=(
                    "As Patel et al. (2025) demonstrate in Fig. 1, quantized encoders retain ~98% accuracy vs. "
                    "full-precision baselines—for instance, on mixed-script queries (e.g. Chinese-English documentation), "
                    "error rates rose by less than 0.4%."
                ),
                marked_text=(
                    "As Patel et al. (2025) demonstrate in Fig. 1,|| quantized encoders retain ~98% accuracy vs. "
                    "full-precision baselines—||for instance,| on mixed-script queries (e.g. Chinese-English documentation),| "
                    "error rates rose by less than 0.4%."
                ),
            ),
            FewShotExample(
                input_text=(
                    "Careful post-training shapes and refines the model's pacing as a faithful mirror of human "
                    "reading rhythm, while keeping inference latency low enough for interactive browsers."
                ),
                marked_text=(
                    "Careful post-training shapes and refines the model's pacing| as a faithful mirror of human "
                    "reading rhythm,|| while keeping inference latency low enough| for interactive browsers."
                ),
            ),
        ),
    ),
    "es": LangPromptSpec(
        lang="es",
        name="Spanish",
        note=(
            "Keep articles, contractions (del, al), and prepositions attached to the following noun phrase; "
            "treat borrowed English technical terms as natural parts of Spanish noun phrases without splitting on language switch."
        ),
        examples=(
            FewShotExample(
                input_text=(
                    "Cuando un equipo despliega un pipeline de machine learning en producción, el monitoreo continuo "
                    "del data drift resulta tan importante como el fine-tuning inicial. Además, mantener un conjunto "
                    "estable de benchmarks permite detectar cualquier regression antes del release final."
                ),
                marked_text=(
                    "Cuando un equipo despliega| un pipeline de machine learning en producción,|| el monitoreo continuo "
                    "del data drift| resulta tan importante| como el fine-tuning inicial.|| Además,| mantener un conjunto "
                    "estable de benchmarks| permite detectar cualquier regression| antes del release final."
                ),
            ),
            FewShotExample(
                input_text=(
                    "Los servicios modernos de streaming combinan protocolos adaptativos con redes de distribución global, "
                    "aunque la experiencia del usuario sigue dependiendo de la latency real de la red."
                ),
                marked_text=(
                    "Los servicios modernos de streaming| combinan protocolos adaptativos| con redes de distribución global,|| "
                    "aunque la experiencia del usuario| sigue dependiendo| de la latency real de la red."
                ),
            ),
        ),
    ),
    "fr": LangPromptSpec(
        lang="fr",
        name="French",
        note=(
            "Never split across apostrophe elisions (l', d', qu') or leave articles/prepositions stranded; "
            "treat embedded English technical terms as ordinary words inside their French phrases."
        ),
        examples=(
            FewShotExample(
                input_text=(
                    "Lorsqu'une équipe intègre un framework open source dans son workflow quotidien, elle doit vérifier "
                    "la compatibilité des dépendances et automatiser les tests de regression. Un bon système de caching "
                    "réduit également la latency perçue sur les requêtes fréquentes."
                ),
                marked_text=(
                    "Lorsqu'une équipe intègre| un framework open source| dans son workflow quotidien,|| elle doit vérifier "
                    "la compatibilité des dépendances| et automatiser les tests de regression.|| Un bon système de caching| "
                    "réduit également la latency perçue| sur les requêtes fréquentes."
                ),
            ),
            FewShotExample(
                input_text=(
                    "Les plateformes de podcast et de streaming audio s'appuient sur des recommandations personnalisées; "
                    "cependant, la qualité du dataset d'entraînement conditionne directement la pertinence des résultats."
                ),
                marked_text=(
                    "Les plateformes de podcast| et de streaming audio| s'appuient sur des recommandations personnalisées;|| "
                    "cependant,| la qualité du dataset d'entraînement| conditionne directement| la pertinence des résultats."
                ),
            ),
        ),
    ),
    "de": FEW_SHOT_BY_LANG["de"],
    "it": FEW_SHOT_BY_LANG["it"],
    "pt": FEW_SHOT_BY_LANG["pt"],
}

BILINGUAL_FEW_SHOT_V4 = LangPromptSpec(
    lang="bilingual",
    name="Bilingual Multi-Line Block",
    note=(
        "Place `||` immediately after the final character of the first paragraph before `\\n`, "
        "and segment each paragraph naturally according to its own language and script."
    ),
    examples=(
        FewShotExample(
            input_text=(
                "Consistent phrasing across scripts—even when technical terms remain untranslated—helps readers "
                "scan dense documentation without losing the sentence structure.\n"
                "跨文字保持一致的短语切分——即使专业术语未翻译——有助于读者在浏览密集文档时不丢失句子结构。"
            ),
            marked_text=(
                "Consistent phrasing across scripts—||even when technical terms remain untranslated—||helps readers "
                "scan dense documentation| without losing the sentence structure.||\n"
                "跨文字保持一致的短语切分——||即使专业术语未翻译——||有助于读者在浏览密集文档时|不丢失句子结构。"
            ),
        ),
        FewShotExample(
            input_text=(
                "Running a compact encoder locally removes network latency and keeps private notes on the user's own device.\n"
                "소형 인코더를 로컬에서 실행하면 네트워크 지연이 사라지고 개인 메모가 사용자의 기기에 안전하게 남습니다."
            ),
            marked_text=(
                "Running a compact encoder locally| removes network latency| and keeps private notes| on the user's own device.||\n"
                "소형 인코더를 로컬에서 실행하면|| 네트워크 지연이 사라지고| 개인 메모가 사용자의 기기에| 안전하게 남습니다."
            ),
        ),
    ),
)


def render_prompt_v4(
    lang: str,
    text: str,
    *,
    slice_name: str | None = None,
    use_alt_delimiters: bool = False,
) -> tuple[str, str]:
    is_bilingual = slice_name == "bilingual" or ("\n" in text)
    if not is_bilingual and lang not in FEW_SHOT_V4_BY_LANG:
        raise ValueError(f"unsupported language {lang!r}; expected one of {SUPPORTED_LANGS}")
    spec = BILINGUAL_FEW_SHOT_V4 if is_bilingual else FEW_SHOT_V4_BY_LANG[lang]
    note = spec.note
    if use_alt_delimiters:
        note = note.replace("`||`", f"`{ALT_MARKER_L2}`").replace("`|`", f"`{ALT_MARKER_L1}`")

    lines = [
        _build_base_prompt_v4(use_alt_delimiters),
        "",
        f"Language/Mode: {spec.name} (`{spec.lang}`). {note}",
        "",
        "Examples:",
    ]
    for idx, ex in enumerate(spec.examples, start=1):
        marked = _convert_marked_to_alt(ex.marked_text) if use_alt_delimiters else ex.marked_text
        lines.append(f"Example {idx} Input:")
        lines.append(ex.input_text)
        lines.append(f"Example {idx} Output:")
        lines.append(marked)
        lines.append("")
    system_prompt = "\n".join(lines).rstrip()
    return system_prompt, text


def prompt_sha256_v4(
    lang: str,
    *,
    slice_name: str | None = None,
    use_alt_delimiters: bool = False,
) -> str:
    sample_text = "a\nb" if slice_name == "bilingual" else ""
    system_prompt, _ = render_prompt_v4(
        lang,
        sample_text,
        slice_name=slice_name,
        use_alt_delimiters=use_alt_delimiters,
    )
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
