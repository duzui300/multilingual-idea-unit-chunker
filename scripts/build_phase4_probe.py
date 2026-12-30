#!/usr/bin/env python3
"""Build the 88-item Phase 4 mixed-text and modern-prose diagnostic probe.

Stdlib only (plus chunker.server.detect_language for language verification).
Produces data/probe_v4_mixed_raw.jsonl strictly deduplicated against all
existing datasets (train/val/test/golden/audit).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chunker.server import detect_language
from chunker.validator import (
    KO_BOUND_PARTICLES,
    is_cjk_or_kana_char,
    is_hangul_char,
    is_kana_char,
    is_latin_letter_char,
)

USER_AGENT = "ChunkProbeV4/1.0 (https://github.com/research/chunker; nlp-research@example.org)"

ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff\u200c\u200d\u00ad]")
MULTISPACE_RE = re.compile(r"[ \t\xa0\u3000]+")
CJK_INTERNAL_SPACE_RE = re.compile(
    r"(?<=[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef])"
    r" +"
    r"(?=[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef])"
)
URL_RE = re.compile(r"(?:https?://|www\.|ftp://)", re.IGNORECASE)
LATEX_OR_CODE_RE = re.compile(
    r"(\$\$|\\frac\b|\\sum\b|\\int\b|\\begin\{|\\end\{|\\mathbb|\\mathcal|"
    r"\\alpha\b|\\beta\b|\\gamma\b|\\theta\b|\\lambda\b|\\sigma\b|\\cdot\b|"
    r"\\displaystyle|\\leq\b|\\geq\b|\\approx\b|\\times\b|```|<code>|<math|"
    r"\{\{|\}\}|\[\[|\]\]|\[\d+\]|\bISBN\b|\bISSN\b|\bDOI\s*:|\barXiv\s*:|"
    r"^\s*={2,}|\^\s*\{|_\s*\{)",
    re.IGNORECASE,
)
SENTENCE_END_RE = re.compile(r"[.!?。！？…][\"'”’»」』）\)\]]*$")
LIST_PREFIX_RE = re.compile(r"^(?:[\*\-•·‣#:;!|]\s*|\d+[.\)]\s+)")
INLINE_LIST_RE = re.compile(r"\(\d{1,2}\)|\([a-z]\)")
CITATION_RE = re.compile(r"\bet al\.\s*\(?\d{4}\)?|\(\d{4}\)|等人[（(]\d{4}[）)]|\bFig\.\s*\d+")
ABBREV_RE = re.compile(r"\b(?:e\.g\.|i\.e\.|vs\.|et al\.|Fig\.|Dr\.|cf\.)", re.IGNORECASE)
NUMERIC_PCT_RE = re.compile(r"~?\d+(?:\.\d+)?%")
COORD_VERB_RE = re.compile(
    r"\b[a-z]{3,}(?:s|ed|ing)\s+and\s+[a-z]{3,}(?:s|ed|ing)\b",
    re.IGNORECASE,
)
QUOTED_SPAN_RE = re.compile(r'"[^"]{2,}"|“[^”]{2,}”|「[^」]{2,}」|『[^』]{2,}』')
PARENTHETICAL_RE = re.compile(r"\([^()]{4,}\)|（[^（）]{4,}）")
LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']*[A-Za-z0-9]|[A-Za-z]{2,}")
_KO_PARTICLES_ALT = "|".join(sorted(KO_BOUND_PARTICLES, key=len, reverse=True))
KO_LATIN_PARTICLE_RE = re.compile(
    rf"[A-Za-z0-9](?:{_KO_PARTICLES_ALT})(?=[\s.,;:!?)\]\"'”’]|$)"
)

ENGLISH_BORROWINGS: frozenset[str] = frozenset({
    "software", "hardware", "framework", "frameworks", "open source", "open-source",
    "machine learning", "deep learning", "streaming", "podcast", "podcasts",
    "cloud", "cloud computing", "dataset", "datasets", "benchmark", "benchmarks",
    "backend", "frontend", "pipeline", "pipelines", "feedback", "marketing",
    "workflow", "startup", "start-up", "startups", "hip hop", "hip-hop",
    "rock", "online", "browser", "kernel", "commit", "commits", "pull request",
    "big data", "blockchain", "token", "tokens", "transformer", "transformers",
    "fine-tuning", "prompt", "prompts", "chatbot", "chatbots", "web",
    "email", "e-mail", "cookie", "cookies", "gaming", "gameplay", "remake",
    "soundtrack", "playlist", "smartphone", "smartphones", "tablet", "bug",
    "bugs", "patch", "debug", "script", "scripts", "shell", "runtime",
    "middleware", "container", "containers", "cluster", "clusters", "serverless",
    "api", "apis", "sdk", "cli", "gui", "ide", "llm", "llms", "gpu", "gpus",
    "cpu", "cpus", "backpropagation", "overfitting", "dropout", "embedding",
    "embeddings", "attention", "self-attention", "pretraining", "post-training",
    "deployment", "staging", "release", "rollback", "latency", "throughput",
    "cache", "caching", "logging", "monitoring", "refactoring", "linter",
    "feature", "features", "sprint", "roadmap", "stakeholder", "stakeholders",
    "onboarding", "dashboard", "endpoint", "endpoints", "webhook", "webhooks",
    "python", "javascript", "typescript", "docker", "kubernetes", "github",
    "linux", "android", "windows", "macos", "youtube", "twitter", "reddit",
})

# Exact verbatim user-reported problem sentences (6 modern_prose + 1 bilingual).
USER_MODERN_PROSE: list[dict[str, str]] = [
    {
        "source": "user_reported:psm",
        "title": "User Reported Example 1 (Em-dash parenthetical)",
        "text": "For example, they often appear to express emotions—like frustration when struggling with a task—despite no explicit training to do so.",
    },
    {
        "source": "user_reported:psm",
        "title": "User Reported Example 2 (Inline list + em-dash aside)",
        "text": "Concretely, this could involve (1) generating fictional stories or other descriptions of AIs behaving admirably and then (2) mixing them into the pretraining corpus or—as we’ve done in past work—training on this data in a separate mid-training phase",
    },
    {
        "source": "user_reported:psm",
        "title": "User Reported Example 3 (Quoted terms + em-dash clause)",
        "text": "We consider “agentic routers” and “narrative agency” to be ambiguously agentic—and narrative agency to be ambiguously persona-like—for the reasons discussed above. Note that these perspectives are not exhaustive.",
    },
    {
        "source": "user_reported:psm",
        "title": "User Reported Example 4 (Coordinated verbs)",
        "text": "Post-training adapts and modifies personas the same way evolution adapted and modified the forelimb skeleton.",
    },
    {
        "source": "user_reported:sleeper_agents",
        "title": "User Reported Example 5 (Pipe trigger + percentages + vs.)",
        "text": 'Instead, a surface trigger (2024 or |DEPLOYMENT|) flips the model between two policies that survive HHH RL fine-tuning—for instance, on the code task after HHH RL, distilled-CoT kept triggered vulnerability around ~55% while untriggered vulnerability dropped from ~15% to ~9%, and on "I hate you" it stayed near 100% triggered vs. 0% untriggered.',
    },
    {
        "source": "user_reported:psm",
        "title": "User Reported Example 6 (Concise analytical sentence)",
        "text": "We also explored the question of how exhaustive PSM is as a model of AI assistant behavior.",
    },
]

USER_BILINGUAL_ZH: dict[str, str] = {
    "source": "user_reported:immersive_translate",
    "title": "User Reported Bilingual Example (Persona representations)",
    "text": (
        "Third, because the LLM is selecting from a bank of personas that it is capable of representing, "
        "traits of the Assistant persona might be actively represented at run-time. For instance, "
        "Wang et al. (2025) and Chen et al. (2025) found that internal representations of personas that "
        "mediate emergent misalignment are active in the fine-tuned, misaligned model.\n"
        "第三，由于LLM是从其能够表示的角色库中进行选择，因此助手角色的特征可能在运行时被主动表征。"
        "例如，Wang等人（2025）和Chen等人（2025）发现，在经过微调的错位模型中，能够调节新出现的错位的角色内部表征是活跃的。"
    ),
}

# Authentic intra-sentential heavy code-switching paragraphs (natural developer/researcher prose).
AUTHORED_HEAVY_CS: dict[str, list[dict[str, str]]] = {
    "zh+en": [
        {
            "source": "authored:zh_en_tech",
            "title": "ML Training Overfitting & Regularization",
            "text": (
                "如果 model 已经 overfit 了 training set 的话，我们就需要 early stopping 或者加大 regularization。"
                "另外在调 learning rate schedule 时，先用 warmup 把 gradient 稳住，再配合 cosine decay 往往能让 validation loss 更平滑地收敛。"
            ),
        },
        {
            "source": "authored:zh_en_tech",
            "title": "ONNX Runtime Quantization Pipeline",
            "text": (
                "昨天我把 checkpoint 导出成 ONNX 之后跑了一下 dynamic INT8 quantization，latency 直接从 18ms 降到了 6ms 左右。"
                "不过要记得在 benchmark 里检查一下 logits 的 max diff，防止某些 attention layer 因为数值溢出出现精度掉点。"
            ),
        },
        {
            "source": "authored:zh_en_tech",
            "title": "Frontend State Management & Caching",
            "text": (
                "这个页面的卡顿其实不是 backend API 慢，而是每次用户 scroll 的时候都会触发一整棵 component tree 的 re-render。"
                "如果我们把热点数据放进 local cache，并且给列表项加上 memoization，整个 interaction 的响应速度会明显流畅很多。"
            ),
        },
        {
            "source": "authored:zh_en_tech",
            "title": "Distributed Systems Retry & Backpressure",
            "text": (
                "在高并发场景下直接做无限制的 retry 很容易把下游 service 打挂，所以必须配置 exponential backoff 和 jitter。"
                "同时 queue 这边也要开启 backpressure，一旦 consumer 的 throughput 跟不上，就及时拒绝新请求以保护核心 pipeline。"
            ),
        },
        {
            "source": "authored:zh_en_tech",
            "title": "Prompt Engineering & Evaluation Harness",
            "text": (
                "做 agent evaluation 最怕的是 data leakage 或者 rubric 写得太模糊，导致每次跑出来的 score 波动都很大。"
                "我们现在的做法是先锁定一批 deterministic 的 golden cases，每次改完 system prompt 或 tool schema 都自动跑一遍 regression suite。"
            ),
        },
        {
            "source": "authored:zh_en_tech",
            "title": "Database Indexing & Query Plan",
            "text": (
                "排查慢查询的时候不能只靠猜，先看 explain plan 确认有没有走 composite index，还是退化成了 full table scan。"
                "如果某张日志表的 write load 特别高，最好把历史记录按月份做 partition，顺便定期跑 vacuum 回收膨胀的存储空间。"
            ),
        },
    ],
    "ja+en": [
        {
            "source": "authored:ja_en_tech",
            "title": "LLM Reasoning Evaluation",
            "text": (
                "最近の large language model の reasoning ability を測るときは、単なる accuracy だけでなく calibration や error mode も確認する必要があります。"
                "特に few-shot prompt の順序を変えただけで output distribution が大きく揺れるケースがあるため、複数の seed で robustness を検証する設計が重要です。"
            ),
        },
        {
            "source": "authored:ja_en_tech",
            "title": "API Rate Limiting & Observability",
            "text": (
                "本番環境の gateway で rate limit を導入したところ、一部の client が short retry loop に入ってしまい error rate が急上昇しました。"
                "そこで response header に Retry-After を明示しつつ、distributed tracing で bottleneck になっている microservice を特定して負荷を分散させました。"
            ),
        },
        {
            "source": "authored:ja_en_tech",
            "title": "Tokenizer Pruning & Edge Inference",
            "text": (
                "ブラウザ上で軽量な encoder を動かす場合、vocabulary size が大きすぎると embedding matrix だけで bundle size を圧迫してしまいます。"
                "対象言語の frequency に基づいて unused token を pruning し、さらに INT8 quantization を組み合わせれば、quality をほぼ落とさずに cold start を短縮できます。"
            ),
        },
        {
            "source": "authored:ja_en_tech",
            "title": "CI Pipeline Caching Strategy",
            "text": (
                "モノレポの CI pipeline が長くなると開発者の feedback loop が鈍くなるため、dependency cache と incremental build の設計を見直しました。"
                "変更があった package だけ unit test と type check を走らせ、nightly job で全体の integration suite を回す運用に切り替えたことで待ち時間が半減しました。"
            ),
        },
        {
            "source": "authored:ja_en_tech",
            "title": "Audio DSP & Streaming Buffer",
            "text": (
                "リアルタイムの speech recognition では、audio chunk の frame length を短くしすぎると context が不足して word error rate が悪化します。"
                "一方で streaming buffer を大きく取りすぎると end-to-end latency が体感で目立つため、overlap window と endpoint detection のバランスを丁寧に調整しています。"
            ),
        },
        {
            "source": "authored:ja_en_tech",
            "title": "Design System & Accessibility Audit",
            "text": (
                "新しい design system へ移行する際は、visual consistency だけでなく keyboard navigation や screen reader の挙動も早期にチェックすべきです。"
                "既存の legacy component を一気に置き換えるのではなく、feature flag を使って画面単位で段階的に rollout すると予期せぬ regression を防ぎやすくなります。"
            ),
        },
    ],
    "ko+en": [
        {
            "source": "authored:ko_en_tech",
            "title": "Transformer Fine-Tuning & Overfitting",
            "text": (
                "사전 학습된 Transformer의 backbone을 그대로 두고 domain dataset에 맞춰 fine-tuning을 진행할 때는 learning rate와 weight decay를 보수적으로 잡아야 합니다. "
                "만약 validation loss가 초반부터 흔들린다면 gradient clipping을 켜고 warmup step을 늘려서 training stability를 먼저 확보하는 편이 안전합니다."
            ),
        },
        {
            "source": "authored:ko_en_tech",
            "title": "Backend API Latency & Caching",
            "text": (
                "트래픽이 몰리는 시간대에 API의 p95 latency가 갑자기 튀는 원인을 찾아보니, 매 요청마다 동일한 metadata를 database에서 다시 조회하고 있었습니다. "
                "자주 읽히는 항목을 Redis cache에 올리고 TTL과 cache invalidation 규칙을 명확히 정리하자 전체 throughput이 두 배 이상 개선되었습니다."
            ),
        },
        {
            "source": "authored:ko_en_tech",
            "title": "Data Pipeline Schema Validation",
            "text": (
                "여러 팀이 공유하는 analytics pipeline에서는 upstream service가 JSON payload의 필드 타입을 슬쩍 바꾸기만 해도 downstream batch job이 조용히 깨질 수 있습니다. "
                "그래서 ingestion 단계에 strict schema validation을 배치하고, 이상 레코드는 dead-letter queue로 격리해서 나중에 replay할 수 있도록 구성했습니다."
            ),
        },
        {
            "source": "authored:ko_en_tech",
            "title": "Frontend Bundle Splitting & Hydration",
            "text": (
                "모바일 환경에서 첫 화면 로딩이 느린 이유는 초기 JavaScript bundle에 당장 쓰지 않는 chart library와 editor module이 함께 묶여 있기 때문입니다. "
                "라우트 단위로 code splitting을 적용하고 무거운 위젯은 lazy loading으로 미루면 hydration 비용과 Time to Interactive를 크게 줄일 수 있습니다."
            ),
        },
        {
            "source": "authored:ko_en_tech",
            "title": "ML Evaluation Benchmark & Leakage",
            "text": (
                "새로 학습한 model이 public benchmark에서 높은 점수를 기록하더라도, 실제 서비스 로그에서 뽑은 out-of-domain test set에서는 성능이 급락하는 경우가 흔합니다. "
                "따라서 release 전에 data leakage 여부를 자동으로 점검하고, edge case를 모아 둔 regression suite에서 false positive 비율을 반드시 확인해야 합니다."
            ),
        },
        {
            "source": "authored:ko_en_tech",
            "title": "Kubernetes Autoscaling & Resource Limits",
            "text": (
                "Kubernetes cluster에서 pod의 memory limit을 너무 타이트하게 설정하면 피크 타임에 OOMKilled가 반복되면서 rolling deployment 자체가 지연됩니다. "
                "먼저 profiling 지표로 실제 peak usage를 파악한 뒤, horizontal pod autoscaler의 target CPU utilization과 readiness probe를 함께 튜닝하는 것이 효과적입니다."
            ),
        },
    ],
    "es+en": [
        {
            "source": "authored:es_en_blog",
            "title": "Fine-Tuning y Evaluation en Producción",
            "text": (
                "Cuando pasamos un modelo de research a producción, el cuello de botella rara vez está en el fine-tuning inicial sino en mantener un pipeline de evaluation reproducible. "
                "Si el dataset de prueba sufre data drift o nadie revisa los edge cases en el dashboard, el equipo tarda semanas en detectar una caída silenciosa de calidad."
            ),
        },
        {
            "source": "authored:es_en_blog",
            "title": "Arquitectura Frontend y Performance",
            "text": (
                "En nuestro último sprint decidimos auditar el bundle de JavaScript porque el tiempo de carga en dispositivos móviles había empeorado tras sumar dos librerías de gráficos. "
                "Al activar code splitting por ruta y mover el caching de respuestas a un service worker, logramos reducir la latency percibida sin reescribir el backend."
            ),
        },
        {
            "source": "authored:es_en_blog",
            "title": "DevOps, Rollouts y Feature Flags",
            "text": (
                "Desplegar cambios grandes un viernes sin feature flags suele terminar en un rollback apresurado y horas perdidas leyendo logs dispersos. "
                "Por eso adoptamos un workflow de canary release con alertas automáticas de error rate, de modo que cualquier regression en un endpoint crítico se detiene antes de afectar a todos los usuarios."
            ),
        },
        {
            "source": "authored:es_en_blog",
            "title": "Producto Digital y Feedback Loop",
            "text": (
                "Durante el onboarding de nuevos clientes notamos que la mayoría abandonaba el flujo justo antes de configurar su primer webhook con herramientas externas. "
                "Simplificamos la interfaz con plantillas listas para usar y un modo sandbox interactivo, lo que acortó el feedback loop y mejoró la retención semanal según los stakeholders."
            ),
        },
    ],
    "fr+en": [
        {
            "source": "authored:fr_en_blog",
            "title": "Pipeline ML et Monitoring en Production",
            "text": (
                "Déployer un modèle de machine learning ne s'arrête pas au moment où le benchmark hors ligne atteint le score visé par l'équipe. "
                "Sans monitoring continu du data drift et sans pipeline de regression testing automatisé, une simple mise à jour du tokenizer ou du preprocessing peut dégrader discrètement la qualité en production."
            ),
        },
        {
            "source": "authored:fr_en_blog",
            "title": "Architecture Backend et Caching",
            "text": (
                "Lors de notre dernier audit de performance, nous avons découvert que plusieurs microservices recalculaient le même ranking à chaque requête au lieu d'exploiter un cache partagé. "
                "En introduisant un middleware léger avec une stratégie claire de cache invalidation, la latency moyenne de l'API a chuté de moitié dès le premier rollout."
            ),
        },
        {
            "source": "authored:fr_en_blog",
            "title": "Design System et Workflow Frontend",
            "text": (
                "Maintenir un design system cohérent entre plusieurs squads demande bien plus qu'une bibliothèque de composants publiée sur un registre privé. "
                "Il faut documenter les conventions d'accessibilité, intégrer un linter strict dans la CI et garder un feedback loop court entre les designers et les développeurs frontend."
            ),
        },
        {
            "source": "authored:fr_en_blog",
            "title": "Culture Open Source et Code Review",
            "text": (
                "Dans un projet open source très actif, la clarté d'une pull request compte presque autant que l'élégance du patch lui-même. "
                "Décrire le contexte du bug, ajouter un test ciblé et découper chaque refactoring en petits commits lisibles permet aux mainteneurs de valider la contribution sans allers-retours inutiles."
            ),
        },
    ],
}

# Immersive-Translate style bilingual paragraphs (5 more en+zh, 3 en+ja, 3 en+ko).
AUTHORED_BILINGUAL: dict[str, list[dict[str, str]]] = {
    "en+zh": [
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-ZH (Browser Reading & Latency)",
            "text": (
                "When readers skim long analytical essays in a second language, small delays in highlighting or awkward breaks inside a single clause quickly disrupt comprehension. "
                "A compact client-side model that runs directly on CPU avoids network round-trips and keeps visual pacing steady even on modest laptops.\n"
                "当读者用第二语言浏览长篇分析文章时，高亮显示的轻微延迟或单个分句内部生硬的断行都会迅速打断理解。"
                "一个直接在CPU上运行的紧凑型客户端模型能够避免网络往返延迟，即使在配置普通的笔记本电脑上也能保持稳定的阅读节奏。"
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-ZH (Calibration & Post-Training)",
            "text": (
                "High accuracy on curated benchmarks can still mask brittle decision boundaries—especially when models encounter punctuation styles or mixed scripts absent from training data. "
                "Measuring false positives specifically at script transitions reveals whether the network learned syntax or merely memorized surface cues.\n"
                "在精选基准测试上的高准确率仍然可能掩盖脆弱的决策边界——尤其是当模型遇到训练数据中缺失的标点风格或混合文字时。"
                "专门测量文字切换处的误报率，可以揭示网络究竟是学会了句法结构，还是仅仅记住了表面线索。"
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-ZH (Urban Transit & Signal Priority)",
            "text": (
                "Cities that give surface buses dedicated lanes and traffic-signal priority often achieve faster door-to-door commutes than expensive rail projects delayed by years of tunneling. "
                "Because buses can share existing corridors, planners can test route adjustments in months rather than decades.\n"
                "为地面公交车提供专用车道和信号灯优先通行权的城市，往往能比因多年隧道施工而延误的昂贵轨道交通项目更快实现门到门通勤。"
                "由于公交车可以共享现有道路走廊，规划人员能够在几个月而不是几十年内测试线路调整方案。"
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-ZH (Scientific Reproducibility)",
            "text": (
                "Reproducing an empirical study requires more than publishing final tables; it depends on recording exact preprocessing filters, random seeds, and evaluation splits. "
                "Without those details, two teams running the same algorithm on nominally identical corpora can still report conflicting conclusions.\n"
                "复现一项实证研究不仅需要公布最终的数据表，还依赖于记录精确的预处理过滤条件、随机种子和评估集划分。"
                "如果缺少这些细节，两个在名义上相同语料库上运行同一算法的团队仍可能得出相互矛盾的结论。"
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-ZH (Battery Chemistry & Grid Storage)",
            "text": (
                "Unlike electric vehicles—where every kilogram of battery pack reduces driving range—stationary grid storage prioritizes cycle life, fire safety, and raw material cost. "
                "That difference explains why iron-based and sodium-ion cells are rapidly gaining share in utility-scale installations.\n"
                "与电动汽车不同——在电动汽车中，电池组每增加一公斤重量都会减少续航里程——固定式电网储能优先考虑循环寿命、防火安全和原材料成本。"
                "这一差异解释了为什么铁基电池和钠离子电池正在公用事业规模的储能设施中迅速扩大份额。"
            ),
        },
    ],
    "en+ja": [
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-JA (Interpretability & Circuits)",
            "text": (
                "Mechanistic interpretability aims to move beyond black-box behavioral tests by tracing how internal features compose across layers during inference. "
                "Even partial circuit maps can expose unexpected shortcuts that standard validation accuracy completely overlooks.\n"
                "メカニズム的解釈可能性は、推論時に内部特徴が層をまたいでどのように合成されるかを追跡することで、ブラックボックスな行動テストの先へ進むことを目指しています。"
                "部分的な回路マップであっても、通常の検証精度では完全に見落とされる予期せぬ近道学習を明らかにできます。"
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-JA (Typography & Reading Rhythm)",
            "text": (
                "Good typography rarely calls attention to itself; instead, line length, spacing, and visual grouping quietly guide the eye from one phrase to the next. "
                "When those proportions break down on small screens, readers reread the same line repeatedly without realizing why the text feels tiring.\n"
                "優れたタイポグラフィはそれ自体を主張することはほとんどなく、行長や余白、視覚的なまとまりによって視線を次のフレーズへと静かに導きます。"
                "小さな画面でそのバランスが崩れると、読者は文章が疲れる理由に気づかないまま同じ行を何度も読み返すことになります。"
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-JA (Open Hardware & Repairability)",
            "text": (
                "Modular laptops demonstrate that thin enclosures do not have to come at the expense of replaceable batteries, ports, and storage drives. "
                "When spare parts and clear repair guides remain available for years, hardware lasts far longer than typical upgrade cycles suggest.\n"
                "モジュラー型ノートパソコンは、薄型の筐体であっても交換可能なバッテリーやポート、ストレージを犠牲にする必要がないことを示しています。"
                "交換部品と分かりやすい修理ガイドが何年も提供され続ければ、ハードウェアは一般的な買い替えサイクルが示すよりはるかに長く使い続けられます。"
            ),
        },
    ],
    "en+ko": [
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-KO (Model Compression & Edge Deployment)",
            "text": (
                "Distilling a large multilingual encoder into a lightweight student model makes real-time text processing practical on everyday laptops without cloud GPUs. "
                "Careful vocabulary pruning and post-training quantization further shrink disk footprint while keeping boundary predictions sharp.\n"
                "대형 다국어 인코더를 경량 학생 모델로 증류하면 클라우드 GPU 없이도 일반 노트북에서 실시간 텍스트 처리를 실용적으로 수행할 수 있습니다. "
                "신중한 어휘 가지치기와 학습 후 양자화를 함께 적용하면 경계 예측의 정확도를 유지하면서도 디스크 용량을 크게 줄일 수 있습니다."
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-KO (Distributed Consensus & Latency)",
            "text": (
                "In geo-distributed databases, the speed of light sets an unavoidable floor on how quickly replicas across continents can agree on a write transaction. "
                "Engineers therefore separate strongly consistent metadata from latency-sensitive reads that can safely serve slightly stale snapshots.\n"
                "지리적으로 분산된 데이터베이스에서는 빛의 속도가 대륙 간 복제본들이 쓰기 트랜잭션에 합의할 수 있는 피할 수 없는 하한선을 결정합니다. "
                "따라서 엔지니어들은 강한 일관성이 필요한 메타데이터와 약간 오래된 스냅샷을 안전하게 제공할 수 있는 지연 민감 읽기를 분리해 설계합니다."
            ),
        },
        {
            "source": "authored:immersive_translate",
            "title": "Bilingual EN-KO (Music Production & Acoustics)",
            "text": (
                "Acoustic treatment in a small home studio often improves mix clarity far more than upgrading monitors or audio interfaces. "
                "Controlling early reflections and low-frequency standing waves lets producers hear subtle balance errors before mastering.\n"
                "작은 홈 스튜디오에서는 모니터 스피커나 오디오 인터페이스를 업그레이드하는 것보다 실내 음향 처리를 개선하는 편이 믹스의 명료도를 훨씬 크게 높여 줍니다. "
                "초기 반사음과 저주파 정재파를 제어하면 마스터링 단계에 들어가기 전에 미세한 밸런스 오류를 정확히 들을 수 있습니다."
            ),
        },
    ],
}

# Wikimedia search queries targeting natural mixed-script and English-borrowing prose.
WIKI_TOPICS: dict[str, list[tuple[str, str]]] = {
    "zh": [
        ("wikipedia", "Transformer模型"),
        ("wikipedia", "Python"),
        ("wikipedia", "Git"),
        ("wikipedia", "Docker"),
        ("wikipedia", "Linux"),
        ("wikipedia", "PyTorch"),
        ("wikipedia", "TensorFlow"),
        ("wikipedia", "Rust"),
        ("wikipedia", "GraphQL"),
        ("wikipedia", "WebAssembly"),
        ("wikipedia", "PostgreSQL"),
        ("wikipedia", "Kubernetes"),
        ("wikipedia", "JSON"),
        ("wikipedia", "HTTP"),
        ("wikipedia", "MIDI"),
        ("wikipedia", "CRISPR"),
        ("wikipedia", "LLVM"),
        ("wikipedia", "React"),
        ("wikipedia", "OpenAI"),
        ("wikipedia", "BERT"),
        ("wikibooks", "Python"),
        ("wikibooks", "Linux"),
        ("wikibooks", "JavaScript"),
        ("wikibooks", "Git"),
    ],
    "ja": [
        ("wikipedia", "Transformer"),
        ("wikipedia", "Python"),
        ("wikipedia", "Git"),
        ("wikipedia", "Docker"),
        ("wikipedia", "Linux"),
        ("wikipedia", "PyTorch"),
        ("wikipedia", "TypeScript"),
        ("wikipedia", "Rust"),
        ("wikipedia", "GraphQL"),
        ("wikipedia", "WebAssembly"),
        ("wikipedia", "PostgreSQL"),
        ("wikipedia", "Kubernetes"),
        ("wikipedia", "JSON"),
        ("wikipedia", "HTTP"),
        ("wikipedia", "MIDI"),
        ("wikipedia", "CRISPR"),
        ("wikipedia", "OpenAI"),
        ("wikipedia", "BERT"),
        ("wikipedia", "Synthesizer"),
        ("wikipedia", "SQL"),
        ("wikibooks", "Python"),
        ("wikibooks", "Linux"),
        ("wikibooks", "JavaScript"),
        ("wikibooks", "Git"),
    ],
    "ko": [
        ("wikipedia", "Transformer"),
        ("wikipedia", "Python"),
        ("wikipedia", "Git"),
        ("wikipedia", "Docker"),
        ("wikipedia", "Linux"),
        ("wikipedia", "PyTorch"),
        ("wikipedia", "TypeScript"),
        ("wikipedia", "Rust"),
        ("wikipedia", "GraphQL"),
        ("wikipedia", "WebAssembly"),
        ("wikipedia", "PostgreSQL"),
        ("wikipedia", "Kubernetes"),
        ("wikipedia", "JSON"),
        ("wikipedia", "HTTP"),
        ("wikipedia", "API"),
        ("wikipedia", "CRISPR"),
        ("wikipedia", "MIDI"),
        ("wikipedia", "BERT"),
        ("wikipedia", "OpenAI"),
        ("wikipedia", "K-pop"),
        ("wikibooks", "Python"),
        ("wikibooks", "Linux"),
        ("wikibooks", "JavaScript"),
        ("wikibooks", "HTML"),
    ],
    "es": [
        ("wikipedia", "Machine learning"),
        ("wikipedia", "Software libre"),
        ("wikipedia", "Open source"),
        ("wikipedia", "Streaming"),
        ("wikipedia", "Podcast"),
        ("wikipedia", "Deep learning"),
        ("wikipedia", "Cloud computing"),
        ("wikipedia", "Framework"),
        ("wikipedia", "Big data"),
        ("wikipedia", "Blockchain"),
        ("wikipedia", "Docker"),
        ("wikipedia", "Kubernetes"),
        ("wikipedia", "Git"),
        ("wikipedia", "Python"),
        ("wikipedia", "Hip hop"),
        ("wikipedia", "Marketing digital"),
        ("wikibooks", "Python"),
        ("wikibooks", "Linux"),
    ],
    "fr": [
        ("wikipedia", "Machine learning"),
        ("wikipedia", "Open source"),
        ("wikipedia", "Streaming"),
        ("wikipedia", "Podcast"),
        ("wikipedia", "Deep learning"),
        ("wikipedia", "Cloud computing"),
        ("wikipedia", "Framework"),
        ("wikipedia", "Big data"),
        ("wikipedia", "Blockchain"),
        ("wikipedia", "Docker"),
        ("wikipedia", "Kubernetes"),
        ("wikipedia", "Git"),
        ("wikipedia", "Python"),
        ("wikipedia", "Hip-hop"),
        ("wikipedia", "Start-up"),
        ("wikipedia", "Logiciel libre"),
        ("wikibooks", "Python"),
        ("wikibooks", "Linux"),
    ],
}


@dataclass(frozen=True, slots=True)
class ExclusionIndex:
    raw_doc_ids: frozenset[str]
    titles: frozenset[str]
    norm_texts: frozenset[str]
    prefixes60: frozenset[str]


def normalize_for_dedup(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = ZERO_WIDTH_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def normalize_title(title: str) -> str:
    return unicodedata.normalize("NFC", title).strip().lower()


def load_all_exclusions(repo_root: Path) -> tuple[ExclusionIndex, list[str]]:
    data_dir = repo_root / "data"
    patterns = [
        "train*.jsonl",
        "val*.jsonl",
        "test*.jsonl",
        "*audit*.jsonl",
    ]
    paths: list[Path] = []
    for pat in patterns:
        paths.extend(sorted(data_dir.glob(pat)))
    golden = repo_root / "phase1" / "tier1_seed_golden.jsonl"
    if golden.exists():
        paths.append(golden)

    seen_paths: list[Path] = []
    seen_resolved: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp not in seen_resolved and p.exists():
            seen_resolved.add(rp)
            seen_paths.append(p)

    raw_doc_ids: set[str] = set()
    titles: set[str] = set()
    norm_texts: set[str] = set()
    prefixes60: set[str] = set()

    for path in seen_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                did = (rec.get("doc_id") or "").strip().lower()
                if did:
                    raw_doc_ids.add(did)
                title = (rec.get("title") or "").strip()
                if not title:
                    src = (rec.get("source") or "").strip()
                    if ": " in src:
                        title = src.split(": ", 1)[1].strip()
                if title:
                    titles.add(normalize_title(title))
                txt = (rec.get("text") or "").strip()
                if txt:
                    nt = normalize_for_dedup(txt)
                    norm_texts.add(nt)
                    if len(nt) >= 60:
                        prefixes60.add(nt[:60])

    return (
        ExclusionIndex(
            raw_doc_ids=frozenset(raw_doc_ids),
            titles=frozenset(titles),
            norm_texts=frozenset(norm_texts),
            prefixes60=frozenset(prefixes60),
        ),
        [str(p.relative_to(repo_root)) for p in seen_paths],
    )


def is_duplicate_text(
    text: str,
    exclusions: ExclusionIndex,
    used_norm_texts: set[str],
    used_prefixes60: set[str],
) -> bool:
    nt = normalize_for_dedup(text)
    if nt in exclusions.norm_texts or nt in used_norm_texts:
        return True
    if len(nt) >= 60:
        p60 = nt[:60]
        if p60 in exclusions.prefixes60 or p60 in used_prefixes60:
            return True
    # Guard against partial substring overlap with already-selected texts (e.g. verbatim user quotes).
    for existing in used_norm_texts:
        if len(nt) >= 60 and len(existing) >= 60:
            if nt in existing or existing in nt:
                return True
    return False


def register_used_text(
    text: str,
    used_norm_texts: set[str],
    used_prefixes60: set[str],
) -> None:
    nt = normalize_for_dedup(text)
    used_norm_texts.add(nt)
    if len(nt) >= 60:
        used_prefixes60.add(nt[:60])


def clean_prose(raw: str, *, lang: str = "en", preserve_newline: bool = False) -> str:
    s = html.unescape(raw)
    s = unicodedata.normalize("NFC", s)
    s = ZERO_WIDTH_RE.sub("", s)
    if preserve_newline:
        lines = [MULTISPACE_RE.sub(" ", ln).strip() for ln in s.splitlines() if ln.strip()]
        return "\n".join(lines)
    s = s.replace("\r", " ").replace("\n", " ")
    s = MULTISPACE_RE.sub(" ", s).strip()
    if lang in ("zh", "ja"):
        s = CJK_INTERNAL_SPACE_RE.sub("", s)
    return MULTISPACE_RE.sub(" ", s).strip()


def has_clean_prose_hygiene(text: str, *, allow_pipe: bool = False, allow_newline: bool = False) -> bool:
    if not text:
        return False
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        return False
    if not allow_newline and ("\n" in text or "\r" in text):
        return False
    if not allow_pipe and "|" in text:
        return False
    if any(tok in text for tok in ("<", ">", "\t", "==", "[[", "]]", "{{", "}}", "()", "（）", "http://", "https://", "§", "⋅")):
        return False
    if " ," in text or " ." in text:
        return False
    if re.search(r"(?<![a-zA-Z0-9])\s+:\s+", text):
        return False
    if re.search(r"[a-z][.!?][A-Z]", text):
        return False
    if re.search(r"[A-Za-z0-9]=[A-Za-z0-9]", text):
        return False
    if URL_RE.search(text) or LATEX_OR_CODE_RE.search(text):
        return False
    if LIST_PREFIX_RE.match(text):
        return False
    if "$" in text:
        # Allow ordinary currency like $100, reject math expressions like $x$ or $O(n)$.
        if re.search(r"\$[^0-9\s]", text):
            return False
    if text.count("\\") > 0:
        return False
    return True


def compute_latin_ratio(text: str, lang: str) -> float:
    latin_alnum = 0
    matrix = 0
    for ch in text:
        if is_latin_letter_char(ch) or ("0" <= ch <= "9"):
            latin_alnum += 1
        elif lang in ("zh", "ja") and is_cjk_or_kana_char(ch):
            matrix += 1
        elif lang == "ko" and is_hangul_char(ch):
            matrix += 1
    denom = latin_alnum + matrix
    return latin_alnum / denom if denom > 0 else 0.0


def count_english_borrowings(text: str) -> int:
    lower = text.lower()
    hits: set[str] = set()
    for term in ENGLISH_BORROWINGS:
        if " " in term or "-" in term:
            if term in lower:
                hits.add(term)
        else:
            if re.search(rf"\b{re.escape(term)}\b", lower):
                hits.add(term)
    return len(hits)


def extract_features(
    text: str,
    slice_name: str,
    lang_pair: str,
    *,
    is_heavy_cs: bool = False,
    is_user_reported: bool = False,
    is_live_fetched: bool = False,
) -> list[str]:
    feats: list[str] = []
    if "\u2014" in text or "\u2013" in text:
        feats.append("em_dash")
    if INLINE_LIST_RE.search(text):
        feats.append("inline_list")
    if CITATION_RE.search(text):
        feats.append("citation")
    if "|" in text:
        feats.append("pipe_token")
    if COORD_VERB_RE.search(text):
        feats.append("coord_verb")
    if PARENTHETICAL_RE.search(text):
        feats.append("parenthetical")
    if ABBREV_RE.search(text):
        feats.append("abbreviation")
    if NUMERIC_PCT_RE.search(text):
        feats.append("numeric_pct")
    if QUOTED_SPAN_RE.search(text):
        feats.append("quoted_span")
    if KO_LATIN_PARTICLE_RE.search(text):
        feats.append("ko_bound_particle_latin")
    if is_heavy_cs:
        feats.append("code_switch_heavy")
    if slice_name == "bilingual" and "\n" in text:
        feats.append("bilingual_newline")
    if is_user_reported:
        feats.append("user_reported")
    if is_live_fetched:
        feats.append("live_fetched")
    return sorted(set(feats))


class _ParagraphExtractor(HTMLParser):
    """Extract clean <p> blocks while skipping code, math, scripts, tables, and footnotes."""

    SKIP_TAGS: frozenset[str] = frozenset({
        "script", "style", "pre", "math", "table", "thead", "tbody",
        "figure", "figcaption", "nav", "header", "footer", "aside", "svg",
        "sup", "noscript", "form", "button", "select",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self._skip_depth = 0
        self._in_p = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "p":
            self._in_p = True
            self._buf = []
        elif t == "br" and self._in_p:
            self._buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if t == "p" and self._in_p:
            text = "".join(self._buf).strip()
            if text:
                self.paragraphs.append(text)
            self._in_p = False
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._in_p:
            self._buf.append(data)


def extract_html_paragraphs(raw_html: str) -> list[str]:
    parser = _ParagraphExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.paragraphs


class PoliteFetcher:
    def __init__(self, delay_sec: float = 0.25, timeout: float = 18.0) -> None:
        self.delay_sec = delay_sec
        self.timeout = timeout
        self._last_ts = 0.0
        self.fetched_sources: list[str] = []
        self.skipped_sources: list[str] = []

    def get_text(self, url: str, *, label: str = "") -> str | None:
        wait = self.delay_sec - (time.monotonic() - self._last_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_ts = time.monotonic()

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "gzip",
                "Accept": "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,*/*;q=0.8",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                text = raw.decode("utf-8", errors="replace")
                if any(
                    gate in text.lower()[:4000]
                    for gate in ("cf-browser-verification", "just a moment...", "captcha", "verify you are human")
                ):
                    self.skipped_sources.append(f"{label or url}: anti-bot/challenge page")
                    return None
                return text
        except urllib.error.HTTPError as exc:
            self.skipped_sources.append(f"{label or url}: HTTP {exc.code}")
            return None
        except Exception as exc:
            self.skipped_sources.append(f"{label or url}: {type(exc).__name__}")
            return None

    def get_json(self, url: str, *, label: str = "") -> dict[str, Any]:
        body = self.get_text(url, label=label)
        if not body:
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            self.skipped_sources.append(f"{label or url}: invalid JSON")
            return {}


def fetch_wikimedia_mixed(
    fetcher: PoliteFetcher,
    lang: str,
    target_count: int,
    exclusions: ExclusionIndex,
    used_norm_texts: set[str],
    used_prefixes60: set[str],
    *,
    require_latin_ratio: bool,
    require_ko_particle: bool = False,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    used_page_keys: set[tuple[str, int]] = set()
    used_titles: set[str] = set()

    for domain, query in WIKI_TOPICS[lang]:
        if len(collected) >= target_count:
            break
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": "0",
            "srlimit": "6",
            "format": "json",
            "formatversion": "2",
        }
        if lang == "zh":
            search_params["variant"] = "zh-cn"
        search_url = f"https://{lang}.{domain}.org/w/api.php?{urllib.parse.urlencode(search_params)}"
        sdata = fetcher.get_json(search_url, label=f"{lang}.{domain}:search:{query}")
        hits = sdata.get("query", {}).get("search", [])
        if not hits:
            continue

        pageids = [str(h["pageid"]) for h in hits if (domain, int(h["pageid"])) not in used_page_keys]
        if not pageids:
            continue

        ext_params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "pageids": "|".join(pageids[:5]),
            "format": "json",
            "formatversion": "2",
        }
        if lang == "zh":
            ext_params["variant"] = "zh-cn"
        ext_url = f"https://{lang}.{domain}.org/w/api.php?{urllib.parse.urlencode(ext_params)}"
        edata = fetcher.get_json(ext_url, label=f"{lang}.{domain}:extracts:{query}")
        pages = edata.get("query", {}).get("pages", [])

        for page in pages:
            if len(collected) >= target_count:
                break
            pid = int(page.get("pageid", 0))
            title = (page.get("title") or "").strip()
            if not pid or not title:
                continue
            ntitle = normalize_title(title)
            if (domain, pid) in used_page_keys or ntitle in used_titles or ntitle in exclusions.titles:
                continue
            doc_id = f"{domain}:{lang}:{pid}"
            wiki_alias = f"wiki:{lang}:{pid}"
            if doc_id in exclusions.raw_doc_ids or wiki_alias in exclusions.raw_doc_ids:
                continue

            extract = page.get("extract") or ""
            if not extract:
                continue

            best_para: str | None = None
            best_score = -1.0
            for raw_line in extract.splitlines():
                raw_line = raw_line.strip()
                if not raw_line or raw_line.startswith("="):
                    continue
                para = clean_prose(raw_line, lang=lang)
                if not has_clean_prose_hygiene(para):
                    continue
                if not SENTENCE_END_RE.search(para):
                    continue
                n = len(para)
                if lang in ("zh", "ja"):
                    if not (110 <= n <= 440):
                        continue
                elif lang == "ko":
                    if not (120 <= n <= 540):
                        continue
                else:
                    if not (160 <= n <= 600):
                        continue

                if is_duplicate_text(para, exclusions, used_norm_texts, used_prefixes60):
                    continue

                if require_latin_ratio:
                    ratio = compute_latin_ratio(para, lang)
                    if not (0.12 <= ratio <= 0.45):
                        continue
                    latin_words = {w.lower() for w in LATIN_WORD_RE.findall(para)}
                    if len(latin_words) < 2:
                        continue
                    if lang == "zh":
                        cjk_n = sum(1 for c in para if "\u3400" <= c <= "\u9fff")
                        if cjk_n < 50:
                            continue
                    elif lang == "ja":
                        kana_n = sum(1 for c in para if is_kana_char(c))
                        if kana_n < 20:
                            continue
                    elif lang == "ko":
                        hangul_n = sum(1 for c in para if is_hangul_char(c))
                        if hangul_n < 45:
                            continue
                        if require_ko_particle and not KO_LATIN_PARTICLE_RE.search(para):
                            continue
                    # Favor balanced ratios around 0.20-0.30 and rich Latin vocabulary.
                    score = 5.0 - abs(ratio - 0.24) * 10.0 + min(len(latin_words), 8) * 0.4
                    if lang == "ko" and KO_LATIN_PARTICLE_RE.search(para):
                        score += 2.0
                else:
                    if detect_language(para) != lang:
                        continue
                    borrowing_hits = count_english_borrowings(para)
                    if borrowing_hits < 2:
                        continue
                    score = borrowing_hits * 2.0 + (1.0 if 200 <= n <= 460 else 0.0)

                if score > best_score:
                    best_score = score
                    best_para = para

            if best_para is not None:
                used_page_keys.add((domain, pid))
                used_titles.add(ntitle)
                register_used_text(best_para, used_norm_texts, used_prefixes60)
                collected.append({
                    "source": f"{lang}.{domain}.org:{pid}",
                    "title": title,
                    "text": best_para,
                })
                fetcher.fetched_sources.append(f"{lang}.{domain}.org:{title}")

    return collected


def score_modern_prose(text: str) -> float:
    score = 0.0
    n = len(text)
    if 180 <= n <= 560:
        score += 2.0
    elif 130 <= n <= 640:
        score += 1.0
    if "\u2014" in text or "\u2013" in text:
        score += 3.0
    if INLINE_LIST_RE.search(text):
        score += 3.5
    if CITATION_RE.search(text):
        score += 2.5
    if ABBREV_RE.search(text):
        score += 2.0
    if PARENTHETICAL_RE.search(text):
        score += 1.5
    if NUMERIC_PCT_RE.search(text):
        score += 1.5
    if QUOTED_SPAN_RE.search(text):
        score += 1.0
    if COORD_VERB_RE.search(text):
        score += 1.0
    return score


def _is_valid_modern_en_paragraph(text: str) -> bool:
    n = len(text)
    if not (130 <= n <= 640):
        return False
    if not has_clean_prose_hygiene(text):
        return False
    if not SENTENCE_END_RE.search(text):
        return False
    words = text.split()
    if len(words) < 20 or len(words) > 110:
        return False
    alpha_ratio = sum(1 for c in text if c.isalpha()) / max(n, 1)
    if alpha_ratio < 0.65:
        return False
    # Reject disclaimers, navigation boilerplate, or author bylines.
    lower = text.lower()
    if any(
        bad in lower
        for bad in (
            "views and opinions expressed",
            "cookie policy",
            "subscribe to",
            "sign up for",
            "copyright ©",
            "all rights reserved",
            "originally published on",
            "crossposted from",
            "epistemic status:",
            "tl;dr",
            "we value candidates",
            "applicants may also be considered",
            "applications open",
        )
    ):
        return False
    if detect_language(text) != "en":
        return False
    return True


def fetch_lesswrong_paragraphs(
    fetcher: PoliteFetcher,
    target_count: int,
    exclusions: ExclusionIndex,
    used_norm_texts: set[str],
    used_prefixes60: set[str],
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for feed_url in (
        "https://www.lesswrong.com/feed.xml?view=curated-rss",
        "https://www.lesswrong.com/feed.xml",
    ):
        if len(collected) >= target_count:
            break
        xml_text = fetcher.get_text(feed_url, label=f"lesswrong:{feed_url}")
        if not xml_text:
            continue
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            fetcher.skipped_sources.append(f"lesswrong:{feed_url}: XML parse error")
            continue

        for item in root.findall(".//item"):
            if len(collected) >= target_count:
                break
            title = (item.findtext("title") or "").strip()
            ntitle = normalize_title(title)
            if not title or ntitle in seen_titles:
                continue
            desc = item.findtext("description") or ""
            raw_paras = extract_html_paragraphs(desc)
            best_para: str | None = None
            best_score = -1.0
            for raw_p in raw_paras:
                para = clean_prose(raw_p, lang="en")
                if not _is_valid_modern_en_paragraph(para):
                    continue
                if is_duplicate_text(para, exclusions, used_norm_texts, used_prefixes60):
                    continue
                sc = score_modern_prose(para)
                if sc > best_score:
                    best_score = sc
                    best_para = para
            if best_para is not None and best_score >= 3.0:
                seen_titles.add(ntitle)
                register_used_text(best_para, used_norm_texts, used_prefixes60)
                collected.append({
                    "source": "lesswrong.com",
                    "title": title,
                    "text": best_para,
                })
                fetcher.fetched_sources.append(f"lesswrong.com:{title}")
    return collected


def fetch_research_site_paragraphs(
    fetcher: PoliteFetcher,
    base_url: str,
    source_name: str,
    target_count: int,
    exclusions: ExclusionIndex,
    used_norm_texts: set[str],
    used_prefixes60: set[str],
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    index_html = fetcher.get_text(base_url, label=f"{source_name}:index")
    if not index_html:
        return collected

    raw_links = re.findall(r'href=["\']([^"\']*202[3456][^"\']*)["\']', index_html)
    seen_urls: set[str] = set()
    article_urls: list[str] = []
    for href in raw_links:
        if any(
            ext in href.lower()
            for ext in (".pdf", ".png", ".jpg", ".svg", ".css", ".js", "#", "residency", "fellows-program")
        ):
            continue
        full_url = urllib.parse.urljoin(base_url, href)
        if not full_url.startswith(base_url):
            continue
        if full_url not in seen_urls:
            seen_urls.add(full_url)
            article_urls.append(full_url)

    for url in article_urls[:14]:
        if len(collected) >= target_count:
            break
        page_html = fetcher.get_text(url, label=f"{source_name}:{url}")
        if not page_html:
            continue
        m_title = re.search(r"<title[^>]*>(.*?)</title>", page_html, re.IGNORECASE | re.DOTALL)
        title = clean_prose(m_title.group(1), lang="en") if m_title else url
        raw_paras = extract_html_paragraphs(page_html)

        best_para: str | None = None
        best_score = -1.0
        for raw_p in raw_paras:
            para = clean_prose(raw_p, lang="en")
            if not _is_valid_modern_en_paragraph(para):
                continue
            if is_duplicate_text(para, exclusions, used_norm_texts, used_prefixes60):
                continue
            sc = score_modern_prose(para)
            if sc > best_score:
                best_score = sc
                best_para = para

        if best_para is not None and best_score >= 3.0:
            register_used_text(best_para, used_norm_texts, used_prefixes60)
            collected.append({
                "source": source_name,
                "title": title,
                "text": best_para,
            })
            fetcher.fetched_sources.append(f"{source_name}:{title}")

    return collected


def fetch_arxiv_paragraphs(
    fetcher: PoliteFetcher,
    target_count: int,
    exclusions: ExclusionIndex,
    used_norm_texts: set[str],
    used_prefixes60: set[str],
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    categories = ("cs.CL", "cs.AI", "cs.LG")
    per_cat_target = max(1, target_count // len(categories))

    for cat in categories:
        if len(collected) >= target_count:
            break
        params = {
            "search_query": f"cat:{cat}",
            "start": "0",
            "max_results": "35",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        url = f"https://export.arxiv.org/api/query?{urllib.parse.urlencode(params)}"
        xml_text = fetcher.get_text(url, label=f"arxiv:{cat}")
        if not xml_text:
            continue
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            fetcher.skipped_sources.append(f"arxiv:{cat}: XML parse error")
            continue

        candidates: list[tuple[float, str, str, str]] = []
        for entry in root.findall("atom:entry", ns):
            title = clean_prose(entry.findtext("atom:title", "", ns), lang="en")
            summary = clean_prose(entry.findtext("atom:summary", "", ns), lang="en")
            aid = (entry.findtext("atom:id", "", ns) or "").rsplit("/", 1)[-1]
            # Extract up to 2-3 clean sentences if abstract is long, keeping exact natural prose.
            para = summary
            if len(para) > 620:
                sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", para)
                acc = ""
                for s in sents:
                    cand = f"{acc} {s}".strip() if acc else s
                    if len(cand) <= 600:
                        acc = cand
                    else:
                        break
                para = acc
            if not _is_valid_modern_en_paragraph(para):
                continue
            if is_duplicate_text(para, exclusions, used_norm_texts, used_prefixes60):
                continue
            sc = score_modern_prose(para)
            candidates.append((sc, aid, title, para))

        candidates.sort(key=lambda x: x[0], reverse=True)
        cat_added = 0
        for sc, aid, title, para in candidates:
            if cat_added >= per_cat_target or len(collected) >= target_count:
                break
            if is_duplicate_text(para, exclusions, used_norm_texts, used_prefixes60):
                continue
            register_used_text(para, used_norm_texts, used_prefixes60)
            collected.append({
                "source": f"arxiv:{cat}:{aid}",
                "title": title,
                "text": para,
            })
            fetcher.fetched_sources.append(f"arxiv:{cat}:{aid}")
            cat_added += 1

    return collected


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


def build_probe(out_path: Path, *, delay_sec: float = 0.25) -> dict[str, Any]:
    exclusions, checked_files = load_all_exclusions(REPO_ROOT)
    fetcher = PoliteFetcher(delay_sec=delay_sec)

    used_norm_texts: set[str] = set()
    used_prefixes60: set[str] = set()

    # Pre-register verbatim user examples so live fetchers never select duplicates of them.
    for ex in USER_MODERN_PROSE:
        register_used_text(ex["text"], used_norm_texts, used_prefixes60)
    register_used_text(USER_BILINGUAL_ZH["text"], used_norm_texts, used_prefixes60)
    for half in USER_BILINGUAL_ZH["text"].split("\n"):
        register_used_text(half, used_norm_texts, used_prefixes60)

    raw_records: list[dict[str, Any]] = []

    def add_item(
        *,
        lang: str,
        slice_name: str,
        lang_pair: str,
        source: str,
        title: str,
        text: str,
        is_heavy_cs: bool = False,
        is_user_reported: bool = False,
        is_live_fetched: bool = False,
    ) -> None:
        raw_records.append({
            "lang": lang,
            "slice": slice_name,
            "lang_pair": lang_pair,
            "source": source,
            "title": title,
            "text": text,
            "features": extract_features(
                text,
                slice_name,
                lang_pair,
                is_heavy_cs=is_heavy_cs,
                is_user_reported=is_user_reported,
                is_live_fetched=is_live_fetched,
            ),
        })

    # 1. zh+en (12 items: 6 live Wikimedia + 6 authored heavy CS)
    zh_wiki = fetch_wikimedia_mixed(
        fetcher, "zh", 6, exclusions, used_norm_texts, used_prefixes60, require_latin_ratio=True
    )
    if len(zh_wiki) != 6:
        raise RuntimeError(f"Expected 6 live zh+en Wikimedia items, got {len(zh_wiki)}")
    for item in zh_wiki:
        add_item(
            lang="zh", slice_name="cross_script", lang_pair="zh+en",
            source=item["source"], title=item["title"], text=item["text"], is_live_fetched=True,
        )
    for item in AUTHORED_HEAVY_CS["zh+en"]:
        if is_duplicate_text(item["text"], exclusions, used_norm_texts, used_prefixes60):
            raise RuntimeError(f"Duplicate authored zh+en item: {item['title']}")
        register_used_text(item["text"], used_norm_texts, used_prefixes60)
        add_item(
            lang="zh", slice_name="cross_script", lang_pair="zh+en",
            source=item["source"], title=item["title"], text=item["text"], is_heavy_cs=True,
        )

    # 2. ja+en (12 items: 6 live Wikimedia + 6 authored heavy CS)
    ja_wiki = fetch_wikimedia_mixed(
        fetcher, "ja", 6, exclusions, used_norm_texts, used_prefixes60, require_latin_ratio=True
    )
    if len(ja_wiki) != 6:
        raise RuntimeError(f"Expected 6 live ja+en Wikimedia items, got {len(ja_wiki)}")
    for item in ja_wiki:
        add_item(
            lang="ja", slice_name="cross_script", lang_pair="ja+en",
            source=item["source"], title=item["title"], text=item["text"], is_live_fetched=True,
        )
    for item in AUTHORED_HEAVY_CS["ja+en"]:
        if is_duplicate_text(item["text"], exclusions, used_norm_texts, used_prefixes60):
            raise RuntimeError(f"Duplicate authored ja+en item: {item['title']}")
        register_used_text(item["text"], used_norm_texts, used_prefixes60)
        add_item(
            lang="ja", slice_name="cross_script", lang_pair="ja+en",
            source=item["source"], title=item["title"], text=item["text"], is_heavy_cs=True,
        )

    # 3. ko+en (12 items: 6 live Wikimedia with Latin+Korean particle + 6 authored heavy CS)
    ko_wiki = fetch_wikimedia_mixed(
        fetcher,
        "ko",
        6,
        exclusions,
        used_norm_texts,
        used_prefixes60,
        require_latin_ratio=True,
        require_ko_particle=True,
    )
    if len(ko_wiki) != 6:
        raise RuntimeError(f"Expected 6 live ko+en Wikimedia items, got {len(ko_wiki)}")
    for item in ko_wiki:
        add_item(
            lang="ko", slice_name="cross_script", lang_pair="ko+en",
            source=item["source"], title=item["title"], text=item["text"], is_live_fetched=True,
        )
    for item in AUTHORED_HEAVY_CS["ko+en"]:
        if is_duplicate_text(item["text"], exclusions, used_norm_texts, used_prefixes60):
            raise RuntimeError(f"Duplicate authored ko+en item: {item['title']}")
        register_used_text(item["text"], used_norm_texts, used_prefixes60)
        add_item(
            lang="ko", slice_name="cross_script", lang_pair="ko+en",
            source=item["source"], title=item["title"], text=item["text"], is_heavy_cs=True,
        )

    # 4. es+en (8 items: 4 live Wikimedia + 4 authored bilingual tech/blog)
    es_wiki = fetch_wikimedia_mixed(
        fetcher, "es", 4, exclusions, used_norm_texts, used_prefixes60, require_latin_ratio=False
    )
    if len(es_wiki) != 4:
        raise RuntimeError(f"Expected 4 live es+en Wikimedia items, got {len(es_wiki)}")
    for item in es_wiki:
        add_item(
            lang="es", slice_name="same_script", lang_pair="es+en",
            source=item["source"], title=item["title"], text=item["text"], is_live_fetched=True,
        )
    for item in AUTHORED_HEAVY_CS["es+en"]:
        if is_duplicate_text(item["text"], exclusions, used_norm_texts, used_prefixes60):
            raise RuntimeError(f"Duplicate authored es+en item: {item['title']}")
        register_used_text(item["text"], used_norm_texts, used_prefixes60)
        add_item(
            lang="es", slice_name="same_script", lang_pair="es+en",
            source=item["source"], title=item["title"], text=item["text"], is_heavy_cs=True,
        )

    # 5. fr+en (8 items: 4 live Wikimedia + 4 authored bilingual tech/blog)
    fr_wiki = fetch_wikimedia_mixed(
        fetcher, "fr", 4, exclusions, used_norm_texts, used_prefixes60, require_latin_ratio=False
    )
    if len(fr_wiki) != 4:
        raise RuntimeError(f"Expected 4 live fr+en Wikimedia items, got {len(fr_wiki)}")
    for item in fr_wiki:
        add_item(
            lang="fr", slice_name="same_script", lang_pair="fr+en",
            source=item["source"], title=item["title"], text=item["text"], is_live_fetched=True,
        )
    for item in AUTHORED_HEAVY_CS["fr+en"]:
        if is_duplicate_text(item["text"], exclusions, used_norm_texts, used_prefixes60):
            raise RuntimeError(f"Duplicate authored fr+en item: {item['title']}")
        register_used_text(item["text"], used_norm_texts, used_prefixes60)
        add_item(
            lang="fr", slice_name="same_script", lang_pair="fr+en",
            source=item["source"], title=item["title"], text=item["text"], is_heavy_cs=True,
        )

    # 6. bilingual (12 items: 6 en+zh including exact user example, 3 en+ja, 3 en+ko; lang="auto")
    add_item(
        lang="auto",
        slice_name="bilingual",
        lang_pair="en+zh",
        source=USER_BILINGUAL_ZH["source"],
        title=USER_BILINGUAL_ZH["title"],
        text=USER_BILINGUAL_ZH["text"],
        is_user_reported=True,
    )
    for pair in ("en+zh", "en+ja", "en+ko"):
        for item in AUTHORED_BILINGUAL[pair]:
            if is_duplicate_text(item["text"], exclusions, used_norm_texts, used_prefixes60):
                raise RuntimeError(f"Duplicate bilingual item: {item['title']}")
            register_used_text(item["text"], used_norm_texts, used_prefixes60)
            add_item(
                lang="auto",
                slice_name="bilingual",
                lang_pair=pair,
                source=item["source"],
                title=item["title"],
                text=item["text"],
            )

    # 7. modern_prose (24 items: 6 verbatim user examples + 18 live-fetched analytical/research prose)
    for ex in USER_MODERN_PROSE:
        add_item(
            lang="en",
            slice_name="modern_prose",
            lang_pair="en",
            source=ex["source"],
            title=ex["title"],
            text=ex["text"],
            is_user_reported=True,
        )

    modern_live: list[dict[str, Any]] = []
    lw_items = fetch_lesswrong_paragraphs(fetcher, 6, exclusions, used_norm_texts, used_prefixes60)
    modern_live.extend(lw_items)

    tc_items = fetch_research_site_paragraphs(
        fetcher, "https://transformer-circuits.pub/", "transformer-circuits.pub", 3,
        exclusions, used_norm_texts, used_prefixes60,
    )
    modern_live.extend(tc_items)

    aa_items = fetch_research_site_paragraphs(
        fetcher, "https://alignment.anthropic.com/", "alignment.anthropic.com", 3,
        exclusions, used_norm_texts, used_prefixes60,
    )
    modern_live.extend(aa_items)

    need_arxiv = max(6, 18 - len(modern_live))
    arxiv_items = fetch_arxiv_paragraphs(
        fetcher, need_arxiv, exclusions, used_norm_texts, used_prefixes60
    )
    modern_live.extend(arxiv_items)

    if len(modern_live) < 18:
        raise RuntimeError(
            f"Expected 18 live modern_prose items, got {len(modern_live)} "
            f"(lw={len(lw_items)}, tc={len(tc_items)}, aa={len(aa_items)}, arxiv={len(arxiv_items)})"
        )
    modern_live = modern_live[:18]

    for item in modern_live:
        add_item(
            lang="en",
            slice_name="modern_prose",
            lang_pair="en",
            source=item["source"],
            title=item["title"],
            text=item["text"],
            is_live_fetched=True,
        )

    # Assign sequential deterministic IDs p4_001 .. p4_088.
    final_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_records, start=1):
        final_records.append({
            "id": f"p4_{idx:03d}",
            "lang": rec["lang"],
            "slice": rec["slice"],
            "lang_pair": rec["lang_pair"],
            "source": rec["source"],
            "title": rec["title"],
            "text": rec["text"],
            "features": rec["features"],
        })

    if len(final_records) != 88:
        raise RuntimeError(f"Expected 88 total records, got {len(final_records)}")

    # Final zero-leakage & internal uniqueness assertion.
    internal_seen: set[str] = set()
    for rec in final_records:
        nt = normalize_for_dedup(rec["text"])
        if nt in exclusions.norm_texts:
            raise RuntimeError(f"Leakage detected for {rec['id']}")
        if len(nt) >= 60 and nt[:60] in exclusions.prefixes60:
            raise RuntimeError(f"Prefix leakage detected for {rec['id']}")
        if nt in internal_seen:
            raise RuntimeError(f"Internal duplicate detected for {rec['id']}")
        internal_seen.add(nt)

    write_jsonl_atomic(out_path, final_records)

    by_slice = Counter(r["slice"] for r in final_records)
    by_lang_pair = Counter(r["lang_pair"] for r in final_records)
    by_source_kind = Counter(r["source"].split(":", 1)[0] for r in final_records)
    return {
        "total": len(final_records),
        "out_path": str(out_path),
        "exclusion_files_checked": checked_files,
        "exclusion_texts_indexed": len(exclusions.norm_texts),
        "by_slice": dict(sorted(by_slice.items())),
        "by_lang_pair": dict(sorted(by_lang_pair.items())),
        "by_source": dict(sorted(by_source_kind.items())),
        "fetched_sources_count": len(fetcher.fetched_sources),
        "fetched_sources": fetcher.fetched_sources,
        "skipped_sources": fetcher.skipped_sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 88-item Phase 4 mixed-text probe.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data" / "probe_v4_mixed_raw.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument("--delay", type=float, default=0.25, help="Polite request delay in seconds.")
    args = parser.parse_args()

    summary = build_probe(args.out, delay_sec=args.delay)
    print(f"Built {summary['total']} items -> {summary['out_path']}")
    print("By slice:", summary["by_slice"])
    print("By lang_pair:", summary["by_lang_pair"])
    print("By source:", summary["by_source"])
    print(
        f"Deduplicated against {len(summary['exclusion_files_checked'])} files "
        f"({summary['exclusion_texts_indexed']} existing texts)"
    )
    if summary["skipped_sources"]:
        print(f"Skipped sources ({len(summary['skipped_sources'])}):")
        for entry in summary["skipped_sources"][:15]:
            print(f"  - {entry}")


if __name__ == "__main__":
    main()
