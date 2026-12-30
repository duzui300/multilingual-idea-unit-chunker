#!/usr/bin/env python3
"""Fetch a clean, zero-leakage ~3,000-item Phase 4 mixed-text and modern-prose corpus.

Stdlib only (plus chunker.server.detect_language and chunker.validator script helpers).
Targets:
  1. Cross-script mixed text (1,500): zh+en (550), ja+en (550), ko+en (400)
  2. Modern analytical essays, AI research blogs & arXiv abstracts (900, en):
     LessWrong (~300), Transformer Circuits + Anthropic Alignment (~175),
     Open ML blogs (~200), arXiv cs.CL/cs.AI/cs.LG (~225)
  3. Same-script mixed text & Bilingual blocks (600):
     es+en (200), fr+en (200), bilingual en+zh (100) / en+ja (50) / en+ko (50)

Strictly deduplicates against all existing datasets (train/val/test/audit/probe/golden)
by normalized text SHA-256 hash, 60-char prefix, canonical doc_id, and title.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import threading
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

USER_AGENT = "ChunkCorpusV4/1.0 (https://github.com/research/chunker; nlp-research@example.org)"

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
    r"\\displaystyle|\\leq\b|\\geq\b|\\approx\b|\\times\b|\\text\{|\\sqrt\b|"
    r"```|<code>|<math|\{\{|\}\}|\[\[|\]\]|\[\d+\]|\bISBN\b|\bISSN\b|\bDOI\s*:|"
    r"\barXiv\s*:|^\s*={2,}|\^\s*\{|_\s*\{|def\s+\w+\s*\(|import\s+\w+\s+as\b|"
    r"function\s*\w*\s*\(|class\s+\w+\s*[\(:]|console\.log\(|printf\(|SELECT\s+\*\s+FROM)",
    re.IGNORECASE,
)
SENTENCE_END_RE = re.compile(r"[.!?。！？…][\"'”’»」』）\)\]]*$")
LIST_PREFIX_RE = re.compile(r"^(?:[\*\-•·‣#:;!|]\s*|\d+[.\)]\s+)")
INLINE_LIST_RE = re.compile(r"\(\d{1,2}\)|\([a-z]\)")
CITATION_RE = re.compile(r"\bet al\.\s*\(?\d{4}\)?|\(\d{4}\)|等人[（(]\d{4}[）)]|\bFig\.\s*\d+")
ABBREV_RE = re.compile(r"\b(?:e\.g\.|i\.e\.|vs\.|et al\.|Fig\.|Dr\.|cf\.)", re.IGNORECASE)
NUMERIC_PCT_RE = re.compile(r"~?\d+(?:\.\d+)?%")
PARENTHETICAL_RE = re.compile(r"\([^()]{4,}\)|（[^（）]{4,}）")
LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']*[A-Za-z0-9]|[A-Za-z]{2,}")
_KO_PARTICLES_ALT = "|".join(sorted(KO_BOUND_PARTICLES, key=len, reverse=True))
KO_LATIN_PARTICLE_RE = re.compile(
    rf"[A-Za-z0-9](?:{_KO_PARTICLES_ALT})(?=[\s.,;:!?)\]\"'”’]|$)"
)
WIKI_DOC_RE_1 = re.compile(r"^(wiki(?:pedia|books|versity|source|voyage|news)?)-([a-z]{2})-(\d+)$")
WIKI_DOC_RE_2 = re.compile(r"^(wiki(?:pedia|books|versity|source|voyage|news)?):([a-z]{2}):(\d+)$")
WIKI_DOC_RE_3 = re.compile(r"^([a-z]{2})\.(wikipedia|wikibooks|wikiversity|wikisource|wikivoyage|wikinews)\.org:(\d+)$")
ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")

# Curated unambiguous English borrowings commonly embedded in Spanish and French prose.
ENGLISH_BORROWINGS: frozenset[str] = frozenset({
    "software", "hardware", "framework", "frameworks", "open source", "open-source",
    "machine learning", "deep learning", "streaming", "podcast", "podcasts",
    "cloud", "cloud computing", "dataset", "datasets", "benchmark", "benchmarks",
    "backend", "frontend", "pipeline", "pipelines", "feedback", "marketing",
    "workflow", "startup", "start-up", "startups", "hip hop", "hip-hop",
    "rock", "jazz", "blues", "punk", "pop", "folk", "metal", "indie",
    "online", "browser", "kernel", "commit", "commits", "pull request",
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
    "firewall", "malware", "ransomware", "phishing", "bluetooth", "wi-fi",
    "wifi", "router", "server", "servers", "hosting", "download", "upload",
    "streaming", "live", "single", "singles", "album", "best-seller", "bestseller",
    "blockbuster", "thriller", "spin-off", "spinoff", "trailer", "spoiler",
    "crossover", "freelance", "coworking", "crowdfunding", "ecommerce", "e-commerce",
    "fintech", "biotech", "networking", "outsourcing", "branding", "coaching",
    "design", "designer", "layout", "screenshot", "plugin", "plugins", "widget",
    "widgets", "app", "apps", "hashtag", "newsletter", "blog", "blogs", "blogger",
    "vlogger", "influencer", "mainstream", "underground", "vintage", "retro",
    "synthesizer", "sampler", "autotune", "remix", "dj", "mc", "beatbox",
    "esports", "e-sports", "speedrun", "modding", "sandbox", "roguelike",
    "multithreading", "bytecode", "compiler", "interpreter", "garbage collector",
    "open data", "data science", "data mining", "neural network", "reinforcement learning",
    "natural language processing", "computer vision", "edge computing", "devops",
    "microservices", "graphql", "rest", "json", "yaml", "html", "css", "sql", "nosql",
    "git", "gitlab", "bitbucket", "tensorflow", "pytorch", "numpy", "pandas", "rust",
})

WIKI_SEARCH_TOPICS: dict[str, list[tuple[str, str]]] = {
    "zh": [
        ("wikipedia", "机器学习"), ("wikipedia", "深度学习"), ("wikipedia", "自然语言处理"),
        ("wikipedia", "神经网络"), ("wikipedia", "大型语言模型"), ("wikipedia", "人工智能"),
        ("wikipedia", "强化学习"), ("wikipedia", "计算机视觉"), ("wikipedia", "编译器"),
        ("wikipedia", "操作系统"), ("wikipedia", "分布式系统"), ("wikipedia", "数据库"),
        ("wikipedia", "密码学"), ("wikipedia", "区块链"), ("wikipedia", "量子计算"),
        ("wikipedia", "半导体"), ("wikipedia", "集成电路"), ("wikipedia", "微处理器"),
        ("wikipedia", "计算机网络"), ("wikipedia", "TCP/IP"), ("wikipedia", "HTTPS"),
        ("wikipedia", "云计算"), ("wikipedia", "容器虚拟化"), ("wikipedia", "微服务"),
        ("wikipedia", "软件工程"), ("wikipedia", "开源软件"), ("wikipedia", "版本控制"),
        ("wikipedia", "JavaScript"), ("wikipedia", "C++"), ("wikipedia", "Java"),
        ("wikipedia", "Go语言"), ("wikipedia", "Swift"), ("wikipedia", "Kotlin"),
        ("wikipedia", "SQL"), ("wikipedia", "Redis"), ("wikipedia", "Nginx"),
        ("wikipedia", "Apache"), ("wikipedia", "Android"), ("wikipedia", "iOS"),
        ("wikipedia", "Windows"), ("wikipedia", "macOS"), ("wikipedia", "Ubuntu"),
        ("wikipedia", "电子音乐"), ("wikipedia", "合成器"), ("wikipedia", "摇滚乐"),
        ("wikipedia", "爵士乐"), ("wikipedia", "嘻哈音乐"), ("wikipedia", "电子游戏"),
        ("wikipedia", "电影特效"), ("wikipedia", "计算机图形学"), ("wikipedia", "OpenGL"),
        ("wikipedia", "语音识别"), ("wikipedia", "语言学"), ("wikipedia", "音系学"),
        ("wikipedia", "基因编辑"), ("wikipedia", "生物信息学"), ("wikipedia", "DNA测序"),
        ("wikipedia", "分子生物学"), ("wikipedia", "射电天文学"), ("wikipedia", "航天器"),
        ("wikipedia", "5G"), ("wikipedia", "Wi-Fi"), ("wikipedia", "蓝牙"),
        ("wikipedia", "USB"), ("wikipedia", "PCIe"), ("wikipedia", "GPU"),
        ("wikibooks", "Python"), ("wikibooks", "C语言"), ("wikibooks", "Java"),
        ("wikibooks", "Linux"), ("wikibooks", "HTML"), ("wikibooks", "CSS"),
        ("wikibooks", "SQL"), ("wikibooks", "JavaScript"), ("wikibooks", "Git"),
        ("wikibooks", "计算机"), ("wikibooks", "编程语言"), ("wikibooks", "数据结构"),
        ("wikiversity", "计算机科学"), ("wikiversity", "编程"), ("wikiversity", "软件"),
        ("wikiversity", "互联网"), ("wikiversity", "数学"), ("wikiversity", "电子"),
        ("wikipedia", "Python"), ("wikipedia", "Rust编程语言"), ("wikipedia", "TypeScript"),
        ("wikipedia", "HTML"), ("wikipedia", "CSS"), ("wikipedia", "HTTP"),
        ("wikipedia", "JSON"), ("wikipedia", "XML"), ("wikipedia", "GraphQL"),
        ("wikipedia", "REST"), ("wikipedia", "WebAssembly"), ("wikipedia", "WebGL"),
        ("wikipedia", "Kubernetes"), ("wikipedia", "Docker"), ("wikipedia", "GitHub"),
        ("wikipedia", "PostgreSQL"), ("wikipedia", "MySQL"), ("wikipedia", "MongoDB"),
        ("wikipedia", "SQLite"), ("wikipedia", "Elasticsearch"), ("wikipedia", "Kafka"),
        ("wikipedia", "Spark"), ("wikipedia", "Hadoop"), ("wikipedia", "PyTorch"),
        ("wikipedia", "TensorFlow"), ("wikipedia", "Scikit-learn"), ("wikipedia", "OpenCV"),
        ("wikipedia", "CUDA"), ("wikipedia", "ARM架构"), ("wikipedia", "RISC-V"),
        ("wikipedia", "x86"), ("wikipedia", "FPGA"), ("wikipedia", "ASIC"),
        ("wikipedia", "蓝牙技术"), ("wikipedia", "NFC"), ("wikipedia", "GPS"),
        ("wikipedia", "JPEG"), ("wikipedia", "PNG"), ("wikipedia", "MP3"),
        ("wikipedia", "H.264"), ("wikipedia", "AV1"), ("wikipedia", "FFmpeg"),
        ("wikipedia", "MIDI"), ("wikipedia", "DAW"), ("wikipedia", "VST"),
        ("wikipedia", "Unreal Engine"), ("wikipedia", "Unity引擎"), ("wikipedia", "Blender"),
        ("wikipedia", "Vulkan"), ("wikipedia", "DirectX"), ("wikipedia", "Metal"),
        ("wikipedia", "TLS"), ("wikipedia", "RSA加密算法"), ("wikipedia", "AES"),
        ("wikipedia", "OAuth"), ("wikipedia", "JWT"), ("wikipedia", "SSH"),
        ("wikipedia", "DNS"), ("wikipedia", "BGP"), ("wikipedia", "CDN"),
        ("wikipedia", "CRISPR"), ("wikipedia", "mRNA"), ("wikipedia", "PCR"),
        ("wikipedia", "MRI"), ("wikipedia", "CT扫描"), ("wikipedia", "LED"),
        ("wikipedia", "OLED"), ("wikipedia", "CMOS"), ("wikipedia", "LiDAR"),
    ],
    "ja": [
        ("wikipedia", "機械学習"), ("wikipedia", "深層学習"), ("wikipedia", "自然言語処理"),
        ("wikipedia", "ニューラルネットワーク"), ("wikipedia", "大規模言語モデル"), ("wikipedia", "人工知能"),
        ("wikipedia", "強化学習"), ("wikipedia", "コンピュータビジョン"), ("wikipedia", "コンパイラ"),
        ("wikipedia", "オペレーティングシステム"), ("wikipedia", "分散システム"), ("wikipedia", "データベース"),
        ("wikipedia", "暗号技術"), ("wikipedia", "ブロックチェーン"), ("wikipedia", "量子コンピュータ"),
        ("wikipedia", "半導体"), ("wikipedia", "集積回路"), ("wikipedia", "マイクロプロセッサ"),
        ("wikipedia", "コンピュータネットワーク"), ("wikipedia", "TCP/IP"), ("wikipedia", "HTTPS"),
        ("wikipedia", "クラウドコンピューティング"), ("wikipedia", "仮想化"), ("wikipedia", "マイクロサービス"),
        ("wikipedia", "ソフトウェア工学"), ("wikipedia", "オープンソース"), ("wikipedia", "バージョン管理"),
        ("wikipedia", "JavaScript"), ("wikipedia", "C++"), ("wikipedia", "Java"),
        ("wikipedia", "Go言語"), ("wikipedia", "Swift"), ("wikipedia", "Kotlin"),
        ("wikipedia", "Ruby"), ("wikipedia", "Redis"), ("wikipedia", "Nginx"),
        ("wikipedia", "Apache"), ("wikipedia", "Android"), ("wikipedia", "iOS"),
        ("wikipedia", "Windows"), ("wikipedia", "macOS"), ("wikipedia", "Ubuntu"),
        ("wikipedia", "電子音楽"), ("wikipedia", "シンセサイザー"), ("wikipedia", "ロック音楽"),
        ("wikipedia", "ジャズ"), ("wikipedia", "ヒップホップ"), ("wikipedia", "コンピュータゲーム"),
        ("wikipedia", "VFX"), ("wikipedia", "3次元コンピュータグラフィックス"), ("wikipedia", "OpenGL"),
        ("wikipedia", "音声認識"), ("wikipedia", "言語学"), ("wikipedia", "ゲノム編集"),
        ("wikipedia", "バイオインフォマティクス"), ("wikipedia", "DNAシーケンシング"),
        ("wikipedia", "宇宙探査機"), ("wikipedia", "5G"), ("wikipedia", "Wi-Fi"),
        ("wikipedia", "Bluetooth"), ("wikipedia", "USB"), ("wikipedia", "GPU"),
        ("wikipedia", "LLVM"), ("wikipedia", "React"), ("wikipedia", "Vue.js"),
        ("wikibooks", "Python"), ("wikibooks", "C言語"), ("wikibooks", "Java"),
        ("wikibooks", "Linux"), ("wikibooks", "HTML"), ("wikibooks", "CSS"),
        ("wikibooks", "SQL"), ("wikibooks", "JavaScript"), ("wikibooks", "Rust"),
        ("wikibooks", "Ruby"), ("wikibooks", "プログラミング"), ("wikibooks", "コンピュータ"),
        ("wikiversity", "コンピュータ"), ("wikiversity", "プログラミング"), ("wikiversity", "情報科学"),
        ("wikipedia", "TypeScript"), ("wikipedia", "Rust"), ("wikipedia", "HTML"),
        ("wikipedia", "CSS"), ("wikipedia", "JSON"), ("wikipedia", "XML"),
        ("wikipedia", "GraphQL"), ("wikipedia", "WebAssembly"), ("wikipedia", "WebGL"),
        ("wikipedia", "Kubernetes"), ("wikipedia", "Docker"), ("wikipedia", "GitHub"),
        ("wikipedia", "PostgreSQL"), ("wikipedia", "MySQL"), ("wikipedia", "MongoDB"),
        ("wikipedia", "SQLite"), ("wikipedia", "PyTorch"), ("wikipedia", "TensorFlow"),
        ("wikipedia", "OpenCV"), ("wikipedia", "CUDA"), ("wikipedia", "ARMアーキテクチャ"),
        ("wikipedia", "RISC-V"), ("wikipedia", "FPGA"), ("wikipedia", "ASIC"),
        ("wikipedia", "JPEG"), ("wikipedia", "PNG"), ("wikipedia", "MP3"),
        ("wikipedia", "H.264"), ("wikipedia", "FFmpeg"), ("wikipedia", "MIDI"),
        ("wikipedia", "DAW"), ("wikipedia", "Unreal Engine"), ("wikipedia", "Unity"),
        ("wikipedia", "Blender"), ("wikipedia", "Vulkan"), ("wikipedia", "DirectX"),
        ("wikipedia", "TLS"), ("wikipedia", "RSA暗号"), ("wikipedia", "AES"),
        ("wikipedia", "OAuth"), ("wikipedia", "SSH"), ("wikipedia", "DNS"),
        ("wikipedia", "CRISPR"), ("wikipedia", "mRNA"), ("wikipedia", "MRI"),
        ("wikipedia", "OLED"), ("wikipedia", "CMOS"), ("wikipedia", "LiDAR"),
    ],
    "ko": [
        ("wikipedia", "기계 학습"), ("wikipedia", "딥 러닝"), ("wikipedia", "자연어 처리"),
        ("wikipedia", "인공 신경망"), ("wikipedia", "대형 언어 모델"), ("wikipedia", "인공지능"),
        ("wikipedia", "강화 학습"), ("wikipedia", "컴퓨터 비전"), ("wikipedia", "컴파일러"),
        ("wikipedia", "운영 체제"), ("wikipedia", "분산 컴퓨팅"), ("wikipedia", "데이터베이스"),
        ("wikipedia", "암호학"), ("wikipedia", "블록체인"), ("wikipedia", "양자 컴퓨터"),
        ("wikipedia", "반도체"), ("wikipedia", "집적 회로"), ("wikipedia", "마이크로프로세서"),
        ("wikipedia", "컴퓨터 네트워크"), ("wikipedia", "TCP/IP"), ("wikipedia", "HTTPS"),
        ("wikipedia", "클라우드 컴퓨팅"), ("wikipedia", "가상화"), ("wikipedia", "마이크로서비스"),
        ("wikipedia", "소프트웨어 공학"), ("wikipedia", "오픈 소스"), ("wikipedia", "버전 관리"),
        ("wikipedia", "JavaScript"), ("wikipedia", "C++"), ("wikipedia", "Java"),
        ("wikipedia", "Go 프로그래밍 언어"), ("wikipedia", "Swift"), ("wikipedia", "Kotlin"),
        ("wikipedia", "Redis"), ("wikipedia", "Nginx"), ("wikipedia", "Apache"),
        ("wikipedia", "Android"), ("wikipedia", "iOS"), ("wikipedia", "Windows"),
        ("wikipedia", "macOS"), ("wikipedia", "Ubuntu"), ("wikipedia", "전자 음악"),
        ("wikipedia", "신시사이저"), ("wikipedia", "록 음악"), ("wikipedia", "재즈"),
        ("wikipedia", "힙합"), ("wikipedia", "비디오 게임"), ("wikipedia", "컴퓨터 그래픽스"),
        ("wikipedia", "OpenGL"), ("wikipedia", "음성 인식"), ("wikipedia", "언어학"),
        ("wikipedia", "유전자 편집"), ("wikipedia", "생물정보학"), ("wikipedia", "DNA 염기서열 분석"),
        ("wikipedia", "우주 탐사선"), ("wikipedia", "5G"), ("wikipedia", "와이파이"),
        ("wikipedia", "블루투스"), ("wikipedia", "USB"), ("wikipedia", "GPU"),
        ("wikipedia", "React"), ("wikipedia", "LLVM"), ("wikipedia", "TensorFlow"),
        ("wikipedia", "K-pop"), ("wikipedia", "웹 브라우저"), ("wikipedia", "프로그래밍 언어"),
        ("wikibooks", "파이썬"), ("wikibooks", "C 언어"), ("wikibooks", "자바"),
        ("wikibooks", "리눅스"), ("wikibooks", "HTML"), ("wikibooks", "JavaScript"),
        ("wikibooks", "SQL"), ("wikibooks", "프로그래밍"), ("wikibooks", "컴퓨터"),
        ("wikiversity", "컴퓨터"), ("wikiversity", "프로그래밍"), ("wikiversity", "정보"),
        ("wikipedia", "TypeScript"), ("wikipedia", "Rust"), ("wikipedia", "HTML"),
        ("wikipedia", "CSS"), ("wikipedia", "JSON"), ("wikipedia", "XML"),
        ("wikipedia", "GraphQL"), ("wikipedia", "WebAssembly"), ("wikipedia", "Kubernetes"),
        ("wikipedia", "Docker"), ("wikipedia", "GitHub"), ("wikipedia", "PostgreSQL"),
        ("wikipedia", "MySQL"), ("wikipedia", "MongoDB"), ("wikipedia", "SQLite"),
        ("wikipedia", "PyTorch"), ("wikipedia", "CUDA"), ("wikipedia", "ARM 아키텍처"),
        ("wikipedia", "RISC-V"), ("wikipedia", "FPGA"), ("wikipedia", "JPEG"),
        ("wikipedia", "MP3"), ("wikipedia", "H.264"), ("wikipedia", "FFmpeg"),
        ("wikipedia", "MIDI"), ("wikipedia", "Unreal Engine"), ("wikipedia", "Unity"),
        ("wikipedia", "Blender"), ("wikipedia", "Vulkan"), ("wikipedia", "DirectX"),
        ("wikipedia", "TLS"), ("wikipedia", "RSA 암호"), ("wikipedia", "OAuth"),
        ("wikipedia", "SSH"), ("wikipedia", "DNS"), ("wikipedia", "CRISPR"),
        ("wikipedia", "OLED"), ("wikipedia", "CMOS"), ("wikipedia", "API"),
    ],
    "es": [
        ("wikipedia", "Inteligencia artificial"), ("wikipedia", "Aprendizaje automático"),
        ("wikipedia", "Aprendizaje profundo"), ("wikipedia", "Procesamiento de lenguajes naturales"),
        ("wikipedia", "Ingeniería de software"), ("wikipedia", "Computación en la nube"),
        ("wikipedia", "Desarrollo web"), ("wikipedia", "Sistema operativo"),
        ("wikipedia", "Base de datos"), ("wikipedia", "Ciberseguridad"),
        ("wikipedia", "Videojuego"), ("wikipedia", "Música electrónica"),
        ("wikipedia", "Música rock"), ("wikipedia", "Jazz"), ("wikipedia", "Rap"),
        ("wikipedia", "Cine de ciencia ficción"), ("wikipedia", "Streaming de video"),
        ("wikipedia", "Comercio electrónico"), ("wikipedia", "Empresa emergente"),
        ("wikipedia", "Mercadotecnia digital"), ("wikipedia", "Red social"),
        ("wikipedia", "Teléfonos inteligentes"), ("wikipedia", "JavaScript"),
        ("wikipedia", "Java lenguaje"), ("wikipedia", "Lenguaje C++"),
        ("wikipedia", "Arquitectura de software"), ("wikipedia", "Microservicios"),
        ("wikipedia", "Contenedor de software"), ("wikipedia", "DevOps"),
        ("wikipedia", "Criptomoneda"), ("wikipedia", "Realidad virtual"),
        ("wikipedia", "Diseño gráfico"), ("wikipedia", "Producción musical"),
        ("wikibooks", "Programación"), ("wikibooks", "Python"), ("wikibooks", "Linux"),
        ("wikibooks", "JavaScript"), ("wikibooks", "SQL"), ("wikibooks", "HTML"),
        ("wikipedia", "Software libre"), ("wikipedia", "Código abierto"),
        ("wikipedia", "Hardware"), ("wikipedia", "Framework"), ("wikipedia", "Streaming"),
        ("wikipedia", "Podcast"), ("wikipedia", "Blockchain"), ("wikipedia", "Big data"),
        ("wikipedia", "Kubernetes"), ("wikipedia", "Docker"), ("wikipedia", "GitHub"),
        ("wikipedia", "Git"), ("wikipedia", "Python"), ("wikipedia", "Rust"),
        ("wikipedia", "TypeScript"), ("wikipedia", "Linux"), ("wikipedia", "Android"),
        ("wikipedia", "Windows"), ("wikipedia", "macOS"), ("wikipedia", "Navegador web"),
        ("wikipedia", "Servidor web"), ("wikipedia", "API"), ("wikipedia", "JSON"),
        ("wikipedia", "SQL"), ("wikipedia", "PostgreSQL"), ("wikipedia", "MySQL"),
        ("wikipedia", "TensorFlow"), ("wikipedia", "PyTorch"), ("wikipedia", "ChatGPT"),
        ("wikipedia", "YouTube"), ("wikipedia", "Spotify"), ("wikipedia", "Netflix"),
        ("wikipedia", "Twitch"), ("wikipedia", "eSports"), ("wikipedia", "Hip hop"),
        ("wikipedia", "Heavy metal"), ("wikipedia", "Punk"), ("wikipedia", "Indie rock"),
        ("wikipedia", "Pop rock"), ("wikipedia", "Synthpop"), ("wikipedia", "Techno"),
        ("wikipedia", "Banda sonora"), ("wikipedia", "Efectos especiales"),
        ("wikipedia", "Malware"), ("wikipedia", "Ransomware"), ("wikipedia", "Phishing"),
        ("wikipedia", "Cortafuegos"), ("wikipedia", "Wi-Fi"), ("wikipedia", "Bluetooth"),
        ("wikipedia", "Crowdfunding"), ("wikipedia", "Fintech"), ("wikipedia", "Coworking"),
        ("wikipedia", "Blog"), ("wikipedia", "Influencer"), ("wikipedia", "Marketing"),
        ("wikipedia", "Bestseller"), ("wikipedia", "Blockbuster"), ("wikipedia", "Spin-off"),
        ("wikipedia", "Algoritmo"), ("wikipedia", "Red neuronal"), ("wikipedia", "Compilador"),
        ("wikipedia", "Interfaz de usuario"), ("wikipedia", "Código fuente"), ("wikipedia", "Depuración"),
        ("wikipedia", "Memoria caché"), ("wikipedia", "Protocolo de red"), ("wikipedia", "Enrutador"),
        ("wikipedia", "Servidor"), ("wikipedia", "Aplicación móvil"), ("wikipedia", "Tableta"),
        ("wikipedia", "Consola de videojuegos"), ("wikipedia", "Realidad aumentada"), ("wikipedia", "Metaverso"),
        ("wikipedia", "Inteligencia de negocios"), ("wikipedia", "Ciencia de datos"), ("wikipedia", "Minería de datos"),
        ("wikipedia", "Música pop"), ("wikipedia", "Blues"), ("wikipedia", "Música folk"),
        ("wikipedia", "Disc-jockey"), ("wikipedia", "Remezcla"), ("wikipedia", "Tráiler"),
        ("wikipedia", "Superventas"), ("wikipedia", "Comercio móvil"), ("wikipedia", "Subcontratación"),
    ],
    "fr": [
        ("wikipedia", "Intelligence artificielle"), ("wikipedia", "Apprentissage automatique"),
        ("wikipedia", "Apprentissage profond"), ("wikipedia", "Traitement automatique des langues"),
        ("wikipedia", "Génie logiciel"), ("wikipedia", "Informatique en nuage"),
        ("wikipedia", "Développement web"), ("wikipedia", "Système d'exploitation"),
        ("wikipedia", "Base de données"), ("wikipedia", "Cybersécurité"),
        ("wikipedia", "Jeu vidéo"), ("wikipedia", "Musique électronique"),
        ("wikipedia", "Rock"), ("wikipedia", "Jazz"), ("wikipedia", "Rap"),
        ("wikipedia", "Cinéma de science-fiction"), ("wikipedia", "Vidéo à la demande"),
        ("wikipedia", "Commerce électronique"), ("wikipedia", "Jeune pousse"),
        ("wikipedia", "Marketing numérique"), ("wikipedia", "Réseau social"),
        ("wikipedia", "Smartphone"), ("wikipedia", "JavaScript"),
        ("wikipedia", "Java langage"), ("wikipedia", "C++"),
        ("wikipedia", "Architecture logicielle"), ("wikipedia", "Microservices"),
        ("wikipedia", "Conteneurisation"), ("wikipedia", "DevOps"),
        ("wikipedia", "Cryptomonnaie"), ("wikipedia", "Réalité virtuelle"),
        ("wikipedia", "Design graphique"), ("wikipedia", "Production musicale"),
        ("wikibooks", "Programmation"), ("wikibooks", "Python"), ("wikibooks", "Linux"),
        ("wikibooks", "JavaScript"), ("wikibooks", "SQL"), ("wikibooks", "HTML"),
        ("wikipedia", "Open source"), ("wikipedia", "Logiciel libre"),
        ("wikipedia", "Framework"), ("wikipedia", "Streaming"), ("wikipedia", "Podcast"),
        ("wikipedia", "Blockchain"), ("wikipedia", "Big data"), ("wikipedia", "Cloud computing"),
        ("wikipedia", "Kubernetes"), ("wikipedia", "Docker"), ("wikipedia", "GitHub"),
        ("wikipedia", "Git"), ("wikipedia", "Python"), ("wikipedia", "Rust"),
        ("wikipedia", "TypeScript"), ("wikipedia", "Linux"), ("wikipedia", "Android"),
        ("wikipedia", "Windows"), ("wikipedia", "macOS"), ("wikipedia", "Navigateur web"),
        ("wikipedia", "Serveur web"), ("wikipedia", "Interface de programmation"),
        ("wikipedia", "JSON"), ("wikipedia", "SQL"), ("wikipedia", "PostgreSQL"),
        ("wikipedia", "TensorFlow"), ("wikipedia", "PyTorch"), ("wikipedia", "ChatGPT"),
        ("wikipedia", "YouTube"), ("wikipedia", "Spotify"), ("wikipedia", "Netflix"),
        ("wikipedia", "Twitch"), ("wikipedia", "Esport"), ("wikipedia", "Hip-hop"),
        ("wikipedia", "Heavy metal"), ("wikipedia", "Punk rock"), ("wikipedia", "Rock indépendant"),
        ("wikipedia", "Synthpop"), ("wikipedia", "Techno"), ("wikipedia", "Bande originale"),
        ("wikipedia", "Effets spéciaux"), ("wikipedia", "Logiciel malveillant"),
        ("wikipedia", "Rançongiciel"), ("wikipedia", "Hameçonnage"), ("wikipedia", "Pare-feu"),
        ("wikipedia", "Wi-Fi"), ("wikipedia", "Bluetooth"), ("wikipedia", "Financement participatif"),
        ("wikipedia", "Fintech"), ("wikipedia", "Coworking"), ("wikipedia", "Blog"),
        ("wikipedia", "Influenceur"), ("wikipedia", "Marketing"), ("wikipedia", "Best-seller"),
        ("wikipedia", "Blockbuster"), ("wikipedia", "Spin-off"), ("wikipedia", "Start-up"),
        ("wikipedia", "Algorithme"), ("wikipedia", "Réseau de neurones"), ("wikipedia", "Compilateur"),
        ("wikipedia", "Interface utilisateur"), ("wikipedia", "Code source"), ("wikipedia", "Débogage"),
        ("wikipedia", "Mémoire cache"), ("wikipedia", "Routeur"), ("wikipedia", "Serveur informatique"),
        ("wikipedia", "Application mobile"), ("wikipedia", "Tablette tactile"), ("wikipedia", "Console de jeux vidéo"),
        ("wikipedia", "Réalité augmentée"), ("wikipedia", "Science des données"), ("wikipedia", "Exploration de données"),
        ("wikipedia", "Musique pop"), ("wikipedia", "Blues"), ("wikipedia", "Disc jockey"),
        ("wikipedia", "Remix"), ("wikipedia", "Bande-annonce"), ("wikipedia", "Externalisation"),
    ],
}

BILINGUAL_EN_QUERIES: tuple[str, ...] = (
    "climate change", "renewable energy", "quantum mechanics", "evolutionary biology",
    "neuroscience", "urban planning", "public transit", "architecture",
    "economic history", "international trade", "monetary policy", "supply chain",
    "printing press", "industrial revolution", "scientific method", "astronomy",
    "plate tectonics", "oceanography", "ecology", "biodiversity",
    "vaccination", "antibiotics", "genetics", "cell biology",
    "cryptography", "information theory", "operating system", "internet protocol",
    "semiconductor", "fiber optics", "battery technology", "solar power",
    "nuclear fusion", "aerodynamics", "robotics", "autonomous vehicle",
    "classical music", "cinema history", "photography", "painting",
    "philosophy of mind", "cognitive psychology", "linguistics", "writing system",
    "archaeology", "ancient history", "maritime trade", "cartography",
    "agriculture", "food science", "fermentation", "materials science",
    "metallurgy", "polymer chemistry", "thermodynamics", "optics",
)


def normalize_for_dedup(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = ZERO_WIDTH_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def normalize_title(title: str) -> str:
    return unicodedata.normalize("NFC", title).strip().lower()


def canonical_doc_keys(doc_id: str | None, source: str | None) -> set[str]:
    keys: set[str] = set()
    if doc_id:
        s = doc_id.strip().lower()
        if s:
            keys.add(s)
            for rx in (WIKI_DOC_RE_1, WIKI_DOC_RE_2):
                m = rx.match(s)
                if m:
                    proj = "wikipedia" if m.group(1) == "wiki" else m.group(1)
                    keys.add(f"wm:{proj}:{m.group(2)}:{m.group(3)}")
            if "arxiv" in s:
                ma = ARXIV_ID_RE.search(s)
                if ma:
                    keys.add(f"arxiv:{ma.group(1)}")
    if source:
        s = source.strip().lower()
        if s:
            m3 = WIKI_DOC_RE_3.match(s)
            if m3:
                keys.add(f"wm:{m3.group(2)}:{m3.group(1)}:{m3.group(3)}")
            for rx in (WIKI_DOC_RE_1, WIKI_DOC_RE_2):
                m = rx.match(s)
                if m:
                    proj = "wikipedia" if m.group(1) == "wiki" else m.group(1)
                    keys.add(f"wm:{proj}:{m.group(2)}:{m.group(3)}")
            if "arxiv" in s:
                ma = ARXIV_ID_RE.search(s)
                if ma:
                    keys.add(f"arxiv:{ma.group(1)}")
    return keys


@dataclass(frozen=True, slots=True)
class ExclusionIndex:
    doc_keys: frozenset[str]
    titles: frozenset[str]
    text_hashes: frozenset[str]
    prefixes60: frozenset[str]
    checked_files: tuple[str, ...]


def load_all_exclusions(repo_root: Path) -> ExclusionIndex:
    data_dir = repo_root / "data"
    patterns = [
        "train*.jsonl",
        "val*.jsonl",
        "test*.jsonl",
        "*audit*.jsonl",
        "probe_v4_mixed*.jsonl",
    ]
    paths: list[Path] = []
    for pat in patterns:
        paths.extend(sorted(data_dir.glob(pat)))
    golden = repo_root / "phase1" / "tier1_seed_golden.jsonl"
    if golden.exists():
        paths.append(golden)

    seen_resolved: set[Path] = set()
    files: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen_resolved and p.exists():
            seen_resolved.add(rp)
            files.append(p)

    doc_keys: set[str] = set()
    titles: set[str] = set()
    text_hashes: set[str] = set()
    prefixes60: set[str] = set()

    for path in files:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                doc_keys.update(canonical_doc_keys(rec.get("doc_id"), rec.get("source")))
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
                    text_hashes.add(hashlib.sha256(nt.encode("utf-8")).hexdigest())
                    if len(nt) >= 60:
                        prefixes60.add(nt[:60])
                    if "\n" in txt:
                        for part in txt.splitlines():
                            part = part.strip()
                            if part:
                                npart = normalize_for_dedup(part)
                                text_hashes.add(hashlib.sha256(npart.encode("utf-8")).hexdigest())
                                if len(npart) >= 60:
                                    prefixes60.add(npart[:60])

    return ExclusionIndex(
        doc_keys=frozenset(doc_keys),
        titles=frozenset(titles),
        text_hashes=frozenset(text_hashes),
        prefixes60=frozenset(prefixes60),
        checked_files=tuple(str(p.relative_to(repo_root)) for p in files),
    )


class DedupGuard:
    """Thread-safe zero-leakage and internal deduplication registry."""

    def __init__(self, exclusions: ExclusionIndex) -> None:
        self.exclusions = exclusions
        self._lock = threading.Lock()
        self.used_hashes: set[str] = set()
        self.used_prefixes60: set[str] = set()
        self.used_doc_keys: set[str] = set()

    def is_excluded_doc(self, doc_id: str | None, source: str | None, title: str | None = None) -> bool:
        keys = canonical_doc_keys(doc_id, source)
        if keys & self.exclusions.doc_keys:
            return True
        if title and normalize_title(title) in self.exclusions.titles:
            return True
        return False

    def try_claim_text(self, text: str, doc_id: str | None = None, source: str | None = None) -> bool:
        nt = normalize_for_dedup(text)
        h = hashlib.sha256(nt.encode("utf-8")).hexdigest()
        p60 = nt[:60] if len(nt) >= 60 else ""
        keys = canonical_doc_keys(doc_id, source)
        sub_hashes: list[tuple[str, str]] = []
        if "\n" in text:
            for part in text.splitlines():
                part = part.strip()
                if part:
                    np = normalize_for_dedup(part)
                    sub_hashes.append((hashlib.sha256(np.encode("utf-8")).hexdigest(), np[:60] if len(np) >= 60 else ""))

        with self._lock:
            if keys & self.exclusions.doc_keys:
                return False
            if h in self.exclusions.text_hashes or h in self.used_hashes:
                return False
            if p60 and (p60 in self.exclusions.prefixes60 or p60 in self.used_prefixes60):
                return False
            for sh, sp60 in sub_hashes:
                if sh in self.exclusions.text_hashes or sh in self.used_hashes:
                    return False
                if sp60 and (sp60 in self.exclusions.prefixes60 or sp60 in self.used_prefixes60):
                    return False
            self.used_hashes.add(h)
            if p60:
                self.used_prefixes60.add(p60)
            for sh, sp60 in sub_hashes:
                self.used_hashes.add(sh)
                if sp60:
                    self.used_prefixes60.add(sp60)
            self.used_doc_keys.update(keys)
            return True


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


def has_clean_prose_hygiene(text: str, *, allow_newline: bool = False) -> bool:
    if not text:
        return False
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        return False
    if not allow_newline and ("\n" in text or "\r" in text):
        return False
    if "|" in text:
        return False
    if any(tok in text for tok in ("<", ">", "\t", "==", "[[", "]]", "{{", "}}", "()", "（）", "http://", "https://", "§", "⋅", "│", "┌", "└")):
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
    if "$" in text and re.search(r"\$[^0-9\s]", text):
        return False
    if text.count("\\") > 0:
        return False
    if text.count("{") > 0 or text.count("}") > 0:
        return False
    # Reject symbol/code-heavy text
    sym_n = sum(1 for ch in text if ch in "{}[]<>;=+-*/\\^_`~@#$")
    if sym_n / max(len(text), 1) > 0.04:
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


class _ParagraphExtractor(HTMLParser):
    """Extract clean <p> blocks while skipping code, math, scripts, tables, nav, and footnotes."""

    SKIP_TAGS: frozenset[str] = frozenset({
        "script", "style", "pre", "math", "table", "thead", "tbody",
        "figure", "figcaption", "nav", "header", "footer", "aside", "svg",
        "sup", "noscript", "form", "button", "select", "textarea", "blockquote",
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


class HostRateLimitedFetcher:
    """Thread-safe polite HTTP fetcher with per-host pacing, gzip, and clean retries."""

    def __init__(self, per_host_delay: float = 0.15, timeout: float = 20.0, max_retries: int = 2) -> None:
        self.per_host_delay = per_host_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self._locks_guard = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}
        self._host_last_ts: dict[str, float] = {}
        self._skipped_lock = threading.Lock()
        self.skipped_sources: list[str] = []

    def _get_host_lock(self, host: str) -> threading.Lock:
        with self._locks_guard:
            lk = self._host_locks.get(host)
            if lk is None:
                lk = threading.Lock()
                self._host_locks[host] = lk
            return lk

    def _record_skip(self, msg: str) -> None:
        with self._skipped_lock:
            self.skipped_sources.append(msg)

    def request_text(
        self,
        url: str,
        *,
        data: bytes | None = None,
        content_type: str | None = None,
        label: str = "",
        extra_delay: float = 0.0,
    ) -> str | None:
        host = urllib.parse.urlsplit(url).netloc.lower()
        host_lock = self._get_host_lock(host)
        delay = max(self.per_host_delay, extra_delay)

        for attempt in range(self.max_retries + 1):
            with host_lock:
                wait = delay - (time.monotonic() - self._host_last_ts.get(host, 0.0))
                if wait > 0:
                    time.sleep(wait)
                self._host_last_ts[host] = time.monotonic()

            hdrs = {
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "gzip",
                "Accept": "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,*/*;q=0.8",
            }
            if content_type:
                hdrs["Content-Type"] = content_type
            req = urllib.request.Request(url, data=data, headers=hdrs)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                        raw = gzip.decompress(raw)
                    text = raw.decode("utf-8", errors="replace")
                    head = text.lower()[:4000]
                    if not head.lstrip().startswith("{") and any(
                        gate in head
                        for gate in (
                            "cf-browser-verification",
                            "just a moment...",
                            "captcha",
                            "verify you are human",
                            "access denied",
                        )
                    ):
                        self._record_skip(f"{label or url}: anti-bot/challenge page")
                        return None
                    return text
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1) + random.uniform(0.1, 0.5))
                    continue
                self._record_skip(f"{label or url}: HTTP {exc.code}")
                return None
            except Exception as exc:
                if attempt < self.max_retries:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                self._record_skip(f"{label or url}: {type(exc).__name__}")
                return None
        return None

    def get_json(self, url: str, *, data: bytes | None = None, content_type: str | None = None, label: str = "") -> dict[str, Any]:
        body = self.request_text(url, data=data, content_type=content_type, label=label)
        if not body:
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            self._record_skip(f"{label or url}: invalid JSON")
            return {}


def _is_valid_modern_en_paragraph(text: str) -> bool:
    n = len(text)
    if not (130 <= n <= 720):
        return False
    if not has_clean_prose_hygiene(text):
        return False
    if not SENTENCE_END_RE.search(text):
        return False
    words = text.split()
    if len(words) < 20 or len(words) > 125:
        return False
    alpha_ratio = sum(1 for c in text if c.isalpha()) / max(n, 1)
    if alpha_ratio < 0.65:
        return False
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
            "we are hiring",
            "apply here",
            "join our team",
            "fellows program",
            "table of contents",
            "citation needed",
            "bibtex",
            "doi:",
            "acknowledgments",
            "funding statement",
        )
    ):
        return False
    if detect_language(text) != "en":
        return False
    return True


def _score_modern_prose(text: str) -> float:
    score = 0.0
    n = len(text)
    if 180 <= n <= 560:
        score += 2.0
    elif 130 <= n <= 680:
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
    return score


def _trim_to_sentences(text: str, max_chars: int, *, lang: str = "en") -> str:
    if len(text) <= max_chars:
        return text
    if lang in ("zh", "ja"):
        parts = re.split(r"(?<=[。！？])", text)
        sep = ""
    else:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z가-힣\"“‘\(])", text)
        sep = " "
    acc = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        cand = f"{acc}{sep}{p}" if acc else p
        if len(cand) <= max_chars:
            acc = cand
        else:
            break
    return acc


def fetch_wikimedia_slice(
    fetcher: HostRateLimitedFetcher,
    guard: DedupGuard,
    *,
    lang: str,
    target_count: int,
    slice_name: str,
    lang_pair: str,
    domain_label: str,
    require_latin_ratio: bool,
    max_per_doc: int = 4,
    preexisting_doc_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    if target_count <= 0:
        return collected
    seen_pages: set[tuple[str, int]] = set()
    doc_counts: dict[str, int] = dict(preexisting_doc_counts or {})
    topics = list(WIKI_SEARCH_TOPICS[lang])

    for proj, query in topics:
        if len(collected) >= target_count:
            break
        gen_params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "0",
            "gsrlimit": "20",
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "exlimit": "20",
            "format": "json",
            "formatversion": "2",
        }
        if lang == "zh":
            gen_params["variant"] = "zh-cn"
        gurl = f"https://{lang}.{proj}.org/w/api.php?{urllib.parse.urlencode(gen_params)}"
        edata = fetcher.get_json(gurl, label=f"{lang}.{proj}:gsearch:{query}")
        pages = edata.get("query", {}).get("pages", [])

        for page in pages:
            if len(collected) >= target_count:
                break
            pid = int(page.get("pageid", 0))
            title = (page.get("title") or "").strip()
            extract = page.get("extract") or ""
            if not pid or not title or not extract or (proj, pid) in seen_pages:
                continue
            seen_pages.add((proj, pid))
            doc_id = f"{proj}:{lang}:{pid}"
            src = f"{lang}.{proj}.org:{pid}"
            if doc_counts.get(doc_id, 0) >= max_per_doc:
                continue
            if guard.is_excluded_doc(doc_id, src, title):
                continue

            scored_paras: list[tuple[float, str]] = []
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
                    if not (120 <= n <= 560):
                        continue
                elif lang == "ko":
                    if not (120 <= n <= 620):
                        continue
                else:
                    if not (140 <= n <= 700):
                        continue

                if require_latin_ratio:
                    ratio = compute_latin_ratio(para, lang)
                    if not (0.10 <= ratio <= 0.45):
                        continue
                    latin_words = {w.lower() for w in LATIN_WORD_RE.findall(para)}
                    if len(latin_words) < 2:
                        continue
                    if lang == "zh":
                        cjk_n = sum(1 for c in para if "\u3400" <= c <= "\u9fff")
                        if cjk_n < 45:
                            continue
                    elif lang == "ja":
                        kana_n = sum(1 for c in para if is_kana_char(c))
                        if kana_n < 18:
                            continue
                    elif lang == "ko":
                        hangul_n = sum(1 for c in para if is_hangul_char(c))
                        if hangul_n < 40:
                            continue
                    sc = 5.0 - abs(ratio - 0.22) * 10.0 + min(len(latin_words), 10) * 0.35
                    if lang == "ko" and KO_LATIN_PARTICLE_RE.search(para):
                        sc += 3.0
                else:
                    if detect_language(para) != lang:
                        continue
                    hits_n = count_english_borrowings(para)
                    if hits_n < 2:
                        continue
                    sc = hits_n * 2.0 + (1.0 if 180 <= n <= 520 else 0.0)

                scored_paras.append((sc, para))

            scored_paras.sort(key=lambda x: x[0], reverse=True)
            for _, para in scored_paras:
                if doc_counts.get(doc_id, 0) >= max_per_doc or len(collected) >= target_count:
                    break
                if not guard.try_claim_text(para, doc_id=doc_id, source=src):
                    continue
                collected.append({
                    "doc_id": doc_id,
                    "lang": lang,
                    "slice": slice_name,
                    "lang_pair": lang_pair,
                    "domain": domain_label,
                    "source": src,
                    "title": title,
                    "text": para,
                })
                doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

    return collected


def fetch_lesswrong(
    fetcher: HostRateLimitedFetcher,
    guard: DedupGuard,
    target_count: int,
    max_per_doc: int = 5,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    seen_post_ids: set[str] = set()

    for view in ("curated", "top", "new"):
        offset = 0
        while len(collected) < target_count and offset < 240:
            query = (
                '{ posts(input: { terms: { view: "' + view + '", limit: 20, offset: ' + str(offset) + ' } }) '
                '{ results { _id title pageUrl htmlBody } } }'
            )
            payload = json.dumps({"query": query}).encode("utf-8")
            data = fetcher.get_json(
                "https://www.lesswrong.com/graphql",
                data=payload,
                content_type="application/json",
                label=f"lesswrong:{view}:{offset}",
            )
            posts = data.get("data", {}).get("posts", {}).get("results", [])
            if not posts:
                break
            offset += len(posts)

            for post in posts:
                if len(collected) >= target_count:
                    break
                pid = (post.get("_id") or "").strip()
                title = clean_prose(post.get("title") or "", lang="en")
                body = post.get("htmlBody") or ""
                if not pid or not title or not body or pid in seen_post_ids:
                    continue
                seen_post_ids.add(pid)
                doc_id = f"lesswrong:{pid}"
                if guard.is_excluded_doc(doc_id, "lesswrong.com", title):
                    continue

                raw_paras = extract_html_paragraphs(body)
                cands: list[tuple[float, str]] = []
                for rp in raw_paras:
                    para = clean_prose(rp, lang="en")
                    if not _is_valid_modern_en_paragraph(para):
                        continue
                    cands.append((_score_modern_prose(para), para))
                cands.sort(key=lambda x: x[0], reverse=True)

                added = 0
                for _, para in cands:
                    if added >= max_per_doc or len(collected) >= target_count:
                        break
                    if not guard.try_claim_text(para, doc_id=doc_id, source="lesswrong.com"):
                        continue
                    collected.append({
                        "doc_id": doc_id,
                        "lang": "en",
                        "slice": "modern_prose",
                        "lang_pair": "en",
                        "domain": "modern_prose",
                        "source": "lesswrong.com",
                        "title": title,
                        "text": para,
                    })
                    added += 1
    return collected


def fetch_research_site(
    fetcher: HostRateLimitedFetcher,
    guard: DedupGuard,
    *,
    base_url: str,
    source_name: str,
    target_count: int,
    link_pattern: str,
    max_articles: int = 60,
    max_per_doc: int = 5,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    index_html = fetcher.request_text(base_url, label=f"{source_name}:index")
    if not index_html:
        return collected

    raw_links = re.findall(link_pattern, index_html)
    seen_urls: set[str] = set()
    article_urls: list[str] = []
    for href in raw_links:
        lower = href.lower()
        if any(
            bad in lower
            for bad in (".pdf", ".png", ".jpg", ".svg", ".css", ".js", "#", "residency", "fellows-program", "careers", "jobs", "apply")
        ):
            continue
        full_url = urllib.parse.urljoin(base_url, href)
        if not full_url.startswith(base_url.rstrip("/")):
            continue
        if full_url not in seen_urls:
            seen_urls.add(full_url)
            article_urls.append(full_url)

    for url in article_urls[:max_articles]:
        if len(collected) >= target_count:
            break
        page_html = fetcher.request_text(url, label=f"{source_name}:{url}")
        if not page_html:
            continue
        m_title = re.search(r"<title[^>]*>(.*?)</title>", page_html, re.IGNORECASE | re.DOTALL)
        title = clean_prose(m_title.group(1), lang="en") if m_title else url
        slug = urllib.parse.urlsplit(url).path.strip("/").replace("/", "_") or "index"
        doc_id = f"{source_name}:{slug}"
        if guard.is_excluded_doc(doc_id, source_name, title):
            continue

        raw_paras = extract_html_paragraphs(page_html)
        cands: list[tuple[float, str]] = []
        for rp in raw_paras:
            para = clean_prose(rp, lang="en")
            if not _is_valid_modern_en_paragraph(para):
                continue
            cands.append((_score_modern_prose(para), para))
        cands.sort(key=lambda x: x[0], reverse=True)

        added = 0
        for _, para in cands:
            if added >= max_per_doc or len(collected) >= target_count:
                break
            if not guard.try_claim_text(para, doc_id=doc_id, source=source_name):
                continue
            collected.append({
                "doc_id": doc_id,
                "lang": "en",
                "slice": "modern_prose",
                "lang_pair": "en",
                "domain": "modern_prose",
                "source": source_name,
                "title": title,
                "text": para,
            })
            added += 1

    return collected


def fetch_rss_or_atom_blog(
    fetcher: HostRateLimitedFetcher,
    guard: DedupGuard,
    *,
    feed_url: str,
    source_name: str,
    target_count: int,
    fetch_full_page: bool = False,
    max_per_doc: int = 5,
    max_items: int = 60,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    xml_text = fetcher.request_text(feed_url, label=f"feed:{source_name}")
    if not xml_text:
        return collected
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return collected

    atom_ns = "{http://www.w3.org/2005/Atom}"
    content_ns = "{http://purl.org/rss/1.0/modules/content/}"

    entries: list[tuple[str, str, str]] = []
    for item in root.findall(".//item"):
        title = clean_prose(item.findtext("title") or "", lang="en")
        link = (item.findtext("link") or "").strip()
        body = (item.findtext(f"{content_ns}encoded") or item.findtext("description") or "").strip()
        if title and (link or body):
            entries.append((title, link, body))

    if not entries:
        for entry in root.findall(f".//{atom_ns}entry"):
            title = clean_prose(entry.findtext(f"{atom_ns}title") or "", lang="en")
            link_el = entry.find(f"{atom_ns}link")
            link = (link_el.attrib.get("href") or "").strip() if link_el is not None else ""
            body = (entry.findtext(f"{atom_ns}content") or entry.findtext(f"{atom_ns}summary") or "").strip()
            if title and (link or body):
                entries.append((title, link, body))

    for title, link, body in entries[:max_items]:
        if len(collected) >= target_count:
            break
        slug = urllib.parse.urlsplit(link).path.strip("/").replace("/", "_") if link else hashlib.md5(title.encode()).hexdigest()[:10]
        doc_id = f"{source_name}:{slug}"
        if guard.is_excluded_doc(doc_id, source_name, title):
            continue

        html_src = body
        if fetch_full_page and link:
            page_html = fetcher.request_text(link, label=f"{source_name}:{slug}")
            if page_html:
                html_src = page_html

        raw_paras = extract_html_paragraphs(html_src)
        cands: list[tuple[float, str]] = []
        for rp in raw_paras:
            para = clean_prose(rp, lang="en")
            if not _is_valid_modern_en_paragraph(para):
                continue
            cands.append((_score_modern_prose(para), para))
        cands.sort(key=lambda x: x[0], reverse=True)

        added = 0
        for _, para in cands:
            if added >= max_per_doc or len(collected) >= target_count:
                break
            if not guard.try_claim_text(para, doc_id=doc_id, source=source_name):
                continue
            collected.append({
                "doc_id": doc_id,
                "lang": "en",
                "slice": "modern_prose",
                "lang_pair": "en",
                "domain": "modern_prose",
                "source": source_name,
                "title": title,
                "text": para,
            })
            added += 1

    return collected


def fetch_arxiv(
    fetcher: HostRateLimitedFetcher,
    guard: DedupGuard,
    target_count: int,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    categories = ("cs.CL", "cs.AI", "cs.LG")
    per_cat = (target_count + len(categories) - 1) // len(categories)

    for cat in categories:
        if len(collected) >= target_count:
            break
        cat_added = 0
        for start in (0, 120):
            if cat_added >= per_cat or len(collected) >= target_count:
                break
            params = {
                "search_query": f"cat:{cat}",
                "start": str(start),
                "max_results": "120",
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
            url = f"https://export.arxiv.org/api/query?{urllib.parse.urlencode(params)}"
            xml_text = fetcher.request_text(url, label=f"arxiv:{cat}:{start}", extra_delay=1.5)
            if not xml_text:
                continue
            try:
                root = ET.fromstring(xml_text)
            except ET.ParseError:
                continue

            cands: list[tuple[float, str, str, str]] = []
            for entry in root.findall("atom:entry", ns):
                title = clean_prose(entry.findtext("atom:title", "", ns), lang="en")
                summary = clean_prose(entry.findtext("atom:summary", "", ns), lang="en")
                aid = (entry.findtext("atom:id", "", ns) or "").rsplit("/", 1)[-1]
                if not aid or not summary:
                    continue
                doc_id = f"arxiv:{cat}:{aid}"
                if guard.is_excluded_doc(doc_id, doc_id, title):
                    continue
                para = _trim_to_sentences(summary, 680, lang="en")
                if not _is_valid_modern_en_paragraph(para):
                    continue
                cands.append((_score_modern_prose(para), aid, title, para))

            cands.sort(key=lambda x: x[0], reverse=True)
            for _, aid, title, para in cands:
                if cat_added >= per_cat or len(collected) >= target_count:
                    break
                doc_id = f"arxiv:{cat}:{aid}"
                if not guard.try_claim_text(para, doc_id=doc_id, source=doc_id):
                    continue
                collected.append({
                    "doc_id": doc_id,
                    "lang": "en",
                    "slice": "modern_prose",
                    "lang_pair": "en",
                    "domain": "modern_prose",
                    "source": doc_id,
                    "title": title,
                    "text": para,
                })
                cat_added += 1

    return collected


def _extract_clean_lead_chunk(extract: str, *, lang: str, min_chars: int, max_chars: int) -> str | None:
    for raw_line in extract.splitlines():
        raw_line = raw_line.strip()
        if not raw_line or raw_line.startswith("="):
            continue
        para = clean_prose(raw_line, lang=lang)
        if not has_clean_prose_hygiene(para):
            continue
        trimmed = _trim_to_sentences(para, max_chars, lang=lang)
        if not trimmed or len(trimmed) < min_chars or not SENTENCE_END_RE.search(trimmed):
            continue
        if lang == "en" and detect_language(trimmed) != "en":
            continue
        if lang == "zh" and sum(1 for c in trimmed if "\u3400" <= c <= "\u9fff") < 35:
            continue
        if lang == "ja" and sum(1 for c in trimmed if is_kana_char(c)) < 15:
            continue
        if lang == "ko" and sum(1 for c in trimmed if is_hangul_char(c)) < 30:
            continue
        return trimmed
    return None


def fetch_bilingual_pair(
    fetcher: HostRateLimitedFetcher,
    guard: DedupGuard,
    *,
    target_lang: str,
    target_count: int,
    query_slice: tuple[str, ...],
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    seen_en_pids: set[int] = set()
    lang_pair = f"en+{target_lang}"

    for query in query_slice:
        if len(collected) >= target_count:
            break
        s_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": "0",
            "srlimit": "15",
            "format": "json",
            "formatversion": "2",
        }
        surl = f"https://en.wikipedia.org/w/api.php?{urllib.parse.urlencode(s_params)}"
        sdata = fetcher.get_json(surl, label=f"bilingual:{lang_pair}:search:{query}")
        hits = sdata.get("query", {}).get("search", [])
        if not hits:
            continue

        en_pids: list[str] = []
        for h in hits:
            pid = int(h.get("pageid", 0))
            title = (h.get("title") or "").strip()
            if not pid or pid in seen_en_pids:
                continue
            seen_en_pids.add(pid)
            if guard.is_excluded_doc(f"wikipedia:en:{pid}", f"en.wikipedia.org:{pid}", title):
                continue
            en_pids.append(str(pid))

        if not en_pids:
            continue

        # Fetch EN intro extracts + langlinks to target_lang
        ll_params = {
            "action": "query",
            "prop": "extracts|langlinks",
            "exintro": "1",
            "explaintext": "1",
            "lllang": target_lang,
            "lllimit": "50",
            "pageids": "|".join(en_pids[:12]),
            "format": "json",
            "formatversion": "2",
        }
        ll_url = f"https://en.wikipedia.org/w/api.php?{urllib.parse.urlencode(ll_params)}"
        ll_data = fetcher.get_json(ll_url, label=f"bilingual:{lang_pair}:ll:{query}")
        pages = ll_data.get("query", {}).get("pages", [])

        en_candidates: dict[str, tuple[int, str, str]] = {}
        for page in pages:
            en_pid = int(page.get("pageid", 0))
            en_title = (page.get("title") or "").strip()
            lls = page.get("langlinks") or []
            if not en_pid or not lls:
                continue
            target_title = (lls[0].get("title") or "").strip()
            if not target_title:
                continue
            en_para = _extract_clean_lead_chunk(
                page.get("extract") or "",
                lang="en",
                min_chars=120,
                max_chars=380,
            )
            if not en_para:
                continue
            en_candidates[target_title] = (en_pid, en_title, en_para)

        if not en_candidates:
            continue

        titles_list = list(en_candidates.keys())
        for i in range(0, len(titles_list), 10):
            if len(collected) >= target_count:
                break
            t_batch = titles_list[i : i + 10]
            t_params = {
                "action": "query",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "titles": "|".join(t_batch),
                "format": "json",
                "formatversion": "2",
            }
            if target_lang == "zh":
                t_params["variant"] = "zh-cn"
            t_url = f"https://{target_lang}.wikipedia.org/w/api.php?{urllib.parse.urlencode(t_params)}"
            t_data = fetcher.get_json(t_url, label=f"bilingual:{lang_pair}:target:{query}:{i}")
            t_pages = t_data.get("query", {}).get("pages", [])

            norm_map = {
                (m.get("to") or ""): (m.get("from") or "")
                for m in (t_data.get("query", {}).get("normalized") or [])
            }
            for tp in t_pages:
                if len(collected) >= target_count:
                    break
                t_pid = int(tp.get("pageid", 0))
                t_title = (tp.get("title") or "").strip()
                if not t_pid or not t_title:
                    continue
                orig_t_title = norm_map.get(t_title, t_title)
                if orig_t_title not in en_candidates:
                    continue
                en_pid, en_title, en_para = en_candidates[orig_t_title]
                if guard.is_excluded_doc(f"wikipedia:{target_lang}:{t_pid}", f"{target_lang}.wikipedia.org:{t_pid}", t_title):
                    continue
                t_min = 70 if target_lang in ("zh", "ja") else 90
                t_max = 320 if target_lang in ("zh", "ja") else 340
                t_para = _extract_clean_lead_chunk(
                    tp.get("extract") or "",
                    lang=target_lang,
                    min_chars=t_min,
                    max_chars=t_max,
                )
                if not t_para:
                    continue
                combined = f"{en_para}\n{t_para}"
                if not (200 <= len(combined) <= 750):
                    continue
                if not has_clean_prose_hygiene(combined, allow_newline=True):
                    continue

                doc_id = f"bilingual:{lang_pair}:en:{en_pid}:{target_lang}:{t_pid}"
                src = f"en.wikipedia.org:{en_pid}+{target_lang}.wikipedia.org:{t_pid}"
                if not guard.try_claim_text(combined, doc_id=doc_id, source=src):
                    continue

                collected.append({
                    "doc_id": doc_id,
                    "lang": detect_language(combined),
                    "slice": "bilingual",
                    "lang_pair": lang_pair,
                    "domain": "bilingual_pair",
                    "source": src,
                    "title": f"{en_title} / {t_title}",
                    "text": combined,
                })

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


def build_corpus(out_path: Path, *, workers: int = 8, resume: bool = False) -> dict[str, Any]:
    t0 = time.monotonic()
    exclusions = load_all_exclusions(REPO_ROOT)
    guard = DedupGuard(exclusions)
    fetcher = HostRateLimitedFetcher(per_host_delay=0.10, timeout=20.0, max_retries=2)

    existing_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    preexisting_doc_counts: dict[str, int] = Counter()
    if resume and out_path.exists():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not guard.try_claim_text(rec["text"], doc_id=rec.get("doc_id"), source=rec.get("source")):
                    continue
                preexisting_doc_counts[rec["doc_id"]] += 1
                sl = rec["slice"]
                lp = rec["lang_pair"]
                src = rec["source"]
                if sl in ("cross_script", "same_script"):
                    existing_by_bucket[lp].append(rec)
                elif sl == "bilingual":
                    existing_by_bucket[f"bi_{lp.split('+')[1]}"].append(rec)
                elif sl == "modern_prose":
                    if src.startswith("lesswrong"):
                        existing_by_bucket["lesswrong"].append(rec)
                    elif src.startswith("arxiv"):
                        existing_by_bucket["arxiv"].append(rec)
                    elif src in ("transformer-circuits.pub", "alignment.anthropic.com"):
                        existing_by_bucket["anthropic"].append(rec)
                    else:
                        existing_by_bucket["ml_blogs"].append(rec)
        print(
            "[fetch_corpus_v4] resumed existing counts:",
            {k: len(v) for k, v in sorted(existing_by_bucket.items())},
            flush=True,
        )

    def _need(bucket: str, target: int) -> int:
        return max(0, target - len(existing_by_bucket.get(bucket, [])))

    # Launch independent source families concurrently across distinct hosts.
    results: dict[str, list[dict[str, Any]]] = {k: list(v) for k, v in existing_by_bucket.items()}

    def _run_modern_blogs() -> list[dict[str, Any]]:
        need = _need("ml_blogs", 200)
        if need <= 0:
            return []
        out: list[dict[str, Any]] = []
        out.extend(
            fetch_rss_or_atom_blog(
                fetcher,
                guard,
                feed_url="https://lilianweng.github.io/index.xml",
                source_name="lilianweng.github.io",
                target_count=min(75, need),
                fetch_full_page=True,
                max_per_doc=5,
                max_items=35,
            )
        )
        if len(out) < need:
            out.extend(
                fetch_research_site(
                    fetcher,
                    guard,
                    base_url="https://colah.github.io/",
                    source_name="colah.github.io",
                    target_count=min(45, need - len(out)),
                    link_pattern=r'href=["\']([^"\']*posts/[^"\']*)["\']',
                    max_articles=25,
                    max_per_doc=5,
                )
            )
        if len(out) < need:
            out.extend(
                fetch_rss_or_atom_blog(
                    fetcher,
                    guard,
                    feed_url="https://karpathy.github.io/feed.xml",
                    source_name="karpathy.github.io",
                    target_count=min(45, need - len(out)),
                    fetch_full_page=False,
                    max_per_doc=5,
                    max_items=25,
                )
            )
        if len(out) < need:
            out.extend(
                fetch_rss_or_atom_blog(
                    fetcher,
                    guard,
                    feed_url="https://huggingface.co/blog/feed.xml",
                    source_name="huggingface.co/blog",
                    target_count=min(45, need - len(out)),
                    fetch_full_page=True,
                    max_per_doc=4,
                    max_items=30,
                )
            )
        if len(out) < need:
            out.extend(
                fetch_rss_or_atom_blog(
                    fetcher,
                    guard,
                    feed_url="https://jalammar.github.io/feed.xml",
                    source_name="jalammar.github.io",
                    target_count=need - len(out),
                    fetch_full_page=False,
                    max_per_doc=5,
                    max_items=25,
                )
            )
        return out[:need]

    def _run_anthropic_sites() -> list[dict[str, Any]]:
        need = _need("anthropic", 175)
        if need <= 0:
            return []
        out: list[dict[str, Any]] = []
        tc = fetch_research_site(
            fetcher,
            guard,
            base_url="https://transformer-circuits.pub/",
            source_name="transformer-circuits.pub",
            target_count=min(100, need),
            link_pattern=r'href=["\']([^"\']*202[123456][^"\']*)["\']',
            max_articles=45,
            max_per_doc=5,
        )
        out.extend(tc)
        if len(out) < need:
            aa = fetch_research_site(
                fetcher,
                guard,
                base_url="https://alignment.anthropic.com/",
                source_name="alignment.anthropic.com",
                target_count=need - len(out),
                link_pattern=r'href=["\']([^"\']*202[3456][^"\']*)["\']',
                max_articles=45,
                max_per_doc=5,
            )
            out.extend(aa)
        return out[:need]

    jobs: dict[str, Any] = {
        "zh+en": lambda: fetch_wikimedia_slice(
            fetcher, guard, lang="zh", target_count=_need("zh+en", 550),
            slice_name="cross_script", lang_pair="zh+en", domain_label="mixed_zh_en",
            require_latin_ratio=True, max_per_doc=4, preexisting_doc_counts=preexisting_doc_counts,
        ),
        "ja+en": lambda: fetch_wikimedia_slice(
            fetcher, guard, lang="ja", target_count=_need("ja+en", 550),
            slice_name="cross_script", lang_pair="ja+en", domain_label="mixed_ja_en",
            require_latin_ratio=True, max_per_doc=4, preexisting_doc_counts=preexisting_doc_counts,
        ),
        "ko+en": lambda: fetch_wikimedia_slice(
            fetcher, guard, lang="ko", target_count=_need("ko+en", 400),
            slice_name="cross_script", lang_pair="ko+en", domain_label="mixed_ko_en",
            require_latin_ratio=True, max_per_doc=4, preexisting_doc_counts=preexisting_doc_counts,
        ),
        "es+en": lambda: fetch_wikimedia_slice(
            fetcher, guard, lang="es", target_count=_need("es+en", 200),
            slice_name="same_script", lang_pair="es+en", domain_label="mixed_es_en",
            require_latin_ratio=False, max_per_doc=4, preexisting_doc_counts=preexisting_doc_counts,
        ),
        "fr+en": lambda: fetch_wikimedia_slice(
            fetcher, guard, lang="fr", target_count=_need("fr+en", 200),
            slice_name="same_script", lang_pair="fr+en", domain_label="mixed_fr_en",
            require_latin_ratio=False, max_per_doc=4, preexisting_doc_counts=preexisting_doc_counts,
        ),
        "lesswrong": lambda: fetch_lesswrong(fetcher, guard, target_count=_need("lesswrong", 300), max_per_doc=5) if _need("lesswrong", 300) > 0 else [],
        "anthropic": _run_anthropic_sites,
        "ml_blogs": _run_modern_blogs,
        "arxiv": lambda: fetch_arxiv(fetcher, guard, target_count=_need("arxiv", 225)) if _need("arxiv", 225) > 0 else [],
        "bi_zh": lambda: fetch_bilingual_pair(
            fetcher, guard, target_lang="zh", target_count=_need("bi_zh", 100), query_slice=BILINGUAL_EN_QUERIES[:28],
        ) if _need("bi_zh", 100) > 0 else [],
        "bi_ja": lambda: fetch_bilingual_pair(
            fetcher, guard, target_lang="ja", target_count=_need("bi_ja", 50), query_slice=BILINGUAL_EN_QUERIES[28:42],
        ) if _need("bi_ja", 50) > 0 else [],
        "bi_ko": lambda: fetch_bilingual_pair(
            fetcher, guard, target_lang="ko", target_count=_need("bi_ko", 50), query_slice=BILINGUAL_EN_QUERIES[42:],
        ) if _need("bi_ko", 50) > 0 else [],
    }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fmap = {pool.submit(fn): name for name, fn in jobs.items()}
        for fut in as_completed(fmap):
            name = fmap[fut]
            recs = fut.result()
            results.setdefault(name, []).extend(recs)
            print(
                f"[fetch_corpus_v4] {name:10s} -> +{len(recs)} (total {len(results[name])}, {time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    # Top up modern_prose to 900 cleanly if any single blog yielded below target.
    modern_all = results["lesswrong"] + results["anthropic"] + results["ml_blogs"] + results["arxiv"]
    if len(modern_all) < 900:
        shortfall = 900 - len(modern_all)
        print(f"[fetch_corpus_v4] topping up modern_prose by {shortfall} from LessWrong...", flush=True)
        extra = fetch_lesswrong(fetcher, guard, target_count=shortfall, max_per_doc=5)
        results["lesswrong"].extend(extra)
        modern_all = results["lesswrong"] + results["anthropic"] + results["ml_blogs"] + results["arxiv"]

    ordered_keys = (
        "zh+en", "ja+en", "ko+en",
        "lesswrong", "anthropic", "ml_blogs", "arxiv",
        "es+en", "fr+en",
        "bi_zh", "bi_ja", "bi_ko",
    )
    all_raw: list[dict[str, Any]] = []
    for k in ordered_keys:
        all_raw.extend(results.get(k, []))

    final_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(all_raw, start=1):
        final_records.append({
            "id": f"v4_{idx:04d}",
            "doc_id": rec["doc_id"],
            "lang": rec["lang"],
            "slice": rec["slice"],
            "lang_pair": rec["lang_pair"],
            "domain": rec["domain"],
            "source": rec["source"],
            "title": rec["title"],
            "text": rec["text"],
        })

    # Final independent zero-leakage & internal uniqueness audit.
    seen_hashes: set[str] = set()
    leak_text = 0
    leak_doc = 0
    dup_internal = 0
    for rec in final_records:
        h = text_sha256(rec["text"])
        if h in exclusions.text_hashes:
            leak_text += 1
        if h in seen_hashes:
            dup_internal += 1
        seen_hashes.add(h)
        if canonical_doc_keys(rec["doc_id"], rec["source"]) & exclusions.doc_keys:
            leak_doc += 1

    if leak_text or leak_doc or dup_internal:
        raise RuntimeError(
            f"Zero-leakage audit FAILED: leak_text={leak_text}, leak_doc={leak_doc}, dup_internal={dup_internal}"
        )

    write_jsonl_atomic(out_path, final_records)

    lengths = sorted(len(r["text"]) for r in final_records)
    def _pct(p: float) -> int:
        if not lengths:
            return 0
        return lengths[min(len(lengths) - 1, int(round((len(lengths) - 1) * p)))]

    by_slice = Counter(r["slice"] for r in final_records)
    by_pair = Counter(r["lang_pair"] for r in final_records)
    by_source = Counter(r["source"].split(":", 1)[0] for r in final_records)
    distinct_docs = len({r["doc_id"] for r in final_records})

    em_dash_n = sum(1 for r in final_records if "\u2014" in r["text"] or "\u2013" in r["text"])
    citation_n = sum(1 for r in final_records if CITATION_RE.search(r["text"]))
    inline_list_n = sum(1 for r in final_records if INLINE_LIST_RE.search(r["text"]))
    abbrev_n = sum(1 for r in final_records if ABBREV_RE.search(r["text"]))
    ko_particle_n = sum(1 for r in final_records if r["lang_pair"] == "ko+en" and KO_LATIN_PARTICLE_RE.search(r["text"]))

    return {
        "total": len(final_records),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "out_path": str(out_path),
        "distinct_doc_ids": distinct_docs,
        "by_slice": dict(sorted(by_slice.items())),
        "by_lang_pair": dict(sorted(by_pair.items())),
        "by_source": dict(sorted(by_source.items())),
        "length_chars": {
            "min": lengths[0] if lengths else 0,
            "p10": _pct(0.10),
            "median": int(statistics.median(lengths)) if lengths else 0,
            "p90": _pct(0.90),
            "max": lengths[-1] if lengths else 0,
        },
        "feature_coverage": {
            "em_dash": em_dash_n,
            "citation": citation_n,
            "inline_list": inline_list_n,
            "abbreviation": abbrev_n,
            "ko_latin_bound_particle": ko_particle_n,
        },
        "zero_leakage_audit": {
            "exclusion_files_checked": len(exclusions.checked_files),
            "excluded_text_hashes": len(exclusions.text_hashes),
            "excluded_doc_keys": len(exclusions.doc_keys),
            "text_leaks": leak_text,
            "doc_id_leaks": leak_doc,
            "internal_duplicates": dup_internal,
        },
        "skipped_sources_count": len(fetcher.skipped_sources),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch ~3,000-item Phase 4 mixed-text & modern-prose corpus.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data" / "raw_corpus_v4.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent fetcher worker count")
    parser.add_argument("--resume", action="store_true", help="Top up existing output file to target quotas")
    args = parser.parse_args()

    summary = build_corpus(args.out, workers=args.workers, resume=args.resume)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
