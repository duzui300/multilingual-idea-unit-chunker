from __future__ import annotations

import json
import threading
from typing import Any
from urllib import error, request

import pytest

from chunker.schema import SUPPORTED_LANGS
from chunker.server import (
    create_server,
    detect_language,
    filter_breaks_by_mode,
    format_chunk_response,
)


def _utf16_slice(text: str, start_utf16: int, end_utf16: int) -> str:
    encoded = text.encode("utf-16-le")
    return encoded[start_utf16 * 2 : end_utf16 * 2].decode("utf-16-le")


class _StubChunker:
    def __init__(
        self,
        breaks_by_text: dict[str, list[dict[str, int]]],
        breaks_by_granularity: dict[tuple[str, str], list[dict[str, int]]] | None = None,
    ) -> None:
        self.breaks_by_text = breaks_by_text
        self.breaks_by_granularity = breaks_by_granularity or {}
        self.calls: list[tuple[str, str, str | None]] = []

    def predict(
        self,
        text: str,
        lang: str,
        granularity: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append((text, lang, granularity))
        if granularity is not None and (text, granularity) in self.breaks_by_granularity:
            breaks = list(self.breaks_by_granularity[(text, granularity)])
        else:
            breaks = list(self.breaks_by_text.get(text, []))
        return {
            "lang": lang,
            "text": text,
            "breaks": breaks,
        }


def _http_call(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with request.urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


@pytest.mark.parametrize(
    ("expected_lang", "sample"),
    [
        ("en", "Chunk Reader highlights one idea unit at a time without changing the DOM."),
        ("es", "El lector destaca una unidad de sentido a la vez y mantiene el diseño original."),
        ("fr", "Le lecteur met en évidence une unité de sens à la fois dans le texte."),
        ("de", "Der Leser hebt jeweils eine Sinneinheit hervor, ohne das Layout zu verändern."),
        ("it", "Il lettore evidenzia una unità di senso alla volta senza modificare la pagina."),
        ("pt", "O leitor destaca uma unidade de sentido por vez e mantém o layout original."),
        ("ja", "図書館でとても面白い本を見つけましたが、時間が足りませんでした。"),
        ("ko", "어제 도서관에서 흥미로운 책을 읽었는데 시간이 부족했습니다."),
        ("zh", "我们昨天晚上在图书馆里看了一本关于自然语言处理的书。"),
    ],
)
def test_detect_language_all_nine_v1_languages(expected_lang: str, sample: str) -> None:
    assert detect_language(sample) == expected_lang


def test_detect_language_script_precedence_and_tie_fallback() -> None:
    assert detect_language("") == "en"
    assert detect_language("   12345 !?! ") == "en"
    assert detect_language("DOM API CPU") == "en"
    assert detect_language("CSS Custom Highlight APIを使った日本語テスト") == "ja"
    assert detect_language("使用 CSS API 进行中文分块测试") == "zh"
    assert detect_language("CSS API를 사용하는 한국어 테스트") == "ko"

    # Dominant-script bilingual and intra-sentential mixed-text detection.
    bilingual_en_zh = (
        "Third, because the LLM is actively simulating emergent traits of the Assistant persona, "
        "these internal representations can shift when models are fine-tuned on narrow domains, "
        "as observed in Wang et al. (2025) and Chen et al. (2025) across diverse benchmarks.\n"
        "第三，由于LLM正在主动模拟助手角色中涌现的特征，这些内部表征可能会发生偏移，"
        "正如我们在Wang等人（2025）和Chen等人（2025）的基准测试中所观察到的那样。"
    )
    assert detect_language(bilingual_en_zh) == "en"
    assert detect_language("这篇 paper 讨论了 Transformer 的 scaling law，但实验结果并不支持作者最初的 hypothesis。") == "zh"
    assert detect_language("この研究では large language model の reasoning ability について詳しく分析している。") == "ja"
    assert detect_language("이 논문은 Transformer architecture의 효율성을 실험적으로 분석한다.") == "ko"
    assert detect_language("正如我们在Wang等人（2025）和Chen等人（2025）的研究中看到的那样，模型表现非常稳定。") == "zh"


def test_filter_breaks_by_mode_and_utf16_emoji_formatting() -> None:
    text = "Read 😀 fast, stay calm. 𠀀漢字を学ぶ。"
    raw_breaks = [
        {"char_idx": 12, "level": 1},
        {"char_idx": 23, "level": 2},
    ]

    assert filter_breaks_by_mode(raw_breaks, "fine") == raw_breaks
    assert filter_breaks_by_mode(raw_breaks, "coarse") == [{"char_idx": 23, "level": 2}]
    with pytest.raises(ValueError, match="level_mode"):
        filter_breaks_by_mode(raw_breaks, "invalid")

    fine = format_chunk_response(text, raw_breaks, lang="en", level_mode="fine", latency_ms=12.345)
    assert fine["lang"] == "en"
    assert fine["level_mode"] == "fine"
    assert fine["mode"] == "fine"
    assert fine["latency_ms"] == 12.35
    assert fine["breaks"] == raw_breaks
    assert len(fine["chunks"]) == 3
    assert fine["chunks"][0] == {
        "text": "Read 😀 fast,",
        "startOffset": 0,
        "endOffset": 13,
        "wordCount": 3,
        "endLevel": 1,
    }
    assert fine["chunks"][1] == {
        "text": "stay calm.",
        "startOffset": 14,
        "endOffset": 24,
        "wordCount": 2,
        "endLevel": 2,
    }
    assert fine["chunks"][2] == {
        "text": "𠀀漢字を学ぶ。",
        "startOffset": 25,
        "endOffset": 33,
        "wordCount": 1,
        "endLevel": 0,
    }
    for chunk in fine["chunks"]:
        assert _utf16_slice(text, chunk["startOffset"], chunk["endOffset"]) == chunk["text"]

    coarse = format_chunk_response(text, raw_breaks, lang="en", level_mode="coarse", latency_ms=8.0)
    assert coarse["level_mode"] == "coarse"
    assert coarse["mode"] == "coarse"
    assert coarse["breaks"] == [{"char_idx": 23, "level": 2}]
    assert [c["text"] for c in coarse["chunks"]] == ["Read 😀 fast, stay calm.", "𠀀漢字を学ぶ。"]
    assert coarse["chunks"][0]["startOffset"] == 0
    assert coarse["chunks"][0]["endOffset"] == 24
    assert coarse["chunks"][0]["endLevel"] == 2

    zh_text = "我们昨天去图书馆，看了一本书。"
    zh_resp = format_chunk_response(
        zh_text,
        [{"char_idx": 9, "level": 1}],
        lang="zh",
        level_mode="fine",
        latency_ms=5.0,
    )
    assert [c["wordCount"] for c in zh_resp["chunks"]] == [9, 6]


def test_http_server_health_cors_chunk_and_validation() -> None:
    en_text = "Chunk Reader 😀 highlights one idea unit. It keeps the DOM."
    ja_text = "今日は図書館で本を読み、明日また行きます。"
    stub = _StubChunker(
        {
            en_text: [
                {"char_idx": 14, "level": 1},
                {"char_idx": 40, "level": 2},
            ],
            ja_text: [
                {"char_idx": 12, "level": 1},
            ],
        },
        breaks_by_granularity={
            (en_text, "short"): [
                {"char_idx": 14, "level": 1},
                {"char_idx": 25, "level": 1},
                {"char_idx": 40, "level": 2},
                {"char_idx": 49, "level": 1},
            ],
            (en_text, "standard"): [
                {"char_idx": 14, "level": 1},
                {"char_idx": 40, "level": 2},
            ],
            (en_text, "long"): [
                {"char_idx": 40, "level": 2},
            ],
        },
    )
    server = create_server(
        stub,
        host="127.0.0.1",
        port=0,
        model_info={"model": "stub-minilm", "model_file": "model_int8.onnx"},
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        status, headers, raw = _http_call(f"{base_url}/health")
        assert status == 200
        assert headers["access-control-allow-origin"] == "*"
        health = json.loads(raw.decode("utf-8"))
        assert health == {
            "status": "ok",
            "model": "stub-minilm",
            "model_file": "model_int8.onnx",
            "languages": sorted(SUPPORTED_LANGS),
        }

        status, headers, raw = _http_call(f"{base_url}/chunk", method="OPTIONS")
        assert status == 204
        assert raw == b""
        assert headers["access-control-allow-origin"] == "*"
        assert "POST" in headers["access-control-allow-methods"]
        assert "Content-Type" in headers["access-control-allow-headers"]

        status, headers, raw = _http_call(
            f"{base_url}/chunk",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"text": en_text, "lang": "en", "level_mode": "fine"}).encode("utf-8"),
        )
        assert status == 200
        assert headers["access-control-allow-origin"] == "*"
        fine_data = json.loads(raw.decode("utf-8"))
        assert fine_data["lang"] == "en"
        assert fine_data["level_mode"] == "fine"
        assert fine_data["mode"] == "fine"
        assert stub.calls[-1] == (en_text, "en", None)
        assert isinstance(fine_data["latency_ms"], (int, float))
        assert [c["text"] for c in fine_data["chunks"]] == [
            "Chunk Reader 😀",
            "highlights one idea unit.",
            "It keeps the DOM.",
        ]
        assert fine_data["chunks"][0]["startOffset"] == 0
        assert fine_data["chunks"][0]["endOffset"] == 15
        for chunk in fine_data["chunks"]:
            assert _utf16_slice(en_text, chunk["startOffset"], chunk["endOffset"]) == chunk["text"]

        # Explicit coarse mode keeps legacy level==2 argmax filtering.
        status, _, raw = _http_call(
            f"{base_url}/chunk",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"text": en_text, "lang": "en", "level_mode": "coarse"}).encode("utf-8"),
        )
        assert status == 200
        explicit_coarse = json.loads(raw.decode("utf-8"))
        assert explicit_coarse["level_mode"] == "coarse"
        assert explicit_coarse["mode"] == "coarse"
        assert stub.calls[-1] == (en_text, "en", None)
        assert explicit_coarse["breaks"] == [{"char_idx": 40, "level": 2}]
        assert len(explicit_coarse["chunks"]) == 2

        # Auto (or omitted level_mode) + granularity invokes 3-tier neural DP per tier.
        expected_counts = {"short": 5, "standard": 3, "long": 2}
        for gran, expected_n in expected_counts.items():
            status, _, raw = _http_call(
                f"{base_url}/chunk",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps(
                    {"text": en_text, "lang": "en", "level_mode": "auto", "granularity": gran}
                ).encode("utf-8"),
            )
            assert status == 200
            dp_data = json.loads(raw.decode("utf-8"))
            assert dp_data["level_mode"] == "auto"
            assert dp_data["mode"] == f"dp:{gran}"
            assert stub.calls[-1] == (en_text, "en", gran)
            assert len(dp_data["chunks"]) == expected_n

        # Omitted level_mode with granularity also invokes neural DP.
        status, _, raw = _http_call(
            f"{base_url}/chunk",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"text": en_text, "lang": "en", "granularity": "long"}).encode("utf-8"),
        )
        assert status == 200
        omitted_lm = json.loads(raw.decode("utf-8"))
        assert omitted_lm["level_mode"] == "auto"
        assert omitted_lm["mode"] == "dp:long"
        assert stub.calls[-1] == (en_text, "en", "long")

        status, _, raw = _http_call(
            f"{base_url}/chunk",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"text": ja_text, "lang": "auto"}).encode("utf-8"),
        )
        assert status == 200
        ja_data = json.loads(raw.decode("utf-8"))
        assert ja_data["lang"] == "ja"
        assert ja_data["level_mode"] == "fine"
        assert ja_data["mode"] == "fine"
        assert stub.calls[-1] == (ja_text, "ja", None)
        assert [c["wordCount"] for c in ja_data["chunks"]] == [12, 9]

        invalid_bodies = [
            b"{not-json",
            b"[]",
            json.dumps({"lang": "en"}).encode("utf-8"),
            json.dumps({"text": 123}).encode("utf-8"),
            json.dumps({"text": "hello", "lang": "xx"}).encode("utf-8"),
            json.dumps({"text": "hello", "level_mode": "ultra"}).encode("utf-8"),
            json.dumps({"text": "hello", "granularity": "huge"}).encode("utf-8"),
        ]
        for bad_body in invalid_bodies:
            status, headers, raw = _http_call(
                f"{base_url}/chunk",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=bad_body,
            )
            assert status == 400
            assert headers["access-control-allow-origin"] == "*"
            assert "error" in json.loads(raw.decode("utf-8"))

        status, headers, _ = _http_call(f"{base_url}/unknown")
        assert status == 404
        assert headers["access-control-allow-origin"] == "*"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
