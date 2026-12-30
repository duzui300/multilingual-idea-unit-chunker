from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chunker.inference import (
    align_char_breaks_to_tokens,
    decode_probs_to_breaks_dp,
    decode_token_predictions_to_breaks,
)
from chunker.validator import validate_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_train_module() -> Any:
    path = REPO_ROOT / "scripts" / "train_and_eval.py"
    spec = importlib.util.spec_from_file_location("train_and_eval_tested", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fused_closing_and_opening_punct_rewind_argmax_and_dp() -> None:
    train_mod = _load_train_module()

    # Case 1 (ja): fused '。「' token should rewind to right after '。' instead of being dropped.
    text_ja = "交響曲とも呼ばれる。「管弦楽の曲」である。"
    # Indices: 交(0)響(1)曲(2)と(3)も(4)呼(5)ば(6)れ(7)る(8)。(9)「(10)管(11)弦(12)楽(13)の(14)曲(15)」(16)で(17)あ(18)る(19)。(20)
    offsets_ja = [(0, 5), (5, 9), (9, 11), (11, 16), (16, 21)]
    gold_ja = [{"char_idx": 10, "level": 2}]

    labels_ja = align_char_breaks_to_tokens(text_ja, offsets_ja, gold_ja)
    assert labels_ja == [0, 0, 2, 0, 0]
    decoded_ja = decode_token_predictions_to_breaks(text_ja, offsets_ja, labels_ja, "ja")
    assert decoded_ja == [{"char_idx": 10, "level": 2}]
    assert validate_record(text_ja, decoded_ja, "ja").ok
    assert train_mod.decode_token_predictions_to_breaks(text_ja, offsets_ja, labels_ja, "ja") == decoded_ja

    # DP path must also recover the sentence boundary at char_idx=10 with level=2.
    probs_ja = [
        (0.95, 0.03, 0.02),
        (0.95, 0.03, 0.02),
        (0.05, 0.05, 0.90),  # strong L2 on fused '。「'
        (0.95, 0.03, 0.02),
        (0.95, 0.03, 0.02),
    ]
    for gran in ("short", "standard", "long"):
        dp_ja = decode_probs_to_breaks_dp(text_ja, offsets_ja, probs_ja, "ja", gran)
        assert {"char_idx": 10, "level": 2} in dp_ja
        assert validate_record(text_ja, dp_ja, "ja").ok

    # Case 2 (zh): fused '：“' and '”、“' tokens both rewind cleanly before opening quote.
    text_zh = "包含两个层面：“演员”、“故事”与舞台。"
    # 0..6='包含两个层面：', wait let's index explicitly:
    # 包(0)含(1)两(2)个(3)层(4)面(5)：(6)“(7)演(8)员(9)”(10)、(11)“(12)故(13)事(14)”(15)与(16)舞(17)台(18)。(19)
    offsets_zh = [(0, 6), (6, 8), (8, 10), (10, 13), (13, 15), (15, 20)]
    gold_zh = [{"char_idx": 7, "level": 1}, {"char_idx": 12, "level": 1}]
    labels_zh = align_char_breaks_to_tokens(text_zh, offsets_zh, gold_zh)
    assert labels_zh == [0, 1, 0, 1, 0, 0]
    decoded_zh = decode_token_predictions_to_breaks(text_zh, offsets_zh, labels_zh, "zh")
    assert decoded_zh == gold_zh
    assert validate_record(text_zh, decoded_zh, "zh").ok
    assert train_mod.decode_token_predictions_to_breaks(text_zh, offsets_zh, labels_zh, "zh") == decoded_zh

    # Case 3: Pure opening punctuation token (no internal closing punct) must STILL be dropped.
    text_open = "彼は「本」を読む。"
    offsets_open = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 9)]
    decoded_open = decode_token_predictions_to_breaks(text_open, offsets_open, [0, 1, 0, 0, 0], "ja")
    assert decoded_open == []


def test_straddle_policy_ignore_masks_straddle_only_and_preserves_exact_collisions() -> None:
    train_mod = _load_train_module()

    # Token 1 ('と言われ') has BOTH a straddle break (after 'と', idx=3) AND an exact break (after 'れ', idx=6).
    # Token 2 ('を果た') has ONLY a straddle break (after 'を', idx=7).
    text = "そうと言われを果たした。"
    # そ(0)う(1)と(2)言(3)わ(4)れ(5)を(6)果(7)た(8)し(9)た(10)。(11)
    offsets = [(0, 2), (2, 6), (6, 9), (9, 12)]
    breaks = [
        {"char_idx": 3, "level": 1},  # straddle inside token 1 (2..6)
        {"char_idx": 6, "level": 2},  # exact end of token 1 (2..6)
        {"char_idx": 7, "level": 1},  # straddle-only inside token 2 (6..9)
    ]

    lbl_default = align_char_breaks_to_tokens(text, offsets, breaks, straddle_policy="label")
    assert lbl_default == [0, 2, 1, 0]

    lbl_ignore = align_char_breaks_to_tokens(text, offsets, breaks, straddle_policy="ignore")
    # Token 1 keeps exact level=2; token 2 is straddle-only so it becomes -100.
    assert lbl_ignore == [0, 2, -100, 0]

    # Standalone script implementation must match src/chunker/inference.py identically.
    assert train_mod.align_char_breaks_to_tokens(text, offsets, breaks, straddle_policy="label") == lbl_default
    assert train_mod.align_char_breaks_to_tokens(text, offsets, breaks, straddle_policy="ignore") == lbl_ignore

    with pytest.raises(ValueError, match="straddle_policy"):
        align_char_breaks_to_tokens(text, offsets, breaks, straddle_policy="unknown")


def test_compute_steps_and_lazy_group_dropping_for_general_sizes() -> None:
    train_mod = _load_train_module()

    def _make_loader_batches(num_records: int, batch_size: int, *, drop_last_batch: bool) -> list[dict[str, list[int]]]:
        batches: list[dict[str, list[int]]] = []
        pos = 0
        while pos < num_records:
            end = min(pos + batch_size, num_records)
            if drop_last_batch and (end - pos) < batch_size:
                break
            batches.append({"labels": list(range(end - pos))})
            pos = end
        return batches

    # 1. Verify true lazy generator behavior: only grad_accum batches pulled per yielded group.
    pulled = 0

    def _counting_batches(n_batches: int) -> Any:
        nonlocal pulled
        for i in range(n_batches):
            pulled += 1
            yield {"labels": list(range(16)), "idx": i}

    gen = train_mod.iter_accumulation_groups(_counting_batches(10), 2, drop_last_group=False)
    assert inspect.isgenerator(gen)
    assert pulled == 0
    g1 = next(gen)
    assert len(g1) == 2
    assert pulled == 2  # Did NOT buffer the remaining 8 batches.
    g2 = next(gen)
    assert len(g2) == 2
    assert pulled == 4
    rest = list(gen)
    assert len(rest) == 3
    assert pulled == 10

    # 2. N=6692, B=16, K=2: keep incomplete tail -> 210 updates; drop_last_group -> 209 updates.
    assert train_mod.compute_steps_per_epoch(6692, 16, 2, drop_last_group=False) == 210
    assert train_mod.compute_steps_per_epoch(6692, 16, 2, drop_last_group=True) == 209

    b6692_keep = _make_loader_batches(6692, 16, drop_last_batch=False)
    g6692_keep = list(train_mod.iter_accumulation_groups(b6692_keep, 2, drop_last_group=False))
    assert len(g6692_keep) == 210
    assert len(g6692_keep[-1]) == 1 and len(g6692_keep[-1][0]["labels"]) == 4

    b6692_drop = _make_loader_batches(6692, 16, drop_last_batch=True)
    g6692_drop = list(
        train_mod.iter_accumulation_groups(b6692_drop, 2, drop_last_group=True, expected_batch_size=16)
    )
    assert len(g6692_drop) == 209
    assert all(len(g) == 2 and all(len(b["labels"]) == 16 for b in g) for g in g6692_drop)

    # 3. N=6708, B=16, K=2: 419 full batches + 1 batch of 4.
    # Both DataLoader(drop_last=True) (419 full batches) AND raw un-dropped loader (419*16 + 4)
    # must yield exactly 209 complete groups under drop_last_group=True.
    assert train_mod.compute_steps_per_epoch(6708, 16, 2, drop_last_group=False) == 210
    assert train_mod.compute_steps_per_epoch(6708, 16, 2, drop_last_group=True) == 209

    b6708_dl_drop = _make_loader_batches(6708, 16, drop_last_batch=True)
    assert len(b6708_dl_drop) == 419
    g6708_dl_drop = list(
        train_mod.iter_accumulation_groups(b6708_dl_drop, 2, drop_last_group=True, expected_batch_size=16)
    )
    assert len(g6708_dl_drop) == 209
    assert all(len(g) == 2 for g in g6708_dl_drop)

    b6708_raw = _make_loader_batches(6708, 16, drop_last_batch=False)
    assert len(b6708_raw) == 420
    g6708_raw_drop = list(
        train_mod.iter_accumulation_groups(b6708_raw, 2, drop_last_group=True, expected_batch_size=16)
    )
    assert len(g6708_raw_drop) == 209
    assert all(len(g) == 2 and all(len(b["labels"]) == 16 for b in g) for g in g6708_raw_drop)

    # 4. N=20 (< B*K=32): never drop all data; retain exactly 1 update matching compute_steps_per_epoch.
    assert train_mod.compute_steps_per_epoch(20, 16, 2, drop_last_group=False) == 1
    assert train_mod.compute_steps_per_epoch(20, 16, 2, drop_last_group=True) == 1
    b20 = _make_loader_batches(20, 16, drop_last_batch=False)
    g20_drop = list(
        train_mod.iter_accumulation_groups(b20, 2, drop_last_group=True, expected_batch_size=16)
    )
    assert len(g20_drop) == 1
    assert [len(b["labels"]) for b in g20_drop[0]] == [16, 4]

    # Single short batch (N=10 < B=16) and empty dataset (N=0).
    assert train_mod.compute_steps_per_epoch(10, 16, 2, drop_last_group=True) == 1
    g10 = list(
        train_mod.iter_accumulation_groups(
            _make_loader_batches(10, 16, drop_last_batch=False),
            2,
            drop_last_group=True,
            expected_batch_size=16,
        )
    )
    assert len(g10) == 1 and len(g10[0]) == 1
    assert list(train_mod.iter_accumulation_groups([], 2, drop_last_group=True)) == []


def test_weighted_grad_accum_equivalence_incomplete_group_and_zero_weight_skip() -> None:
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    class _ToyTokenModel(torch.nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, hidden)
            self.head = torch.nn.Linear(hidden, 3)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            logits = self.head(self.emb(input_ids))
            return SimpleNamespace(logits=logits)

    weights = torch.tensor([1.0, 2.5, 3.5], dtype=torch.float32)
    loss_mean = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100, reduction="mean")
    loss_sum = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100, reduction="sum")

    # 1. Exact equivalence for unequal-weight micro-batches (different lengths, -100 masks, and class ratios).
    torch.manual_seed(7)
    b1 = {
        "input_ids": torch.randint(0, 32, (2, 6)),
        "attention_mask": torch.ones((2, 6), dtype=torch.long),
        "labels": torch.tensor([[0, 1, 0, -100, -100, -100], [0, 0, 2, -100, -100, -100]]),
    }
    b2 = {
        "input_ids": torch.randint(0, 32, (2, 6)),
        "attention_mask": torch.ones((2, 6), dtype=torch.long),
        "labels": torch.tensor([[1, 2, 1, 2, 0, 2], [2, 1, 2, 0, 1, 2]]),
    }

    def _make_model() -> _ToyTokenModel:
        torch.manual_seed(99)
        return _ToyTokenModel()

    # True concatenated large batch.
    m_big = _make_model()
    big_ids = torch.cat([b1["input_ids"], b2["input_ids"]], dim=0)
    big_mask = torch.cat([b1["attention_mask"], b2["attention_mask"]], dim=0)
    big_lbls = torch.cat([b1["labels"], b2["labels"]], dim=0)
    loss_mean(m_big(big_ids, big_mask).logits.view(-1, 3), big_lbls.view(-1)).backward()
    g_big = torch.cat([p.grad.detach().reshape(-1) for p in m_big.parameters()])

    # Old naive mean / K accumulation (must disagree significantly because W1 != W2).
    m_old = _make_model()
    for b in (b1, b2):
        (loss_mean(m_old(b["input_ids"], b["attention_mask"]).logits.view(-1, 3), b["labels"].view(-1)) / 2.0).backward()
    g_old = torch.cat([p.grad.detach().reshape(-1) for p in m_old.parameters()])
    rel_err_old = float(((g_old - g_big).norm() / g_big.norm()).item())
    assert rel_err_old > 0.05

    # New sum / W_group accumulation via run_accumulation_group (capture grads before optimizer step).
    m_new = _make_model()
    captured: list[torch.Tensor] = []

    class _CaptureOpt:
        def __init__(self, target_model: torch.nn.Module) -> None:
            self.target_model = target_model

        def step(self) -> None:
            captured.append(
                torch.cat([p.grad.detach().clone().reshape(-1) for p in self.target_model.parameters()])
            )

        def zero_grad(self, set_to_none: bool = True) -> None:
            for p in self.target_model.parameters():
                p.grad = None if set_to_none else torch.zeros_like(p)

    step_calls = [0]

    class _DummySched:
        def step(self) -> None:
            step_calls[0] += 1

    g_loss_sum, g_w, did_step = train_mod.run_accumulation_group(
        m_new,
        [b1, b2],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=_CaptureOpt(m_new),
        scheduler=_DummySched(),
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1e9,
    )
    assert did_step is True
    assert step_calls[0] == 1
    assert g_w == pytest.approx(float(weights[big_lbls[big_lbls != -100]].sum().item()))
    assert (g_loss_sum / g_w) == pytest.approx(
        float(loss_mean(m_big(big_ids, big_mask).logits.view(-1, 3), big_lbls.view(-1)).item()),
        rel=1e-5,
    )
    assert torch.allclose(captured[0], g_big, atol=1e-6, rtol=1e-5)

    # 2. Incomplete trailing group (1 micro-batch of 4 samples when grad_accum=2) must NOT shrink by 0.5x.
    b_tail = {
        "input_ids": torch.randint(0, 32, (4, 5)),
        "attention_mask": torch.ones((4, 5), dtype=torch.long),
        "labels": torch.tensor([
            [0, 1, 0, 2, -100],
            [0, 0, 1, 0, -100],
            [1, 0, 2, 0, 0],
            [0, 2, 0, 1, -100],
        ]),
    }
    m_ref_tail = _make_model()
    loss_mean(m_ref_tail(b_tail["input_ids"], b_tail["attention_mask"]).logits.view(-1, 3), b_tail["labels"].view(-1)).backward()
    g_ref_tail = torch.cat([p.grad.detach().reshape(-1) for p in m_ref_tail.parameters()])

    m_tail = _make_model()
    captured.clear()
    step_calls[0] = 0
    _, _, did_tail = train_mod.run_accumulation_group(
        m_tail,
        [b_tail],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=_CaptureOpt(m_tail),
        scheduler=_DummySched(),
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1e9,
    )
    assert did_tail is True
    assert step_calls[0] == 1
    assert torch.allclose(captured[0], g_ref_tail, atol=1e-6, rtol=1e-5)

    # 3. All -100 group (W_group == 0) must skip BOTH AdamW weight decay AND scheduler.step().
    m_zero = _make_model()
    before_params = [p.detach().clone() for p in m_zero.parameters()]
    opt_wd = torch.optim.AdamW(m_zero.parameters(), lr=1e-1, weight_decay=0.5)
    sched_wd = torch.optim.lr_scheduler.LambdaLR(opt_wd, lr_lambda=lambda s: 1.0)
    b_empty = {
        "input_ids": torch.randint(0, 32, (2, 4)),
        "attention_mask": torch.ones((2, 4), dtype=torch.long),
        "labels": torch.full((2, 4), -100, dtype=torch.long),
    }
    z_loss, z_w, did_zero = train_mod.run_accumulation_group(
        m_zero,
        [b_empty],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=opt_wd,
        scheduler=sched_wd,
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1.0,
    )
    assert (z_loss, z_w, did_zero) == (0.0, 0.0, False)
    assert sched_wd.last_epoch == 0
    for p_before, p_after in zip(before_params, m_zero.parameters()):
        assert torch.equal(p_before, p_after)
        assert torch.isfinite(p_after).all()

    # 4. Mixed group [b_tail, b_empty] must match [b_tail] alone with zero NaN.
    m_mixed = _make_model()
    captured.clear()
    _, _, did_mixed = train_mod.run_accumulation_group(
        m_mixed,
        [b_tail, b_empty],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=_CaptureOpt(m_mixed),
        scheduler=_DummySched(),
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1e9,
    )
    assert did_mixed is True
    assert torch.isfinite(captured[0]).all()
    assert torch.allclose(captured[0], g_ref_tail, atol=1e-6, rtol=1e-5)


def test_predict_logits_pytorch_val_loss_uses_weighted_sum_aggregation() -> None:
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    class _CharTokenizer:
        cls_token_id = 1
        sep_token_id = 2
        pad_token_id = 0

        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = True,
            truncation: bool = False,
        ) -> dict[str, Any]:
            ids = [3 + (ord(ch) % 20) for ch in text]
            offsets = [(i, i + 1) for i in range(len(text))]
            return {"input_ids": ids, "offset_mapping": offsets}

    class _FixedLogitModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = torch.nn.Parameter(
                torch.tensor([[1.0, -0.5, -1.0], [-0.4, 0.8, 0.1], [-0.6, 0.2, 1.2]], dtype=torch.float32)
            )

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            idx = input_ids % 3
            return SimpleNamespace(logits=self.table[idx])

    records = [
        {"lang": "zh", "text": "今天下雨。", "breaks": [{"char_idx": 2, "level": 1}]},
        {"lang": "zh", "text": "明天放晴，我们去公园散步。", "breaks": [{"char_idx": 5, "level": 2}, {"char_idx": 10, "level": 1}]},
    ]
    weights = torch.tensor([1.0, 2.5, 3.5], dtype=torch.float32)
    tok = _CharTokenizer()
    model = _FixedLogitModel()

    logits_and_offsets, val_loss = train_mod.predict_logits_pytorch(
        model,
        tok,
        records,
        torch.device("cpu"),
        None,
        max_length=64,
        eval_batch_size=2,
        class_weights_tensor=weights,
    )
    assert val_loss is not None

    # Compute ground-truth dataset-wide weighted CrossEntropyLoss by concatenating all tokens.
    all_logits = torch.cat([torch.from_numpy(lg) for lg, _ in logits_and_offsets], dim=0)
    all_labels_list: list[int] = []
    for rec, (_, offsets) in zip(records, logits_and_offsets):
        all_labels_list.extend(train_mod.align_char_breaks_to_tokens(rec["text"], offsets, rec["breaks"]))
    all_labels = torch.tensor(all_labels_list, dtype=torch.long)
    expected = float(
        torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100, reduction="mean")(
            all_logits, all_labels
        ).item()
    )
    assert val_loss == pytest.approx(expected, abs=1e-5)


def test_predict_logits_pytorch_val_loss_respects_straddle_policy_ignore_and_collisions() -> None:
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    # Token spans: (0,2)='そう', (2,6)='と言われ' [exact+straddle collision], (6,9)='を果た' [straddle-only], (9,12)='した。'
    text = "そうと言われを果たした。"
    fixed_offsets = [(0, 2), (2, 6), (6, 9), (9, 12)]

    class _StraddleTokenizer:
        cls_token_id = 1
        sep_token_id = 2
        pad_token_id = 0

        def __call__(
            self,
            raw_text: str,
            *,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = True,
            truncation: bool = False,
        ) -> dict[str, Any]:
            assert raw_text == text
            return {"input_ids": [10, 11, 12, 13], "offset_mapping": list(fixed_offsets)}

    class _DistinctLogitModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Token 2 ('を果た') has very high loss on class 1 so masking it changes val_loss noticeably.
            self.table = torch.nn.Parameter(
                torch.tensor(
                    [
                        [2.0, -1.0, -1.0],   # tok 0 (O)
                        [-1.0, 0.0, 2.0],    # tok 1 (collision -> exact L2)
                        [4.0, -4.0, -2.0],   # tok 2 (straddle-only L1 -> huge loss if labeled, ignored if -100)
                        [2.0, -1.0, -1.0],   # tok 3 (O)
                    ],
                    dtype=torch.float32,
                )
            )

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            idx = (input_ids - 10).clamp(0, 3)
            return SimpleNamespace(logits=self.table[idx])

    records = [
        {
            "lang": "ja",
            "text": text,
            "breaks": [
                {"char_idx": 3, "level": 1},  # straddle inside tok 1
                {"char_idx": 6, "level": 2},  # exact end of tok 1 (collision must preserve L2!)
                {"char_idx": 7, "level": 1},  # straddle-only inside tok 2
            ],
        }
    ]
    weights = torch.tensor([1.0, 2.5, 3.5], dtype=torch.float32)
    tok = _StraddleTokenizer()
    model = _DistinctLogitModel()

    res_default, loss_default = train_mod.predict_logits_pytorch(
        model, tok, records, torch.device("cpu"), None, 64, 2, class_weights_tensor=weights
    )
    res_label, loss_label = train_mod.predict_logits_pytorch(
        model,
        tok,
        records,
        torch.device("cpu"),
        None,
        64,
        2,
        class_weights_tensor=weights,
        straddle_policy="label",
    )
    res_ignore, loss_ignore = train_mod.predict_logits_pytorch(
        model,
        tok,
        records,
        torch.device("cpu"),
        None,
        64,
        2,
        class_weights_tensor=weights,
        straddle_policy="ignore",
    )

    # Default remains "label" and logits/offsets (used for char-level F1) are unaffected.
    assert loss_default == loss_label
    assert res_label[0][1] == res_ignore[0][1] == fixed_offsets
    assert torch.allclose(torch.from_numpy(res_label[0][0]), torch.from_numpy(res_ignore[0][0]))
    assert loss_ignore is not None and loss_label is not None
    assert loss_ignore < loss_label - 0.5

    logits_t = torch.from_numpy(res_ignore[0][0])
    ce = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100, reduction="mean")
    expected_label = float(ce(logits_t, torch.tensor([0, 2, 1, 0], dtype=torch.long)).item())
    expected_ignore = float(ce(logits_t, torch.tensor([0, 2, -100, 0], dtype=torch.long)).item())
    assert loss_label == pytest.approx(expected_label, abs=1e-5)
    assert loss_ignore == pytest.approx(expected_ignore, abs=1e-5)


def test_grad_scaler_scheduler_advances_only_when_optimizer_steps() -> None:
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    class _ToyModel(torch.nn.Module):
        def __init__(self, device: torch.device) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(16, 8, device=device)
            self.head = torch.nn.Linear(8, 3, device=device)
            self.scale_out = 1.0

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            return SimpleNamespace(logits=self.head(self.emb(input_ids)) * self.scale_out)

    # Part A: Deterministic mock GradScaler on CPU testing scale unchanged, growth, overflow skip, and all -100.
    class _MockScaler:
        def __init__(self, init_scale: float = 64.0) -> None:
            self._scale = init_scale
            self.next_outcome = "unchanged"  # "unchanged" | "grow" | "overflow"
            self.step_called = 0
            self.opt_stepped = 0

        def is_enabled(self) -> bool:
            return True

        def get_scale(self) -> float:
            return self._scale

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss * self._scale

        def unscale_(self, optimizer: Any) -> None:
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.div_(self._scale)

        def step(self, optimizer: Any) -> None:
            self.step_called += 1
            if self.next_outcome != "overflow":
                optimizer.step()
                self.opt_stepped += 1

        def update(self) -> None:
            if self.next_outcome == "overflow":
                self._scale *= 0.5
            elif self.next_outcome == "grow":
                self._scale *= 2.0

    cpu = torch.device("cpu")
    torch.manual_seed(11)
    model = _ToyModel(cpu)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    weights = torch.tensor([1.0, 2.5, 3.5], dtype=torch.float32)
    loss_sum = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100, reduction="sum")
    scaler = _MockScaler(init_scale=64.0)

    valid_batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
        "attention_mask": torch.ones((2, 4), dtype=torch.long),
        "labels": torch.tensor([[0, 1, 0, 2], [0, 0, 1, -100]], dtype=torch.long),
    }
    empty_batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        "attention_mask": torch.ones((1, 4), dtype=torch.long),
        "labels": torch.full((1, 4), -100, dtype=torch.long),
    }

    # 1. Normal step (scale unchanged: 64 -> 64) -> advances scheduler.
    scaler.next_outcome = "unchanged"
    _, _, did_1 = train_mod.run_accumulation_group(
        model, [valid_batch], loss_fn_sum=loss_sum, weights_tensor=weights,
        optimizer=opt, scheduler=sched, device=cpu, amp_dtype=None,
        use_scaler=True, scaler=scaler, grad_clip=1.0,
    )
    assert did_1 is True
    assert sched.last_epoch == 1
    assert scaler.opt_stepped == 1

    # 2. Normal step (scale grows: 64 -> 128) -> advances scheduler.
    scaler.next_outcome = "grow"
    _, _, did_2 = train_mod.run_accumulation_group(
        model, [valid_batch], loss_fn_sum=loss_sum, weights_tensor=weights,
        optimizer=opt, scheduler=sched, device=cpu, amp_dtype=None,
        use_scaler=True, scaler=scaler, grad_clip=1.0,
    )
    assert did_2 is True
    assert scaler.get_scale() == 128.0
    assert sched.last_epoch == 2
    assert scaler.opt_stepped == 2

    # 3. Overflow step (scale drops: 128 -> 64, optimizer skipped) -> scheduler MUST NOT advance.
    params_before_ovf = [p.detach().clone() for p in model.parameters()]
    scaler.next_outcome = "overflow"
    _, _, did_ovf = train_mod.run_accumulation_group(
        model, [valid_batch], loss_fn_sum=loss_sum, weights_tensor=weights,
        optimizer=opt, scheduler=sched, device=cpu, amp_dtype=None,
        use_scaler=True, scaler=scaler, grad_clip=1.0,
    )
    assert did_ovf is False
    assert scaler.get_scale() == 64.0
    assert sched.last_epoch == 2
    assert scaler.opt_stepped == 2
    for pb, pa in zip(params_before_ovf, model.parameters()):
        assert torch.equal(pb, pa)
        assert pa.grad is None

    # 4. All -100 group with scaler enabled -> skips scaler, optimizer (no weight decay), and scheduler.
    params_before_empty = [p.detach().clone() for p in model.parameters()]
    prev_step_calls = scaler.step_called
    z_loss, z_w, did_empty = train_mod.run_accumulation_group(
        model, [empty_batch], loss_fn_sum=loss_sum, weights_tensor=weights,
        optimizer=opt, scheduler=sched, device=cpu, amp_dtype=None,
        use_scaler=True, scaler=scaler, grad_clip=1.0,
    )
    assert (z_loss, z_w, did_empty) == (0.0, 0.0, False)
    assert scaler.step_called == prev_step_calls
    assert sched.last_epoch == 2
    for pb, pa in zip(params_before_empty, model.parameters()):
        assert torch.equal(pb, pa)

    # Part B: Real CUDA torch.amp.GradScaler end-to-end verification when GPU is available.
    if torch.cuda.is_available():
        cuda = torch.device("cuda")
        torch.manual_seed(23)
        c_model = _ToyModel(cuda)
        c_opt = torch.optim.AdamW(c_model.parameters(), lr=1e-2, weight_decay=0.05)
        c_sched = torch.optim.lr_scheduler.LambdaLR(c_opt, lr_lambda=lambda s: 1.0)
        c_weights = torch.tensor([1.0, 2.5, 3.5], dtype=torch.float32, device=cuda)
        c_loss_sum = torch.nn.CrossEntropyLoss(weight=c_weights, ignore_index=-100, reduction="sum")
        c_scaler = torch.amp.GradScaler(
            "cuda", init_scale=64.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2, enabled=True
        )

        # Step 1: normal (64 -> 64)
        _, _, ok1 = train_mod.run_accumulation_group(
            c_model, [valid_batch], loss_fn_sum=c_loss_sum, weights_tensor=c_weights,
            optimizer=c_opt, scheduler=c_sched, device=cuda, amp_dtype=torch.float16,
            use_scaler=True, scaler=c_scaler, grad_clip=1.0,
        )
        assert ok1 is True and c_sched.last_epoch == 1 and c_scaler.get_scale() == 64.0

        # Step 2: normal growth (64 -> 128)
        _, _, ok2 = train_mod.run_accumulation_group(
            c_model, [valid_batch], loss_fn_sum=c_loss_sum, weights_tensor=c_weights,
            optimizer=c_opt, scheduler=c_sched, device=cuda, amp_dtype=torch.float16,
            use_scaler=True, scaler=c_scaler, grad_clip=1.0,
        )
        assert ok2 is True and c_sched.last_epoch == 2 and c_scaler.get_scale() == 128.0

        # Step 3: force FP16 overflow via huge logit scale -> optimizer & scheduler skipped, scale 128 -> 64.
        c_before = [p.detach().clone() for p in c_model.parameters()]
        c_model.scale_out = float("inf")
        _, _, ok_ovf = train_mod.run_accumulation_group(
            c_model, [valid_batch], loss_fn_sum=c_loss_sum, weights_tensor=c_weights,
            optimizer=c_opt, scheduler=c_sched, device=cuda, amp_dtype=torch.float16,
            use_scaler=True, scaler=c_scaler, grad_clip=1.0,
        )
        assert ok_ovf is False
        assert c_sched.last_epoch == 2
        assert c_scaler.get_scale() == 64.0
        for pb, pa in zip(c_before, c_model.parameters()):
            assert torch.equal(pb, pa)

        # Step 4: recovery normal step (64 -> 64) -> advances scheduler to 3.
        c_model.scale_out = 1.0
        _, _, ok3 = train_mod.run_accumulation_group(
            c_model, [valid_batch], loss_fn_sum=c_loss_sum, weights_tensor=c_weights,
            optimizer=c_opt, scheduler=c_sched, device=cuda, amp_dtype=torch.float16,
            use_scaler=True, scaler=c_scaler, grad_clip=1.0,
        )
        assert ok3 is True and c_sched.last_epoch == 3
