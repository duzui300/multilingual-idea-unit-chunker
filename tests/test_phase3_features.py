from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chunker.inference import decode_token_predictions_to_breaks
from chunker.validator import validate_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_train_module() -> Any:
    path = REPO_ROOT / "scripts" / "train_and_eval.py"
    spec = importlib.util.spec_from_file_location("train_and_eval_phase3", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _word_offsets(text: str) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        offsets.append((i, j))
        i = j
    return offsets


def _decode_both_and_verify_parity(
    train_mod: Any,
    text: str,
    offsets: list[tuple[int, int]],
    labels: list[int],
    lang: str,
) -> list[dict[str, int]]:
    core = decode_token_predictions_to_breaks(text, offsets, labels, lang)
    script = train_mod.decode_token_predictions_to_breaks(text, offsets, labels, lang)
    assert core == script
    return core


def test_sentence_end_level1_promotion_and_abbrev_preservation() -> None:
    train_mod = _load_train_module()

    text_en = 'Dr. Smith arrived early. "Stay calm!" Next session starts now.'
    offsets_en = _word_offsets(text_en)
    labels_en = [1 if text_en[s:e] in {"Dr.", "early.", 'calm!"'} else 0 for s, e in offsets_en]
    breaks_en = _decode_both_and_verify_parity(train_mod, text_en, offsets_en, labels_en, "en")
    by_idx = {b["char_idx"]: b["level"] for b in breaks_en}
    assert by_idx[text_en.index("Dr.") + 3] == 1
    assert by_idx[text_en.index("early.") + 6] == 2
    assert by_idx[text_en.index('calm!"') + 6] == 2
    assert validate_record(text_en, breaks_en, "en").ok

    text_ja = "雨が降った。傘を持って出かけた。"
    offsets_ja = [(0, 6), (6, 16)]
    breaks_ja = _decode_both_and_verify_parity(train_mod, text_ja, offsets_ja, [1, 0], "ja")
    assert breaks_ja == [{"char_idx": 6, "level": 2}]
    assert validate_record(text_ja, breaks_ja, "ja").ok


def test_punct_only_chunk_guard_leading_interior_trailing_and_parity() -> None:
    train_mod = _load_train_module()

    text_lead = "... Hello brave new world today."
    offsets_lead = _word_offsets(text_lead)
    labels_lead = [1 if i in (0, 2) else 0 for i in range(len(offsets_lead))]
    breaks_lead = _decode_both_and_verify_parity(train_mod, text_lead, offsets_lead, labels_lead, "en")
    assert breaks_lead == [{"char_idx": offsets_lead[2][1], "level": 1}]
    assert validate_record(text_lead, breaks_lead, "en").ok

    text_mid = "Alpha beta. --- Gamma delta epsilon."
    offsets_mid = _word_offsets(text_mid)
    labels_mid = [2 if i == 1 else (1 if i == 2 else 0) for i in range(len(offsets_mid))]
    breaks_mid = _decode_both_and_verify_parity(train_mod, text_mid, offsets_mid, labels_mid, "en")
    assert breaks_mid == [{"char_idx": offsets_mid[1][1], "level": 2}]
    assert validate_record(text_mid, breaks_mid, "en").ok

    text_mid_l1 = "Alpha beta, --- gamma delta epsilon."
    offsets_mid_l1 = _word_offsets(text_mid_l1)
    labels_mid_l1 = [1 if i in (1, 2) else 0 for i in range(len(offsets_mid_l1))]
    breaks_mid_l1 = _decode_both_and_verify_parity(
        train_mod, text_mid_l1, offsets_mid_l1, labels_mid_l1, "en"
    )
    assert breaks_mid_l1 == [{"char_idx": offsets_mid_l1[2][1], "level": 1}]
    assert validate_record(text_mid_l1, breaks_mid_l1, "en").ok

    text_tail = "Alpha beta gamma. ---"
    offsets_tail = _word_offsets(text_tail)
    labels_tail = [2 if i == 2 else 0 for i in range(len(offsets_tail))]
    breaks_tail = _decode_both_and_verify_parity(train_mod, text_tail, offsets_tail, labels_tail, "en")
    assert breaks_tail == []
    assert validate_record(text_tail, breaks_tail, "en").ok


def test_dangling_article_and_orphan_function_word_guards_and_parity() -> None:
    train_mod = _load_train_module()

    text_de = "Er sah das Boot und von dem aus der Ausblick frei war."
    offsets_de = _word_offsets(text_de)
    labels_de = [1 if text_de[s:e] in {"Boot", "dem"} else 0 for s, e in offsets_de]
    breaks_de = _decode_both_and_verify_parity(train_mod, text_de, offsets_de, labels_de, "de")
    assert breaks_de == [{"char_idx": text_de.index("Boot") + 4, "level": 1}]
    assert validate_record(text_de, breaks_de, "de").ok

    text_fr = "La nouvelle zone doit ouvrir le avec un nouveau train."
    offsets_fr = _word_offsets(text_fr)
    labels_fr = [1 if text_fr[s:e] in {"zone", "le"} else 0 for s, e in offsets_fr]
    breaks_fr = _decode_both_and_verify_parity(train_mod, text_fr, offsets_fr, labels_fr, "fr")
    assert breaks_fr == [{"char_idx": text_fr.index("zone") + 4, "level": 1}]
    assert validate_record(text_fr, breaks_fr, "fr").ok

    text_en_that = "Leizu found that she could unwind silk threads."
    offsets_en_that = _word_offsets(text_en_that)
    labels_en_that = [1 if text_en_that[s:e] in {"found", "that"} else 0 for s, e in offsets_en_that]
    breaks_en_that = _decode_both_and_verify_parity(
        train_mod, text_en_that, offsets_en_that, labels_en_that, "en"
    )
    assert breaks_en_that == [{"char_idx": text_en_that.index("found") + 5, "level": 1}]
    assert validate_record(text_en_that, breaks_en_that, "en").ok

    text_whereas = "Alice left early. Whereas, two other speakers arrived late."
    offsets_whereas = _word_offsets(text_whereas)
    labels_whereas = [
        2 if text_whereas[s:e] == "early." else (1 if text_whereas[s:e] == "Whereas," else 0)
        for s, e in offsets_whereas
    ]
    breaks_whereas = _decode_both_and_verify_parity(
        train_mod, text_whereas, offsets_whereas, labels_whereas, "en"
    )
    assert breaks_whereas == [{"char_idx": text_whereas.index("early.") + 6, "level": 2}]
    assert validate_record(text_whereas, breaks_whereas, "en").ok

    text_sent_right = "He walked quickly in. Next speaker took the stage."
    offsets_sr = _word_offsets(text_sent_right)
    labels_sr = [
        1 if text_sent_right[s:e] in {"quickly", "in."} else 0
        for s, e in offsets_sr
    ]
    breaks_sr = _decode_both_and_verify_parity(train_mod, text_sent_right, offsets_sr, labels_sr, "en")
    assert breaks_sr == [{"char_idx": text_sent_right.index("in.") + 3, "level": 2}]
    assert validate_record(text_sent_right, breaks_sr, "en").ok

    text_cascade = "The ... a quick brown fox jumped over a lazy dog."
    offsets_c = _word_offsets(text_cascade)
    labels_c = [1] * len(offsets_c)
    breaks_c = _decode_both_and_verify_parity(train_mod, text_cascade, offsets_c, labels_c, "en")
    assert validate_record(text_cascade, breaks_c, "en").ok


def test_orphan_bound_particle_guards_ja_zh_ko_and_parity() -> None:
    train_mod = _load_train_module()

    text_ja = "水素添加を行うことで切断される。次に、はっきりと結果が出た。"
    offsets_ja = [(i, i + 1) for i in range(len(text_ja))]
    labels_ja = [0] * len(text_ja)
    labels_ja[8] = 1   # before 'で' -> must drop
    labels_ja[9] = 1   # after 'で' -> valid
    labels_ja[15] = 1  # at '。' -> promotes to L2
    labels_ja[18] = 1  # after '、' before 'は' -> clause lead break allowed
    breaks_ja = _decode_both_and_verify_parity(train_mod, text_ja, offsets_ja, labels_ja, "ja")
    assert breaks_ja == [
        {"char_idx": 10, "level": 1},
        {"char_idx": 16, "level": 2},
        {"char_idx": 19, "level": 1},
    ]
    assert validate_record(text_ja, breaks_ja, "ja").ok

    text_zh = "我们看了一本有趣的书，地方很安静。"
    offsets_zh = [(i, i + 1) for i in range(len(text_zh))]
    labels_zh = [0] * len(text_zh)
    labels_zh[2] = 1   # before '了' -> must drop
    labels_zh[7] = 1   # before '的' -> must drop
    labels_zh[10] = 1  # after '，' before '地方' (content-word prefix) -> allowed
    breaks_zh = _decode_both_and_verify_parity(train_mod, text_zh, offsets_zh, labels_zh, "zh")
    assert breaks_zh == [{"char_idx": 11, "level": 1}]
    assert validate_record(text_zh, breaks_zh, "zh").ok

    text_ko = "나는 책 을 천천히 읽었다."
    offsets_ko = _word_offsets(text_ko)
    labels_ko = [1, 1, 1, 0, 0]
    breaks_ko = _decode_both_and_verify_parity(train_mod, text_ko, offsets_ko, labels_ko, "ko")
    assert breaks_ko == [{"char_idx": 2, "level": 1}, {"char_idx": 6, "level": 1}]
    assert validate_record(text_ko, breaks_ko, "ko").ok


def test_cli_kd_and_grad_checkpointing_args_and_validation() -> None:
    train_mod = _load_train_module()

    base_argv = [
        "--model", "xlm-roberta-base",
        "--train", "train.jsonl",
        "--val", "val.jsonl",
        "--test", "test.jsonl",
        "--output-dir", "out",
    ]
    defaults = train_mod.parse_args(base_argv)
    assert defaults.kd_teacher_dir is None
    assert defaults.kd_alpha == 0.5
    assert defaults.kd_temp == 2.0
    assert defaults.grad_checkpointing is False

    custom = train_mod.parse_args(
        base_argv
        + [
            "--kd-teacher-dir", "/tmp/teacher_ckpt",
            "--kd-alpha", "0.7",
            "--kd-temp", "3.0",
            "--grad-checkpointing",
        ]
    )
    assert custom.kd_teacher_dir == "/tmp/teacher_ckpt"
    assert custom.kd_alpha == 0.7
    assert custom.kd_temp == 3.0
    assert custom.grad_checkpointing is True

    for bad_alpha in (0.0, -0.2, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kd-alpha"):
            train_mod._validate_kd_args(bad_alpha, 2.0)

    for bad_temp in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kd-temp"):
            train_mod._validate_kd_args(0.5, bad_temp)


def test_kd_accumulation_equivalence_frozen_teacher_zero_weight_and_pure_kd() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    train_mod = _load_train_module()

    class _ToyTokenModel(torch.nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16, num_labels: int = 3) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=vocab, num_labels=num_labels)
            self.emb = torch.nn.Embedding(vocab, hidden)
            self.head = torch.nn.Linear(hidden, num_labels)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    class _CaptureOpt:
        def __init__(self, target_model: torch.nn.Module) -> None:
            self.target_model = target_model
            self.captured: list[torch.Tensor] = []

        def step(self) -> None:
            self.captured.append(
                torch.cat([p.grad.detach().clone().reshape(-1) for p in self.target_model.parameters()])
            )

        def zero_grad(self, set_to_none: bool = True) -> None:
            for p in self.target_model.parameters():
                p.grad = None if set_to_none else torch.zeros_like(p)

    class _CountSched:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    weights = torch.tensor([1.0, 2.5, 3.5], dtype=torch.float32)
    loss_sum = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100, reduction="sum")
    loss_mean = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100, reduction="mean")

    torch.manual_seed(17)
    teacher = _ToyTokenModel(vocab=32, hidden=24)
    teacher.eval()
    teacher.requires_grad_(False)
    teacher_before = [p.detach().clone() for p in teacher.parameters()]

    def _make_student() -> _ToyTokenModel:
        torch.manual_seed(101)
        return _ToyTokenModel(vocab=32, hidden=16)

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

    kd_alpha = 0.6
    kd_temp = 2.5

    # 1. Concatenated big-batch reference loss & gradients.
    s_big = _make_student()
    big_ids = torch.cat([b1["input_ids"], b2["input_ids"]], dim=0)
    big_mask = torch.cat([b1["attention_mask"], b2["attention_mask"]], dim=0)
    big_lbls = torch.cat([b1["labels"], b2["labels"]], dim=0)
    big_s_logits = s_big(big_ids, big_mask).logits.float().view(-1, 3)
    with torch.no_grad():
        big_t_logits = teacher(big_ids, big_mask).logits.float().view(-1, 3)
    flat_lbls = big_lbls.view(-1)
    valid = flat_lbls != -100
    tok_w = weights[flat_lbls[valid]]
    w_total = tok_w.sum()
    ce_ref = loss_mean(big_s_logits, flat_lbls)
    kl_ref_per_tok = F.kl_div(
        F.log_softmax(big_s_logits[valid] / kd_temp, dim=-1),
        F.softmax(big_t_logits[valid] / kd_temp, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    kd_ref = (kl_ref_per_tok * tok_w).sum() * (kd_temp * kd_temp) / w_total
    total_ref = (1.0 - kd_alpha) * ce_ref + kd_alpha * kd_ref
    total_ref.backward()
    g_big = torch.cat([p.grad.detach().reshape(-1) for p in s_big.parameters()])

    # Accumulated multi-micro-batch KD via run_accumulation_group must match identically.
    s_acc = _make_student()
    opt_cap = _CaptureOpt(s_acc)
    sched = _CountSched()
    g_loss_sum, g_w, did_step = train_mod.run_accumulation_group(
        s_acc,
        [b1, b2],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=opt_cap,
        scheduler=sched,
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1e9,
        kd_teacher=teacher,
        kd_alpha=kd_alpha,
        kd_temp=kd_temp,
    )
    assert did_step is True
    assert sched.steps == 1
    assert g_w == pytest.approx(float(w_total.item()))
    assert (g_loss_sum / g_w) == pytest.approx(float(total_ref.item()), rel=1e-4, abs=1e-5)
    assert torch.allclose(opt_cap.captured[0], g_big, atol=1e-5, rtol=1e-4)

    # 2. Teacher remains completely frozen (grad is None, weights unchanged).
    for p_before, p_after in zip(teacher_before, teacher.parameters()):
        assert p_after.grad is None
        assert torch.equal(p_before, p_after)

    # 3. W_group == 0 skips KD update, weight decay, and scheduler cleanly.
    s_zero = _make_student()
    s_zero_before = [p.detach().clone() for p in s_zero.parameters()]
    opt_wd = torch.optim.AdamW(s_zero.parameters(), lr=1e-1, weight_decay=0.5)
    sched_wd = torch.optim.lr_scheduler.LambdaLR(opt_wd, lr_lambda=lambda s: 1.0)
    b_empty = {
        "input_ids": torch.randint(0, 32, (2, 4)),
        "attention_mask": torch.ones((2, 4), dtype=torch.long),
        "labels": torch.full((2, 4), -100, dtype=torch.long),
    }
    z_loss, z_w, did_zero = train_mod.run_accumulation_group(
        s_zero,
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
        kd_teacher=teacher,
        kd_alpha=kd_alpha,
        kd_temp=kd_temp,
    )
    assert (z_loss, z_w, did_zero) == (0.0, 0.0, False)
    assert sched_wd.last_epoch == 0
    for pb, pa in zip(s_zero_before, s_zero.parameters()):
        assert torch.equal(pb, pa)

    # Mixed group [b1, b_empty] matches [b1] alone with zero NaN (including kd_alpha=1.0).
    s_mix_ref = _make_student()
    opt_mix_ref = _CaptureOpt(s_mix_ref)
    train_mod.run_accumulation_group(
        s_mix_ref,
        [b1],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=opt_mix_ref,
        scheduler=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1e9,
        kd_teacher=teacher,
        kd_alpha=1.0,
        kd_temp=kd_temp,
    )
    s_mix = _make_student()
    opt_mix = _CaptureOpt(s_mix)
    _, _, did_mix = train_mod.run_accumulation_group(
        s_mix,
        [b1, b_empty],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=opt_mix,
        scheduler=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1e9,
        kd_teacher=teacher,
        kd_alpha=1.0,
        kd_temp=kd_temp,
    )
    assert did_mix is True
    assert torch.isfinite(opt_mix.captured[0]).all()
    assert torch.allclose(opt_mix.captured[0], opt_mix_ref.captured[0], atol=1e-5, rtol=1e-4)

    # 4. kd_alpha=1.0 produces pure KD loss (zero CE contribution).
    s_pure_ref = _make_student()
    s_pure_logits = s_pure_ref(big_ids, big_mask).logits.float().view(-1, 3)
    kl_pure = F.kl_div(
        F.log_softmax(s_pure_logits[valid] / kd_temp, dim=-1),
        F.softmax(big_t_logits[valid] / kd_temp, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    pure_kd_ref = (kl_pure * tok_w).sum() * (kd_temp * kd_temp) / w_total
    pure_kd_ref.backward()
    g_pure_ref = torch.cat([p.grad.detach().reshape(-1) for p in s_pure_ref.parameters()])

    s_pure = _make_student()
    opt_pure = _CaptureOpt(s_pure)
    pure_loss_sum, pure_w, did_pure = train_mod.run_accumulation_group(
        s_pure,
        [b1, b2],
        loss_fn_sum=loss_sum,
        weights_tensor=weights,
        optimizer=opt_pure,
        scheduler=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        use_scaler=False,
        scaler=None,
        grad_clip=1e9,
        kd_teacher=teacher,
        kd_alpha=1.0,
        kd_temp=kd_temp,
    )
    assert did_pure is True
    assert (pure_loss_sum / pure_w) == pytest.approx(float(pure_kd_ref.item()), rel=1e-4, abs=1e-5)
    assert torch.allclose(opt_pure.captured[0], g_pure_ref, atol=1e-5, rtol=1e-4)

    # 5. Vocab mismatch and wrong num_labels raise ValueError.
    bad_vocab_teacher = _ToyTokenModel(vocab=64, hidden=16, num_labels=3)
    with pytest.raises(ValueError, match="vocab_size"):
        train_mod.validate_kd_teacher_compatibility(s_pure, bad_vocab_teacher)
    with pytest.raises(ValueError, match="vocab_size"):
        train_mod.run_accumulation_group(
            s_pure,
            [b1],
            loss_fn_sum=loss_sum,
            weights_tensor=weights,
            optimizer=_CaptureOpt(s_pure),
            scheduler=None,
            device=torch.device("cpu"),
            amp_dtype=None,
            use_scaler=False,
            scaler=None,
            grad_clip=1.0,
            kd_teacher=bad_vocab_teacher,
            kd_alpha=0.5,
            kd_temp=2.0,
        )

    bad_labels_teacher = _ToyTokenModel(vocab=32, hidden=16, num_labels=5)
    with pytest.raises(ValueError, match="num_labels"):
        train_mod.validate_kd_teacher_compatibility(s_pure, bad_labels_teacher)
