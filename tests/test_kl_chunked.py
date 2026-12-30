"""Tests for memory-efficient chunked Top-K + Tail-Bucket KL + CE loss."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.distill_loss import (  # noqa: E402
    chunked_topk_tail_kl_ce,
    reference_topk_tail_kl_ce_from_logits,
)


@pytest.mark.parametrize(
    "kl_weight,kl_topk,kl_temp,chunk_tokens,n_tokens",
    [
        (0.0, 16, 1.0, 11, 37),
        (0.5, 16, 1.0, 11, 37),
        (1.0, 32, 2.0, 7, 29),
        (0.5, 128, 1.5, 13, 31),  # k == vocab (no tail bucket -> exact full KL)
    ],
)
def test_chunked_kl_ce_matches_reference_fwd_and_bwd(
    kl_weight: float,
    kl_topk: int,
    kl_temp: float,
    chunk_tokens: int,
    n_tokens: int,
) -> None:
    torch.manual_seed(42)
    hidden_dim = 64
    vocab_size = 128

    h_s_ref = torch.randn(n_tokens, hidden_dim, dtype=torch.float32, requires_grad=True)
    w_s_ref = torch.randn(vocab_size, hidden_dim, dtype=torch.float32, requires_grad=True)
    b_s_ref = torch.randn(vocab_size, dtype=torch.float32, requires_grad=True)

    h_t = torch.randn(n_tokens, hidden_dim, dtype=torch.float32)
    w_t = torch.randn(vocab_size, hidden_dim, dtype=torch.float32)
    b_t = torch.randn(vocab_size, dtype=torch.float32)

    labels = torch.randint(0, vocab_size, (n_tokens,))
    # Mask several positions including an entire chunk edge
    labels[0] = -100
    labels[5] = -100
    labels[-1] = -100

    logits_s_ref = F.linear(h_s_ref, w_s_ref, b_s_ref)
    logits_t = F.linear(h_t, w_t, b_t)
    loss_ref, m_ref = reference_topk_tail_kl_ce_from_logits(
        logits_s_ref,
        labels,
        teacher_logits=logits_t if kl_weight > 0 else None,
        kl_weight=kl_weight,
        kl_topk=kl_topk,
        kl_temp=kl_temp,
    )
    loss_ref.backward()

    h_s_chk = h_s_ref.detach().clone().requires_grad_(True)
    w_s_chk = w_s_ref.detach().clone().requires_grad_(True)
    b_s_chk = b_s_ref.detach().clone().requires_grad_(True)

    loss_chk, m_chk = chunked_topk_tail_kl_ce(
        student_hidden=h_s_chk,
        student_lm_head_weight=w_s_chk,
        student_lm_head_bias=b_s_chk,
        labels=labels,
        teacher_hidden=h_t if kl_weight > 0 else None,
        teacher_lm_head_weight=w_t if kl_weight > 0 else None,
        teacher_lm_head_bias=b_t if kl_weight > 0 else None,
        kl_weight=kl_weight,
        kl_topk=kl_topk,
        kl_temp=kl_temp,
        chunk_tokens=chunk_tokens,
        use_checkpoint=True,
    )
    loss_chk.backward()

    assert abs(float(loss_chk.item()) - float(loss_ref.item())) < 1e-5
    assert abs(m_chk["ce_loss"] - m_ref["ce_loss"]) < 1e-5
    assert abs(m_chk["kl_loss"] - m_ref["kl_loss"]) < 1e-5
    assert m_chk["n_tokens"] == m_ref["n_tokens"]

    assert (h_s_chk.grad - h_s_ref.grad).abs().max().item() < 1e-5
    assert (w_s_chk.grad - w_s_ref.grad).abs().max().item() < 1e-5
    assert (b_s_chk.grad - b_s_ref.grad).abs().max().item() < 1e-5


def test_full_vocab_kl_matches_pytorch_kl_div() -> None:
    torch.manual_seed(99)
    n_tokens, d_model, vocab = 20, 32, 64
    h_s = torch.randn(n_tokens, d_model, requires_grad=True)
    w_s = torch.randn(vocab, d_model, requires_grad=True)
    h_t = torch.randn(n_tokens, d_model)
    w_t = torch.randn(vocab, d_model)
    labels = torch.randint(0, vocab, (n_tokens,))
    temp = 1.7

    loss_chk, m_chk = chunked_topk_tail_kl_ce(
        student_hidden=h_s,
        student_lm_head_weight=w_s,
        labels=labels,
        teacher_hidden=h_t,
        teacher_lm_head_weight=w_t,
        kl_weight=1.0,
        kl_topk=vocab,
        kl_temp=temp,
        chunk_tokens=8,
    )
    log_p_s = F.log_softmax(F.linear(h_s, w_s) / temp, dim=-1)
    log_p_t = F.log_softmax(F.linear(h_t, w_t) / temp, dim=-1)
    kl_expected = F.kl_div(log_p_s, log_p_t, reduction="batchmean", log_target=True) * (temp ** 2)
    assert abs(float(loss_chk.item()) - float(kl_expected.item())) < 1e-5
    assert abs(m_chk["kl_loss"] - float(kl_expected.item())) < 1e-5


def test_all_ignored_chunk_handled() -> None:
    h_s = torch.randn(16, 32, requires_grad=True)
    w_s = torch.randn(64, 32, requires_grad=True)
    h_t = torch.randn(16, 32)
    w_t = torch.randn(64, 32)
    labels = torch.randint(0, 64, (16,))
    labels[:8] = -100  # entire first chunk masked out

    loss, metrics = chunked_topk_tail_kl_ce(
        student_hidden=h_s,
        student_lm_head_weight=w_s,
        labels=labels,
        teacher_hidden=h_t,
        teacher_lm_head_weight=w_t,
        kl_weight=0.5,
        kl_topk=16,
        chunk_tokens=8,
    )
    loss.backward()
    assert metrics["n_tokens"] == 8
    assert torch.isfinite(loss)
    assert torch.isfinite(h_s.grad).all()
    assert h_s.grad[:8].abs().sum().item() == 0.0
