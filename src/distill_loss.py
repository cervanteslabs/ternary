"""Memory-efficient chunked Top-K + Tail-Bucket KL distillation and CE loss in FP32.

Processes tokens in chunks using gradient checkpointing per chunk so that full
``(B * T, V)`` FP32 logit tensors are never materialized simultaneously during
forward or backward passes.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _chunk_loss_fn(
    h_s: torch.Tensor,
    w_s: torch.Tensor,
    b_s: Optional[torch.Tensor],
    y: torch.Tensor,
    h_t: Optional[torch.Tensor],
    w_t: Optional[torch.Tensor],
    b_t: Optional[torch.Tensor],
    kl_weight: float,
    kl_topk: int,
    kl_temp: float,
    ignore_index: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute summed CE loss and summed ``T^2``-scaled Top-K+Tail KL on one chunk."""
    valid_mask = y != ignore_index
    if not torch.any(valid_mask):
        zero = h_s.sum() * 0.0
        return zero, zero

    h_sv = h_s[valid_mask]
    y_v = y[valid_mask]

    logits_s = F.linear(h_sv.float(), w_s.float(), b_s.float() if b_s is not None else None)
    ce_sum = F.cross_entropy(logits_s, y_v, reduction="sum")

    if kl_weight <= 0.0 or h_t is None or w_t is None:
        return ce_sum, ce_sum.new_zeros(())

    vocab_size = logits_s.shape[-1]
    k = min(int(kl_topk), vocab_size)
    inv_t = 1.0 / float(kl_temp)
    log_p_s = F.log_softmax(logits_s * inv_t, dim=-1)

    with torch.no_grad():
        h_tv = h_t[valid_mask]
        logits_t = F.linear(h_tv.float(), w_t.float(), b_t.float() if b_t is not None else None)
        log_p_t = F.log_softmax(logits_t * inv_t, dim=-1)
        topk_log_p_t, topk_idx = torch.topk(log_p_t, k=k, dim=-1)
        topk_p_t = topk_log_p_t.exp()
        if k < vocab_size:
            masked_log_p_t = log_p_t.scatter(-1, topk_idx, float("-inf"))
            tail_log_p_t = torch.logsumexp(masked_log_p_t, dim=-1)
            tail_p_t = tail_log_p_t.exp()
        else:
            tail_log_p_t = None
            tail_p_t = None

    topk_log_p_s = log_p_s.gather(-1, topk_idx)
    kl_tok = (topk_p_t * (topk_log_p_t - topk_log_p_s)).sum(dim=-1)

    if k < vocab_size and tail_log_p_t is not None and tail_p_t is not None:
        masked_log_p_s = log_p_s.scatter(-1, topk_idx, float("-inf"))
        tail_log_p_s = torch.logsumexp(masked_log_p_s, dim=-1)
        tail_term = torch.where(
            tail_p_t > 0.0,
            tail_p_t * (tail_log_p_t - tail_log_p_s),
            torch.zeros_like(tail_p_t),
        )
        kl_tok = kl_tok + tail_term

    kl_sum = kl_tok.sum() * (float(kl_temp) ** 2)
    return ce_sum, kl_sum


def chunked_topk_tail_kl_ce(
    student_hidden: torch.Tensor,
    student_lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    student_lm_head_bias: Optional[torch.Tensor] = None,
    teacher_hidden: Optional[torch.Tensor] = None,
    teacher_lm_head_weight: Optional[torch.Tensor] = None,
    teacher_lm_head_bias: Optional[torch.Tensor] = None,
    kl_weight: float = 0.0,
    kl_topk: int = 64,
    kl_temp: float = 1.0,
    chunk_tokens: int = 256,
    ignore_index: int = -100,
    use_checkpoint: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute ``(1 - kl_weight) * CE + kl_weight * KL_topk_tail`` in FP32 chunks.

    Inputs must already be aligned (for causal LM, pass ``hidden[:, :-1, :]`` and
    ``labels[:, 1:]``). Uses ``torch.utils.checkpoint.checkpoint`` per chunk when
    gradients are enabled so only one ``(chunk_tokens, V)`` tensor lives in memory.
    """
    if not (0.0 <= kl_weight <= 1.0):
        raise ValueError(f"kl_weight must be in [0, 1], got {kl_weight}")
    if kl_temp <= 0.0:
        raise ValueError(f"kl_temp must be > 0, got {kl_temp}")
    if kl_weight > 0.0 and (teacher_hidden is None or teacher_lm_head_weight is None):
        raise ValueError("teacher_hidden and teacher_lm_head_weight are required when kl_weight > 0")
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be > 0, got {chunk_tokens}")

    h_s = student_hidden.reshape(-1, student_hidden.shape[-1])
    y_all = labels.reshape(-1)
    n_tokens = h_s.shape[0]
    if y_all.shape[0] != n_tokens:
        raise ValueError(f"Token count mismatch: hidden={n_tokens}, labels={y_all.shape[0]}")

    h_t = None
    if kl_weight > 0.0 and teacher_hidden is not None:
        h_t = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
        if h_t.shape[0] != n_tokens:
            raise ValueError(f"Teacher token count mismatch: student={n_tokens}, teacher={h_t.shape[0]}")

    n_valid = int((y_all != ignore_index).sum().item())
    if n_valid == 0:
        zero = h_s.sum() * 0.0
        return zero, {"ce_loss": 0.0, "kl_loss": 0.0, "total_loss": 0.0, "n_tokens": 0}

    ce_total = torch.zeros((), device=h_s.device, dtype=torch.float32)
    kl_total = torch.zeros((), device=h_s.device, dtype=torch.float32)
    do_ckpt = use_checkpoint and torch.is_grad_enabled() and (n_tokens > chunk_tokens)

    # Note: checkpoint does not allow Optional[Tensor]=None cleanly in all versions
    # without keyword args; pass positional dummy-free lambda via explicit wrapper.
    for start in range(0, n_tokens, chunk_tokens):
        end = min(start + chunk_tokens, n_tokens)
        h_sc = h_s[start:end]
        y_c = y_all[start:end]
        h_tc = h_t[start:end] if h_t is not None else None

        if do_ckpt:
            def _fn(hs_arg, ws_arg, bs_arg, y_arg, ht_arg, wt_arg, bt_arg):
                return _chunk_loss_fn(
                    hs_arg,
                    ws_arg,
                    bs_arg,
                    y_arg,
                    ht_arg,
                    wt_arg,
                    bt_arg,
                    kl_weight,
                    kl_topk,
                    kl_temp,
                    ignore_index,
                )

            ce_c, kl_c = checkpoint(
                _fn,
                h_sc,
                student_lm_head_weight,
                student_lm_head_bias,
                y_c,
                h_tc,
                teacher_lm_head_weight,
                teacher_lm_head_bias,
                use_reentrant=False,
            )
        else:
            ce_c, kl_c = _chunk_loss_fn(
                h_sc,
                student_lm_head_weight,
                student_lm_head_bias,
                y_c,
                h_tc,
                teacher_lm_head_weight,
                teacher_lm_head_bias,
                kl_weight,
                kl_topk,
                kl_temp,
                ignore_index,
            )
        ce_total = ce_total + ce_c
        kl_total = kl_total + kl_c

    ce_mean = ce_total / float(n_valid)
    kl_mean = kl_total / float(n_valid)
    total = (1.0 - float(kl_weight)) * ce_mean + float(kl_weight) * kl_mean
    return total, {
        "ce_loss": float(ce_mean.detach().item()),
        "kl_loss": float(kl_mean.detach().item()),
        "total_loss": float(total.detach().item()),
        "n_tokens": n_valid,
    }


def reference_topk_tail_kl_ce_from_logits(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor] = None,
    kl_weight: float = 0.0,
    kl_topk: int = 64,
    kl_temp: float = 1.0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Unchunked reference implementation for correctness testing."""
    z_s = student_logits.reshape(-1, student_logits.shape[-1]).float()
    y = labels.reshape(-1)
    valid = y != ignore_index
    z_s = z_s[valid]
    y = y[valid]
    n_valid = int(y.numel())
    if n_valid == 0:
        zero = student_logits.sum() * 0.0
        return zero, {"ce_loss": 0.0, "kl_loss": 0.0, "total_loss": 0.0, "n_tokens": 0}

    ce_mean = F.cross_entropy(z_s, y, reduction="mean")
    if kl_weight <= 0.0 or teacher_logits is None:
        return ce_mean, {
            "ce_loss": float(ce_mean.detach().item()),
            "kl_loss": 0.0,
            "total_loss": float(ce_mean.detach().item()),
            "n_tokens": n_valid,
        }

    z_t = teacher_logits.reshape(-1, teacher_logits.shape[-1]).float()[valid]
    vocab_size = z_s.shape[-1]
    k = min(int(kl_topk), vocab_size)
    inv_t = 1.0 / float(kl_temp)
    log_p_s = F.log_softmax(z_s * inv_t, dim=-1)
    log_p_t = F.log_softmax(z_t * inv_t, dim=-1)
    p_t = log_p_t.exp()

    topk_log_p_t, topk_idx = torch.topk(log_p_t, k=k, dim=-1)
    topk_p_t = topk_log_p_t.exp()
    topk_log_p_s = log_p_s.gather(-1, topk_idx)

    kl = (topk_p_t * (topk_log_p_t - topk_log_p_s)).sum(dim=-1)
    if k < vocab_size:
        mask = torch.ones_like(p_t, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, False)
        tail_p_t = (p_t * mask).sum(dim=-1)
        tail_p_s = (log_p_s.exp() * mask).sum(dim=-1).clamp_min(1e-30)
        kl = kl + torch.where(
            tail_p_t > 0.0,
            tail_p_t * (tail_p_t.clamp_min(1e-30).log() - tail_p_s.log()),
            torch.zeros_like(tail_p_t),
        )
    kl_mean = kl.mean() * (float(kl_temp) ** 2)
    total = (1.0 - float(kl_weight)) * ce_mean + float(kl_weight) * kl_mean
    return total, {
        "ce_loss": float(ce_mean.detach().item()),
        "kl_loss": float(kl_mean.detach().item()),
        "total_loss": float(total.detach().item()),
        "n_tokens": n_valid,
    }
