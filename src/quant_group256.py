"""Group-256 block-aligned ternary quantization matching ggml's block_tq2_0 (QK_K=256).

This module implements SubLN-free ternary quantization-aware training (QAT) with
progressive crystallization straight-through estimation (STE) and bit-exact FP16
snapping so that llama.cpp's ``quantize_row_tq2_0_ref`` packs snapped weights with
zero dequantization error (``max_abs_diff == 0.0``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

QK_K = 256
FP16_MAX = 65504.0

EXCLUDED_LEAF_NAMES = frozenset(
    {
        "embed_in",
        "embed_tokens",
        "lm_head",
        "embed_out",
    }
)


def _import_glm4_router_class():
    try:
        from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeTopkRouter

        return Glm4MoeTopkRouter
    except Exception:
        return None


def _compute_absmean_q_alpha(w_g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 absmean scale and ternary codes for blocks ``(..., 256)``."""
    alpha_g = w_g.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    q_g = torch.clamp(torch.round(w_g / alpha_g), -1.0, 1.0)
    return alpha_g, q_g


def _compute_l2_opt_q_alpha(
    w_g: torch.Tensor,
    n_grid: int = 19,
    iters: int = 5,
    grid_min: float = 0.25,
    grid_max: float = 1.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve ``min_{alpha, q in {-1,0,1}^256} ||w - alpha * q||_2^2`` in FP32.

    Uses a vectorized threshold grid search over ``[grid_min, grid_max] * rms``
    followed by alternating closed-form updates ``q = round(w / alpha)`` and
    ``alpha = (w . q) / max(||q||^2, 1)``.
    """
    orig_shape = w_g.shape
    blocks = w_g.reshape(-1, orig_shape[-1])
    w_abs = blocks.abs()
    w_norm2 = blocks.square().sum(dim=-1)
    rms = torch.sqrt((w_norm2 / blocks.shape[-1]).clamp_min(1e-24))

    best_err = w_norm2.clone()
    best_alpha = torch.zeros(blocks.shape[0], device=blocks.device, dtype=torch.float32)

    factors = torch.linspace(grid_min, grid_max, n_grid, device=blocks.device, dtype=torch.float32)
    for f in factors:
        tau = rms * f
        mask = w_abs > tau.unsqueeze(-1)
        q_cnt = mask.sum(dim=-1).to(torch.float32)
        dot = (w_abs * mask.to(torch.float32)).sum(dim=-1)
        valid = q_cnt > 0.0
        safe_cnt = q_cnt.clamp_min(1.0)
        alpha_cand = torch.where(valid, dot / safe_cnt, torch.zeros_like(dot))
        # ||w - alpha*q||^2 = ||w||^2 - (w.q)^2 / ||q||^2 for optimal alpha*
        err = torch.where(valid, w_norm2 - (dot * dot) / safe_cnt, w_norm2)
        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_alpha = torch.where(improved, alpha_cand, best_alpha)

    alpha = best_alpha.unsqueeze(-1)
    for _ in range(max(iters, 0)):
        safe_alpha = alpha.clamp_min(1e-12)
        q_cand = torch.where(
            alpha > 0.0,
            torch.clamp(torch.round(blocks / safe_alpha), -1.0, 1.0),
            torch.zeros_like(blocks),
        )
        q_cnt = q_cand.square().sum(dim=-1, keepdim=True)
        dot = (blocks * q_cand).sum(dim=-1, keepdim=True)
        valid = q_cnt > 0.0
        alpha_new = torch.where(
            valid,
            (dot / q_cnt.clamp_min(1.0)).clamp_min(0.0),
            torch.zeros_like(dot),
        )
        alpha = alpha_new

    safe_alpha = alpha.clamp_min(1e-12)
    q = torch.where(
        alpha > 0.0,
        torch.clamp(torch.round(blocks / safe_alpha), -1.0, 1.0),
        torch.zeros_like(blocks),
    )
    return alpha.reshape(*orig_shape[:-1], 1), q.reshape(orig_shape)


def compute_group256_q_alpha(
    weight: torch.Tensor,
    scale_mode: str = "absmean",
    l2_iters: int = 5,
    l2_grid: int = 19,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 ``(alpha_g, q_g)`` for a 2D weight with ``in_features % 256 == 0``."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % QK_K != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by QK_K ({QK_K})"
        )
    w_g = weight.detach().to(torch.float32).reshape(out_features, in_features // QK_K, QK_K)
    if scale_mode == "absmean":
        return _compute_absmean_q_alpha(w_g)
    if scale_mode == "l2_opt":
        return _compute_l2_opt_q_alpha(w_g, n_grid=l2_grid, iters=l2_iters)
    raise ValueError(f"Unknown scale_mode: {scale_mode!r} (expected 'absmean' or 'l2_opt')")


def quantize_group256_ste(
    weight: torch.Tensor,
    lam: float = 1.0,
    scale_mode: str = "absmean",
    l2_iters: int = 5,
) -> torch.Tensor:
    """Apply progressive crystallization Group-256 ternary STE in FP32.

    ``W_eff = (1 - lam) * W + lam * (W + (W_q - W).detach())``

    El entrenamiento usa α en FP32 y la exportación α redondeado a FP16 (error relativo ≤ 2⁻¹¹ por bloque).
    """
    if lam <= 0.0:
        return weight

    orig_dtype = weight.dtype
    out_features, in_features = weight.shape
    if in_features % QK_K != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by QK_K ({QK_K})"
        )

    w_fp32 = weight.to(torch.float32)
    alpha_g, q_g = compute_group256_q_alpha(
        weight, scale_mode=scale_mode, l2_iters=l2_iters
    )
    w_q = (q_g * alpha_g).reshape(out_features, in_features)
    # Straight-through estimator: forward uses W_q, backward passes dL/dW unchanged.
    w_ste = w_fp32 + (w_q - w_fp32).detach()
    if lam >= 1.0:
        w_eff = w_ste
    else:
        w_eff = (1.0 - lam) * w_fp32 + lam * w_ste
    return w_eff.to(orig_dtype)


@torch.no_grad()
def snap_tensor_group256(
    weight: torch.Tensor,
    scale_mode: str = "absmean",
    l2_iters: int = 5,
    l2_grid: int = 19,
    out_dtype: torch.dtype = torch.float16,
    max_blocks_per_chunk: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Snap a 2D weight tensor to exact FP16-scale ternary values for ``block_tq2_0``.

    Casts ``alpha_g`` to ``torch.float16`` *first* and then forms
    ``W_snap = q_g.to(torch.float16) * alpha_fp16`` so that for every block with at
    least one nonzero trit, ``max_j |W_snap[j]| == alpha_fp16`` exactly.

    ``out_dtype`` must be ``torch.float16`` or ``torch.float32`` (``bfloat16`` is
    rejected because its 7-bit mantissa truncates FP16 scales and breaks bit-exact
    ``TQ2_0`` packing).
    """
    if out_dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"out_dtype must be torch.float16 or torch.float32 for exact TQ2_0 snapping, got {out_dtype}"
        )
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % QK_K != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by QK_K ({QK_K})"
        )

    blocks_per_row = in_features // QK_K
    rows_per_chunk = max(1, max_blocks_per_chunk // max(blocks_per_row, 1))

    w_snap = torch.empty((out_features, in_features), dtype=out_dtype, device=weight.device)
    total_weights = out_features * in_features
    num_blocks = out_features * blocks_per_row
    zero_count = 0
    pos_count = 0
    neg_count = 0
    all_zero_blocks = 0
    overflow_blocks = 0
    sq_err_sum = 0.0
    orig_sq_sum = 0.0

    for r0 in range(0, out_features, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, out_features)
        chunk = weight[r0:r1]
        alpha_g, q_g = compute_group256_q_alpha(
            chunk, scale_mode=scale_mode, l2_iters=l2_iters, l2_grid=l2_grid
        )
        # Guard against non-finite values and FP16 overflow before casting.
        alpha_g = torch.nan_to_num(alpha_g, nan=0.0, posinf=FP16_MAX, neginf=0.0)
        overflow_blocks += int((alpha_g > FP16_MAX).sum().item())
        alpha_clamped = alpha_g.clamp(min=0.0, max=FP16_MAX)
        alpha_fp16 = alpha_clamped.to(torch.float16)

        # Zero trits whenever FP16 scale underflows to zero.
        nonzero_scale = alpha_fp16 > 0
        q_clean = torch.where(nonzero_scale, q_g, torch.zeros_like(q_g))
        q_fp16 = q_clean.to(torch.float16)

        block_snap_fp16 = q_fp16 * alpha_fp16
        w_snap[r0:r1] = block_snap_fp16.reshape(r1 - r0, in_features).to(out_dtype)

        zero_count += int((q_clean == 0).sum().item())
        pos_count += int((q_clean > 0).sum().item())
        neg_count += int((q_clean < 0).sum().item())
        all_zero_blocks += int((q_clean.abs().sum(dim=-1) == 0).sum().item())

        orig_f32 = chunk.detach().to(torch.float32)
        snap_f32 = block_snap_fp16.reshape(r1 - r0, in_features).to(torch.float32)
        sq_err_sum += float((orig_f32 - snap_f32).square().sum().item())
        orig_sq_sum += float(orig_f32.square().sum().item())

    stats = {
        "total_weights": int(total_weights),
        "num_blocks": int(num_blocks),
        "zero_count": int(zero_count),
        "pos_count": int(pos_count),
        "neg_count": int(neg_count),
        "all_zero_blocks": int(all_zero_blocks),
        "fp16_overflow_blocks": int(overflow_blocks),
        "sq_err_sum": float(sq_err_sum),
        "orig_sq_sum": float(orig_sq_sum),
    }
    return w_snap, stats


class Group256Linear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` using Group-256 ternary STE."""

    def __init__(
        self,
        linear: nn.Linear,
        scale_mode: str = "absmean",
        l2_iters: int = 5,
        lam: float = 0.0,
    ) -> None:
        super().__init__()
        if linear.in_features % QK_K != 0:
            raise ValueError(
                f"Group256Linear requires in_features % {QK_K} == 0, got {linear.in_features}"
            )
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.scale_mode = scale_mode
        self.l2_iters = l2_iters
        self.lam = float(lam)
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = quantize_group256_ste(
            self.weight,
            lam=self.lam,
            scale_mode=self.scale_mode,
            l2_iters=self.l2_iters,
        )
        bias = self.bias
        if x.is_floating_point() and not torch.is_autocast_enabled():
            if w_eff.dtype != x.dtype:
                w_eff = w_eff.to(x.dtype)
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
        return F.linear(x, w_eff, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, scale_mode={self.scale_mode!r}, "
            f"lam={self.lam:.3f}"
        )


def classify_linear_for_group256(
    full_name: str,
    module: nn.Module,
    router_cls=None,
) -> Tuple[bool, str]:
    """Return ``(eligible, reason)`` for wrapping a module with ``Group256Linear``."""
    if router_cls is not None and isinstance(module, router_cls):
        return False, "moe_router_class"
    if not isinstance(module, nn.Linear):
        return False, "not_linear"

    leaf = full_name.rsplit(".", 1)[-1]
    if leaf in EXCLUDED_LEAF_NAMES or full_name in EXCLUDED_LEAF_NAMES:
        return False, "embedding_or_lm_head"
    if full_name == "mlp.gate" or full_name.endswith(".mlp.gate"):
        return False, "moe_router_gate"
    if module.out_features <= 64:
        return False, "small_out_features_le_64"
    if module.in_features % QK_K != 0:
        return False, f"in_features_not_divisible_by_{QK_K}"
    return True, "eligible"


def _set_child_module(root: nn.Module, full_name: str, new_module: nn.Module) -> None:
    parts = full_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def wrap_model_group256(
    model: nn.Module,
    scale_mode: str = "absmean",
    l2_iters: int = 5,
    lam: float = 0.0,
) -> Dict[str, object]:
    """Wrap eligible ``nn.Linear`` layers with ``Group256Linear`` in-place.

    Strictly excludes embeddings, output head (``lm_head``/``embed_out``), MoE router
    gates, layers with ``out_features <= 64``, and non-256-aligned linears (reported
    explicitly in ``non_256_linear_layers``).
    """
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam}")

    router_cls = _import_glm4_router_class()
    to_wrap: List[Tuple[str, nn.Linear]] = []
    skipped_layers: List[Dict[str, object]] = []
    non_256_linear_layers: List[Dict[str, object]] = []
    skipped_params = 0

    for name, mod in list(model.named_modules()):
        if not name:
            continue
        if isinstance(mod, Group256Linear):
            continue
        if router_cls is not None and isinstance(mod, router_cls):
            n_p = sum(p.numel() for p in mod.parameters(recurse=False))
            skipped_layers.append({"name": name, "reason": "moe_router_class", "params": n_p})
            skipped_params += n_p
            continue
        if not isinstance(mod, nn.Linear):
            continue

        eligible, reason = classify_linear_for_group256(name, mod, router_cls=router_cls)
        n_p = sum(p.numel() for p in mod.parameters(recurse=False))
        if eligible:
            to_wrap.append((name, mod))
        else:
            entry = {
                "name": name,
                "reason": reason,
                "in_features": mod.in_features,
                "out_features": mod.out_features,
                "params": n_p,
            }
            skipped_layers.append(entry)
            skipped_params += n_p
            if reason == f"in_features_not_divisible_by_{QK_K}":
                non_256_linear_layers.append(entry)

    wrapped_names: List[str] = []
    wrapped_params = 0
    for name, linear in to_wrap:
        wrapper = Group256Linear(linear, scale_mode=scale_mode, l2_iters=l2_iters, lam=lam)
        _set_child_module(model, name, wrapper)
        wrapped_names.append(name)
        wrapped_params += sum(p.numel() for p in wrapper.parameters(recurse=False))

    return {
        "wrapped_layers": len(wrapped_names),
        "wrapped_params": int(wrapped_params),
        "skipped_layers": len(skipped_layers),
        "skipped_params": int(skipped_params),
        "non_256_linear_layers": non_256_linear_layers,
        "wrapped_names": wrapped_names,
        "skipped_details": skipped_layers,
    }


def set_crystallization_lambda(model: nn.Module, lam: float) -> int:
    """Update crystallization factor ``lam`` in ``[0, 1]`` on all ``Group256Linear`` layers."""
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    count = 0
    for mod in model.modules():
        if isinstance(mod, Group256Linear):
            mod.lam = float(lam)
            count += 1
    return count


def _aggregate_snap_stats(layer_stats: List[Dict[str, float]]) -> Dict[str, object]:
    total_w = sum(int(s["total_weights"]) for s in layer_stats)
    num_blocks = sum(int(s["num_blocks"]) for s in layer_stats)
    zero_c = sum(int(s["zero_count"]) for s in layer_stats)
    pos_c = sum(int(s["pos_count"]) for s in layer_stats)
    neg_c = sum(int(s["neg_count"]) for s in layer_stats)
    all_zero_b = sum(int(s["all_zero_blocks"]) for s in layer_stats)
    overflow_b = sum(int(s["fp16_overflow_blocks"]) for s in layer_stats)
    sq_err = sum(float(s["sq_err_sum"]) for s in layer_stats)
    orig_sq = sum(float(s["orig_sq_sum"]) for s in layer_stats)
    denom = max(total_w, 1)
    rmse = (sq_err / denom) ** 0.5
    rel_l2 = (sq_err / max(orig_sq, 1e-30)) ** 0.5
    return {
        "snapped_layers": len(layer_stats),
        "total_weights": total_w,
        "num_blocks": num_blocks,
        "zero_frac": zero_c / denom,
        "pos_frac": pos_c / denom,
        "neg_frac": neg_c / denom,
        "all_zero_blocks": all_zero_b,
        "fp16_overflow_blocks": overflow_b,
        "rmse": rmse,
        "relative_l2_error": rel_l2,
    }


@torch.no_grad()
def unwrap_and_snap_for_export(
    model: nn.Module,
    out_dtype: torch.dtype = torch.float16,
    snap_weights: bool = True,
    scale_mode: Optional[str] = None,
    l2_iters: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Restore native ``nn.Linear`` layers and optionally snap weights for ``TQ2_0``.

    Returns ``(model, stats)`` with zero remaining ``Group256Linear`` modules so the
    resulting Hugging Face checkpoint uses 100% standard model classes.
    """
    if snap_weights and out_dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"out_dtype must be torch.float16 or torch.float32 for exact TQ2_0 snapping, got {out_dtype}"
        )

    wrapped: List[Tuple[str, Group256Linear]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, Group256Linear)
    ]

    layer_stats: List[Dict[str, float]] = []
    for name, mod in wrapped:
        target_dtype = out_dtype if snap_weights else mod.weight.dtype
        new_linear = nn.Linear(
            mod.in_features,
            mod.out_features,
            bias=(mod.bias is not None),
            device=mod.weight.device,
            dtype=target_dtype,
        )
        if snap_weights:
            s_mode = scale_mode if scale_mode is not None else mod.scale_mode
            iters = l2_iters if l2_iters is not None else mod.l2_iters
            w_snap, stats = snap_tensor_group256(
                mod.weight,
                scale_mode=s_mode,
                l2_iters=iters,
                out_dtype=out_dtype,
            )
            new_linear.weight.copy_(w_snap)
            layer_stats.append(stats)
        else:
            new_linear.weight.copy_(mod.weight.detach())

        if mod.bias is not None:
            new_linear.bias.copy_(mod.bias.detach().to(target_dtype))
        _set_child_module(model, name, new_linear)

    remaining = sum(1 for m in model.modules() if isinstance(m, Group256Linear))
    if remaining != 0:
        raise RuntimeError(f"Expected 0 remaining Group256Linear modules, found {remaining}")

    agg = _aggregate_snap_stats(layer_stats) if layer_stats else {"snapped_layers": 0}
    agg["out_dtype"] = str(out_dtype)
    return model, agg


@torch.no_grad()
def snap_group256_weights(
    model: nn.Module,
    out_dtype: torch.dtype = torch.float16,
    scale_mode: str = "absmean",
    l2_iters: int = 5,
    l2_grid: int = 19,
) -> Dict[str, object]:
    """Snap eligible native ``nn.Linear`` layers in-place without wrapping."""
    if out_dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"out_dtype must be torch.float16 or torch.float32 for exact TQ2_0 snapping, got {out_dtype}"
        )

    router_cls = _import_glm4_router_class()
    layer_stats: List[Dict[str, float]] = []
    skipped_layers: List[Dict[str, object]] = []
    non_256_linear_layers: List[Dict[str, object]] = []

    for name, mod in list(model.named_modules()):
        if not name or not isinstance(mod, nn.Linear):
            continue
        eligible, reason = classify_linear_for_group256(name, mod, router_cls=router_cls)
        if not eligible:
            entry = {
                "name": name,
                "reason": reason,
                "in_features": mod.in_features,
                "out_features": mod.out_features,
            }
            skipped_layers.append(entry)
            if reason == f"in_features_not_divisible_by_{QK_K}":
                non_256_linear_layers.append(entry)
            continue

        w_snap, stats = snap_tensor_group256(
            mod.weight,
            scale_mode=scale_mode,
            l2_iters=l2_iters,
            l2_grid=l2_grid,
            out_dtype=out_dtype,
        )
        mod.weight.data = w_snap
        if mod.bias is not None and mod.bias.dtype != out_dtype:
            mod.bias.data = mod.bias.data.to(out_dtype)
        layer_stats.append(stats)

    agg = _aggregate_snap_stats(layer_stats)
    agg["skipped_layers"] = len(skipped_layers)
    agg["non_256_linear_layers"] = non_256_linear_layers
    agg["out_dtype"] = str(out_dtype)
    agg["scale_mode"] = scale_mode
    return agg
