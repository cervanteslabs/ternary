"""Con checkpointing salen los mismos gradientes y se guarda menos memoria."""
import pytest
import torch

from cervanteslabs.models import build_model
from cervanteslabs.train.checkpointing import activar_checkpoint


def correr(kind, checkpoint, extra):
    torch.manual_seed(0)
    model, _ = build_model(dict(kind=kind, d_model=32, n_layers=3, n_heads=4, d_ff=64,
                                max_len=16, **extra), 50)
    if checkpoint:
        activar_checkpoint(model)
    guardado = 0

    def pack(t):
        nonlocal guardado
        guardado += t.numel()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = model(torch.randint(0, 50, (2, 16))).square().mean()
    loss.backward()
    return loss.detach(), [p.grad for p in model.parameters()], list(model.state_dict()), guardado


@pytest.mark.parametrize("kind,extra", [("tinylm", {}), ("looped", {"loops": 2})])
def test_mismos_gradientes(kind, extra):
    loss, grads, claves, guardado = correr(kind, False, extra)
    loss_c, grads_c, claves_c, guardado_c = correr(kind, True, extra)
    assert torch.equal(loss, loss_c)
    assert all(torch.equal(a, b) for a, b in zip(grads, grads_c))
    assert claves == claves_c
    assert guardado_c < guardado
