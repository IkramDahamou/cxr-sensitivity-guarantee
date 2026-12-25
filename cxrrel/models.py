"""Backbones (timm) with a single-logit head preceded by an explicit nn.Dropout.

timm's ``drop_rate`` argument applies *functional* dropout (F.dropout) inside
``forward_head``; no ``nn.Dropout`` module exists, so it cannot be switched on
at inference. We therefore build the backbone with ``drop_rate=0`` and wrap the
classifier as ``nn.Sequential(nn.Dropout(p), Linear)``. During training this is
the same computation as timm's (dropout on the pooled features, then the
linear layer), so checkpoints trained with the previous code load unchanged
after renaming ``<clf>.weight`` -> ``<clf>.1.weight`` (see ``load_checkpoint``).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _classifier_path(model: nn.Module) -> str:
    """Dotted attribute path of the timm classifier ('fc', 'classifier', 'head.fc')."""
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", {})
    return cfg.get("classifier", "fc")


def _get_attr(model: nn.Module, path: str) -> nn.Module:
    for p in path.split("."):
        model = getattr(model, p)
    return model


def _set_attr(model: nn.Module, path: str, value: nn.Module) -> None:
    *parents, last = path.split(".")
    for p in parents:
        model = getattr(model, p)
    setattr(model, last, value)


def build_model(name: str, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    import timm
    model = timm.create_model(name, pretrained=pretrained, num_classes=1, drop_rate=0.0)
    path = _classifier_path(model)
    head = _get_attr(model, path)
    if not isinstance(head, nn.Linear):
        raise NotImplementedError(f"{name}: classifier '{path}' is {type(head).__name__}, expected Linear")
    _set_attr(model, path, nn.Sequential(nn.Dropout(p=dropout), head))
    return model


def enable_mc_dropout(model: nn.Module) -> int:
    """Eval mode everywhere (BatchNorm frozen) except nn.Dropout modules.

    Returns the number of dropout modules switched to train mode; callers
    should treat 0 as an error (no stochasticity would be sampled).
    """
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Dropout) and m.p > 0:
            m.train()
            n += 1
    return n


def gradcam_target_layer(model: nn.Module, name: str):
    """Last convolutional block, used by Grad-CAM / Score-CAM."""
    if name.startswith("resnet"):
        return model.layer4[-1]
    if name.startswith("densenet"):
        return model.features[-1] if hasattr(model, "features") else model.norm5
    if name.startswith("efficientnet"):
        return model.conv_head
    raise NotImplementedError(f"CAM target layer not defined for {name}")


def load_checkpoint(path, name: str, dropout: float) -> nn.Module:
    model = build_model(name, pretrained=False, dropout=dropout)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(upgrade_state_dict(state, _classifier_path(model)))
    return model


def upgrade_state_dict(state: dict, clf: str) -> dict:
    """Map checkpoints saved before the explicit-dropout head (``<clf>.weight``)
    onto the current layout (``<clf>.1.weight``). No-op for new checkpoints."""
    out = dict(state)
    for suffix in ("weight", "bias"):
        old, new = f"{clf}.{suffix}", f"{clf}.1.{suffix}"
        if old in out and new not in out:
            out[new] = out.pop(old)
    return out
