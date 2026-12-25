"""Configuration loading and shared paths."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

SYNTHETIC_MARKER = "SYNTHETIC_DATA_DO_NOT_PUBLISH"


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML config. `overrides` are 'a.b.c=value' strings (YAML-parsed)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    cfg["_config_path"] = str(path.resolve())
    cfg["_base_dir"] = str(path.resolve().parent.parent)  # code/
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def out_path(cfg: dict, *parts: str) -> Path:
    base = Path(cfg["output_dir"])
    if not base.is_absolute():
        base = Path(cfg["_base_dir"]) / base
    p = base.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def paper_path(cfg: dict, *parts: str) -> Path:
    base = Path(cfg["paper_dir"])
    if not base.is_absolute():
        base = Path(cfg["_base_dir"]) / base
    p = base.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def is_synthetic(cfg: dict) -> bool:
    """True if ANY configured dataset root carries the synthetic marker."""
    for site in [cfg["train_site"], *cfg["external_sites"]]:
        root = Path(cfg["sites"][site]["root"])
        if (root / SYNTHETIC_MARKER).exists():
            return True
    return False


def copy_cfg(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
