"""Load configs/base.yaml merged with one model config, e.g. load_config("lgbm_baseline")."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(name: str | None = None, overrides: dict | None = None) -> dict:
    """base.yaml + configs/<name>.yaml + overrides (dict), later values win."""
    cfg = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    if name:
        path = CONFIG_DIR / (name if name.endswith(".yaml") else f"{name}.yaml")
        cfg = _merge(cfg, yaml.safe_load(path.read_text()) or {})
        cfg["config_name"] = path.stem
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg
