"""Configuration loader with base.yaml inheritance, CLI overrides, and provenance saving."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into a deep copy of base."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def parse_scalar(value: str) -> Any:
    """Parse CLI override string into bool/int/float/list/str via YAML safe_load."""
    return yaml.safe_load(value)


def apply_dot_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply CLI overrides of form `section.subkey=value`."""
    if not overrides:
        return cfg
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override (expected key=value): {item!r}")
        key_path, raw_val = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"Empty key in override: {item!r}")
        cur = out
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = parse_scalar(raw_val.strip())
    return out


def load_config(config_path: Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load YAML config with optional `inherits` (relative to config_path parent)."""
    config_path = Path(config_path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    inherits = raw.pop("inherits", None)
    if inherits:
        parent_path = (config_path.parent / inherits).resolve()
        base_cfg = load_config(parent_path)
        cfg = deep_merge(base_cfg, raw)
    else:
        cfg = raw
    cfg = apply_dot_overrides(cfg, overrides)
    cfg.setdefault("_meta", {})
    cfg["_meta"]["config_path"] = str(config_path)
    return cfg


def apply_seed_override(cfg: dict[str, Any], seed: int | None) -> dict[str, Any]:
    """
    Override `experiment.seed` and isolate `experiment.run_id` + `backup.rclone_dest`
    by appending `_s<seed>` so multi-seed runs never overwrite existing runs or each other.
    """
    if seed is None:
        return copy.deepcopy(cfg)

    out = copy.deepcopy(cfg)
    seed_int = int(seed)
    suffix = f"_s{seed_int}"

    exp = out.setdefault("experiment", {})
    exp["seed"] = seed_int
    run_id = str(exp.get("run_id", "run")).strip() or "run"
    if not run_id.endswith(suffix):
        exp["run_id"] = f"{run_id}{suffix}"

    backup = out.get("backup")
    if isinstance(backup, dict):
        rclone_dest = str(backup.get("rclone_dest", "")).strip()
        if rclone_dest:
            clean_dest = rclone_dest.rstrip("/")
            if not clean_dest.endswith(suffix):
                backup["rclone_dest"] = f"{clean_dest}{suffix}"

    return out


def get_git_commit(repo_dir: Path | None = None) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir) if repo_dir else None,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def save_effective_config(cfg: dict[str, Any], output_dir: Path) -> Path:
    """Persist effective YAML config + git commit for full experiment reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)
    to_save = copy.deepcopy(cfg)
    to_save.setdefault("_meta", {})
    to_save["_meta"]["git_commit"] = get_git_commit()
    out_path = output_dir / "effective_config.yaml"
    out_path.write_text(
        yaml.safe_dump(to_save, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    # Also save JSON copy for quick machine inspection
    (output_dir / "effective_config.json").write_text(
        json.dumps(to_save, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path
