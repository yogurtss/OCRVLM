import importlib
import json
from hashlib import sha256
from pathlib import Path

import yaml


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def load(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf8"))
    if "extends" in cfg:
        parent = load(path.parent / cfg.pop("extends"))
        for key, value in cfg.items():
            if isinstance(value, dict) and isinstance(parent.get(key), dict):
                parent[key].update(value)
            else:
                parent[key] = value
        cfg = parent
    for key in ("model", "dataset"):
        if key + "_config" in cfg:
            cfg[key] = load(path.parent / cfg[key + "_config"])
    if isinstance(cfg.get("datasets"), dict):
        for task_name, rel in list(cfg["datasets"].items()):
            if isinstance(rel, str):
                cfg[f"{task_name}_dataset"] = load(path.parent / rel)
    return cfg


def adapter(config):
    module, name = config["adapter"].split(":")
    return getattr(importlib.import_module(module), name)(config)
