"""Unit tests verifying YAML server configs and dry-run entrypoints for HNCD and HNSD."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_hncd_config as rhc


def test_hncd_yaml_configs_parse_and_expand_env(monkeypatch):
    monkeypatch.setenv("OCR_MODEL_PADDLE18", "/custom/server/paddle18")
    for name in ("hncd_mini.yaml", "hncd_full.yaml"):
        cfg = rhc.load_config(REPO_ROOT / "configs" / name)
        assert cfg["decoding"]["methods"][0]["alpha"] == 0.0
        assert cfg["decoding"]["methods"][1]["alpha"] == 2.0
        assert cfg["decoding"]["methods"][1]["eps"] == 0.001
        paths = {m["name"]: m["path"] for m in cfg["models"]}
        assert paths["paddleocr_vl18"] == "/custom/server/paddle18"


def test_hncd_and_hnsd_dry_runs_succeed():
    for cfg_name in ("configs/hncd_mini.yaml", "configs/hncd_full.yaml"):
        res = subprocess.run(
            [sys.executable, "scripts/run_hncd_config.py", "--config", cfg_name, "--dry-run"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
        assert len(data["models"]) == 3
        assert len(data["methods"]) == 2

    for mode in ("plain_sft", "hnsd_zero_typo", "hnsd_full"):
        res = subprocess.run(
            [sys.executable, "scripts/train_hnsd.py", "--config", "configs/hnsd_train.yaml", "--mode", mode, "--dry-run"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
        assert data["mode"] == mode
        assert data["hnsd"]["alpha"] == 2.0
