import argparse
import importlib
import importlib.metadata
import os
import platform
from pathlib import Path
import random
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch

from .config import adapter, load, read, save, digest
from .data.render import render
from .experiments.common import Context


STAGES = dict(
    behavior="behavior", exp1="exp1_probe", exp2="exp2_patch", exp3="exp3_heads", exp4="exp4_paths"
)


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    versions = {}
    for pkg in (
        "torch",
        "torchvision",
        "transformers",
        "tokenizers",
        "numpy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "pillow",
        "matplotlib",
        "scipy",
        "pyyaml",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(
        python=platform.python_version(),
        packages=versions,
        torch_build=str(torch.__version__),
        cuda=torch.version.cuda,
        driver=command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
    )


def execute(action, cfg, stage=None, case=None, prepare_only=False, mode="run", index=0, count=1):
    model = cfg.get("model", cfg)
    if model["model_id"] != "toy" and os.getenv("OCR_MODEL_PATH"):
        model.update(model_id=os.environ["OCR_MODEL_PATH"], local_files_only=True, revision=None)
    if action == "documents":
        from .experiments.documents import run

        return run(cfg, mode)
    if action == "cross-task":
        from .experiments.cross_task import run

        return run(cfg, mode)
    if action == "print-study":
        from .experiments.print_study import run

        return run(cfg, mode, index, count)
    if action == "case":
        from .experiments.case import run

        run(cfg, case, prepare_only)
        return
    if action == "inspect-model":
        import json

        print(json.dumps(adapter(model).info(), indent=2))
        return
    root = Path(cfg["output_root"])
    data = Path("data") / root.name
    manifest = root / "run_manifest.json"
    if action == "report":
        from .report.summary import report

        report(root, data)
        return
    if manifest.exists():
        state = read(manifest)
        if cfg != state["config"] or digest(data / "manifest.jsonl") != state["data_hash"]:
            raise ValueError(
                "Configuration or data changed. Choose a new output_root and dataset name."
            )
        if action == "prepare":
            print(f"Already prepared {data}")
            return
    elif action == "prepare":
        if (data / "manifest.jsonl").exists():
            raise FileExistsError(f"Choose a unique output directory name. {data} already exists.")
        render(cfg, data)
        state = dict(
            config=cfg,
            data_hash=digest(data / "manifest.jsonl"),
            stages={},
            environment=environment(),
            git=command("git", "rev-parse", "HEAD"),
            created=datetime.now(timezone.utc).isoformat(),
        )
        save(manifest, state)
        print(f"Prepared {data}")
        return
    else:
        raise FileNotFoundError("Run prepare first")
    if stage not in cfg["experiments"]:
        raise ValueError("Stage is disabled in this profile")
    stages = state["stages"]
    for earlier in list(STAGES)[: list(STAGES).index(stage)]:
        if stages.get(earlier, {}).get("status") != "complete":
            raise RuntimeError(f"Complete {earlier} before {stage}")
    if stages.get(stage, {}).get("status") == "complete":
        print(f"{stage} already complete")
        return
    out = root / stage
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    start = time.monotonic()
    if stage in stages:
        state.setdefault("previous_attempts", []).append({stage: stages[stage]})
    record = stages[stage] = dict(
        status="running",
        started=datetime.now(timezone.utc).isoformat(),
        git=command("git", "rev-parse", "HEAD"),
    )
    save(manifest, state)
    try:
        if stage != "behavior":
            coverage = stages["behavior"]["results"]["coverage"]
            if (
                not all(coverage.get(split) for split in ("discovery", "selection", "heldout"))
                or cfg["limits"]["mech_groups"] < 3
            ):
                raise ValueError(
                    "Insufficient aligned quartets across splits. See behavior/exclusions.json"
                )
        a = adapter(model)
        a.bind(cfg["dataset"])
        info = a.info()
        if not info["frozen"]:
            raise RuntimeError("Target weights must be frozen")
        if "revision" in state and state["revision"] != info["revision"]:
            raise ValueError("Model revision changed")
        state.update(revision=info["revision"], model_loaded=True, environment=environment())
        save(root / "model_info.json", info)
        ctx = Context(cfg, a, root, data)
        for row in ctx.samples():
            if digest(data / row["image"]) != row["image_hash"]:
                raise ValueError(f"Image hash mismatch for {row['sample_id']}")
        module = importlib.import_module(f".experiments.{STAGES[stage]}", __package__)
        with torch.inference_mode():
            results = module.run(ctx, out)
        record.update(status="complete", results=results)
        print(results)
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}"[:1200])
        raise
    finally:
        record["seconds"] = round(time.monotonic() - start, 3)
        if model["device"].startswith("cuda") and torch.cuda.is_available():
            record.update(
                gpu=torch.cuda.get_device_name(model["device"]),
                peak_bytes=torch.cuda.max_memory_allocated(model["device"]),
            )
        save(manifest, state)


def main():
    parser = argparse.ArgumentParser(prog="ocr-mech")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in (
        "inspect-model",
        "prepare",
        "run",
        "report",
        "case",
        "print-study",
        "documents",
        "cross-task",
    ):
        p = sub.add_parser(action)
        p.add_argument("--config", required=True)
        if action == "cross-task":
            p.add_argument(
                "--mode",
                choices=["prepare", "behavior", "mechanism", "prior-scan", "l13-dissect", "report", "all"],
                default="all",
            )
        if action == "documents":
            p.add_argument(
                "--mode",
                choices=[
                    "plan",
                    "prepare",
                    "behavior",
                    "trace",
                    "patch",
                    "probe",
                    "replay",
                    "report",
                ],
                required=True,
            )
        if action == "print-study":
            p.add_argument("--mode", choices=["plan", "prepare", "run", "report"], default="run")
            p.add_argument("--shard-index", type=int, default=0)
            p.add_argument("--num-shards", type=int, default=1)
        if action == "case":
            p.add_argument("--case", required=True)
            p.add_argument("--prepare-only", action="store_true")
        if action == "run":
            p.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args()
    execute(
        args.action,
        load(args.config),
        getattr(args, "stage", None),
        getattr(args, "case", None),
        getattr(args, "prepare_only", False),
        getattr(args, "mode", "run"),
        getattr(args, "shard_index", 0),
        getattr(args, "num_shards", 1),
    )
