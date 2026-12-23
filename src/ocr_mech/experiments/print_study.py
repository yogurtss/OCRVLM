"""Independent, resumable OCR jobs. A shard owns all conditions of its poems."""

import json
import time
from pathlib import Path
from datetime import datetime, timezone

import torch
from PIL import Image

from ..config import adapter, digest, read, save
from ..data.print_study import design, render_study


def shard_rows(rows, index, count):
    if not 0 <= index < count <= len({row["poem"] for row in rows}):
        raise ValueError("Choose a valid zero-based shard and at most one worker per poem")
    return [row for row in rows if row["poem"] % count == index]


def verify_prediction(result, row, fingerprint, revision):
    if (
        result["sample_id"] != row["sample_id"]
        or result["sha256"] != row["sha256"]
        or result["design"] != fingerprint
        or result["revision"] != revision
    ):
        raise ValueError(f"Stale or mismatched prediction at {row['sample_id']}")


@torch.inference_mode()
def infer(root, cfg, rows, fingerprint, index, count):
    from ..cli import command, environment

    work = shard_rows(rows, index, count)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    a = adapter(cfg["model"])
    info = a.info()
    if not a.revision or not info["frozen"]:
        raise ValueError("A frozen model with a resolved revision is required")
    start = time.monotonic()
    log = root / "workers" / f"{count}_{index}.json"
    state = dict(
        status="running",
        started=datetime.now(timezone.utc).isoformat(),
        model=info,
        design=fingerprint,
        environment=environment(),
        git=command("git", "rev-parse", "HEAD"),
        assigned=len(work),
        generated=0,
        resumed=0,
    )
    save(log, state)
    try:
        for j, row in enumerate(work, 1):
            image_path = root / row["image"]
            if digest(image_path) != row["sha256"]:
                raise ValueError(f"Modified input {image_path}")
            file = root / "predictions" / (row["sample_id"] + ".json")
            if file.exists():
                verify_prediction(read(file), row, fingerprint, a.revision)
                state["resumed"] += 1
            else:
                with Image.open(image_path) as image:
                    inp = a.prepare(image.convert("RGB"), (0, 0, *image.size))
                output = a.generate(inp)
                save(
                    file,
                    dict(
                        sample_id=row["sample_id"],
                        sha256=row["sha256"],
                        design=fingerprint,
                        revision=a.revision,
                        output=output,
                        grid=inp.mapping.grid,
                    ),
                )
                state["generated"] += 1
            if j % 25 == 0 or j == len(work):
                save(log, state)
                print(f"print-study worker {index}: {j}/{len(work)}", flush=True)
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="failed", error=str(error)[:800])
        raise
    finally:
        state["seconds"] = round(time.monotonic() - start, 2)
        if str(a.device).startswith("cuda"):
            state["peak_bytes"] = torch.cuda.max_memory_allocated(a.device)
        save(log, state)


def run(cfg, mode, index=0, count=1):
    from ..report.print_study import report

    root = Path(cfg["output_root"])
    cfg["model"]["generation"]["max_new_tokens"] = cfg["print"]["max_new_tokens"]
    spec = root / "design.json"
    if mode == "plan":
        rows = list(design(cfg))
        print(
            f"{len(cfg['dataset']['items'])} poems, {len(rows)} images, "
            f"{sum(r['condition'] == 'swap' for r in rows)} swaps"
        )
        return
    if not spec.exists():
        if mode == "report" or (mode == "run" and count != 1):
            raise FileNotFoundError("Prepare once before starting workers or reporting")
        render_study(cfg, root)
    meta = read(spec)
    manifest = root / "manifest.jsonl"
    if meta["config"] != cfg or meta["manifest_sha256"] != digest(manifest):
        raise ValueError("Print configuration or manifest changed. Use a fresh output_root.")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    if len({r["sample_id"] for r in rows}) != len(rows) or len(rows) != meta["images"]:
        raise ValueError("Duplicate or missing input records")
    if mode == "prepare":
        print(f"Prepared {len(rows)} images under {root}")
        return
    if mode == "run":
        infer(root, cfg, rows, digest(spec), index, count)
        if count > 1:
            return
    report(root, cfg, rows, digest(spec))
