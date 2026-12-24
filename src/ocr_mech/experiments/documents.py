"""File-backed, single-writer stages for the document experiments."""

from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
from hashlib import sha256

import torch
from PIL import Image

from ..config import adapter, read, save, digest
from ..data.documents import prepare, rows
from ..metrics.documents import score_document


def implementation():
    package = Path(__file__).resolve().parents[1]
    files = sorted(package.rglob("*.py"))
    return sha256(
        "".join(str(f.relative_to(package)) + digest(f) for f in files).encode()
    ).hexdigest()


def load_image(root, row):
    file = root / row["image"]
    if digest(file) != row["sha256"]:
        raise ValueError(f"Image changed: {file}")
    with Image.open(file) as img:
        return img.convert("RGB")


def baseline(root, records, a):
    for k, row in enumerate(records, 1):
        path = root / "predictions" / (row["sample_id"] + ".json")
        img = load_image(root, row)
        if path.exists():
            continue
        p = a.prepare(img, (0, 0, *img.size))
        output = a.generate(p)
        save(
            path,
            dict(
                sample_id=row["sample_id"],
                sha256=row["sha256"],
                revision=a.revision,
                raw=output,
                grid=p.mapping.grid,
                tokens=p.meta["generated_ids"],
                truncated=p.meta["truncated"],
                **score_document(row, output),
            ),
        )
        print(k, len(records), row["sample_id"], output[:50], flush=True)


def predictions(root, records, revision):
    results = {}
    for row in records:
        key = row["sample_id"]
        item = read(root / "predictions" / (key + ".json"))
        if (item["revision"], item["sha256"], item["sample_id"]) != (revision, row["sha256"], key):
            raise ValueError(f"Stale prediction for {key}")
        results[key] = item
    return results


@torch.inference_mode()
def run(cfg, mode):
    from ..cli import command, environment
    from ..report.documents import report

    opt = cfg["study"]
    cfg["model"]["generation"]["max_new_tokens"] = opt["max_new_tokens"]
    root = Path(cfg["output_root"])
    path = root / "design.json"
    if mode == "plan":
        counts = Counter((r["experiment"], r["style"]) for r in rows(cfg))
        print(sum(counts.values()), dict(counts))
        return
    if not path.exists():
        if mode != "prepare":
            raise ValueError("Run prepare first")
        records, font = prepare(root, cfg)
        save(root / "manifest.json", records)
        save(
            path,
            dict(
                config=cfg,
                font_sha256=font,
                manifest=digest(root / "manifest.json"),
                git=command("git", "rev-parse", "HEAD"),
            ),
        )
    state = read(path)
    if cfg != state["config"] or digest(root / "manifest.json") != state["manifest"]:
        raise ValueError("Inputs changed. Use a new output_root.")
    records = read(root / "manifest.json")
    if mode == "prepare":
        print(root, len(records))
        return
    if mode == "report":
        return report(root, records, predictions(root, records, state["revision"]))
    source = implementation()
    file = root / f"{mode}.json"
    if mode != "behavior":
        behavior = read(root / "behavior.json")
        if behavior["status"] != "complete":
            raise ValueError("Complete behavior before tracing")
    if file.exists() and read(file).get("implementation", source) != source:
        raise ValueError("Stage implementation changed. Choose a new output_root.")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    a = adapter(cfg["model"])
    if not a.revision or not a.info()["frozen"] or state.get("revision", a.revision) != a.revision:
        raise ValueError("Expected identical frozen model")
    state["revision"] = a.revision
    save(path, state)
    log = dict(
        implementation=source,
        git=command("git", "rev-parse", "HEAD"),
        environment=environment(),
        started=datetime.now(timezone.utc).isoformat(),
        status="running",
        revision=a.revision,
    )
    save(file, log)
    try:
        if mode == "behavior":
            baseline(root, records, a)
            report(root, records, predictions(root, records, a.revision))
        else:
            from .document_trace import analyze

            preds = predictions(root, records, a.revision)
            if mode == "replay":
                from .document_replay import replay

                replay(root, records, preds, a, cfg)
            else:
                analyze(root, records, preds, a, cfg, mode)
        log.update(status="complete")
    except BaseException as e:
        log.update(status="failed", error=str(e)[:500])
        raise
    finally:
        log.update(finished=datetime.now(timezone.utc).isoformat())
        save(file, log)
