"""Reproducible, image-only reads for the classical OCR experiments."""

from __future__ import annotations

import json
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

from PIL import Image

from ..config import digest, read, save
from ..data.server import read_rows
from ..interventions import ink_views


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def files(paths):
    return {str(p): digest(p) for p in paths}


def mini(bench_root, split):
    """Keep the original index in the full mini for auditing other readers."""
    relative = f"mini_suite/mini_paddle_{split}.jsonl"
    locked = read("configs/datasets/word_regions.lock.json")["inputs"][relative]
    path = bench_root / relative
    if digest(path) != locked:
        raise ValueError(f"Changed manifest {path}")
    rows = read_rows(path)
    images = [[r["sample_id"], digest(bench_root / r["image"])] for r in rows]
    expected = {
        "lock": "6e9f92fcda19eeb5f926871d005c0c406f312bbebf03bdf382c1b2b1ecbc2477",
        "dev": "d0cdc47a1924d5961057906e2be69126b9828839c09ac53ca92742d07270d98d",
    }
    if fingerprint(images) != expected[split]:
        raise ValueError(f"Changed images for {split}")
    return [
        dict(r, index=i, path=bench_root / r["image"], sha256=images[i][1])
        for i, r in enumerate(rows)
        if r["task"] == "text" and r["granularity"] == "block"
    ]


def roster(root, bench_root, split):
    if split in ("lock", "dev"):
        return mini(bench_root, split)
    path = root / "pages" / f"{split}.jsonl"
    rows = read_rows(path)
    if not rows or any(r["split"] != split for r in rows):
        raise ValueError("Empty or mixed split")
    return [dict(r, path=path.parent / r["image"]) for r in rows]


def image_of(row):
    if digest(row["path"]) != row["sha256"]:
        raise ValueError(f"Changed input {row['path']}")
    with Image.open(row["path"]) as im:
        return im.convert("RGB")


def checkpoint(path, identity, generate=None):
    """Never silently reuse a prediction from another algorithm or data point."""
    if not path.exists():
        if generate is None:
            raise FileNotFoundError(path)
        result = generate()
        save(
            path,
            {"identity": identity, "result": result, "digest": fingerprint([identity, result])},
        )
        return result
    obj = read(path)
    if obj["identity"] != identity or obj["digest"] != fingerprint([identity, obj["result"]]):
        raise ValueError(f"Stale or damaged cache {path}")
    return obj["result"]


def record(folder, row, generate=None):
    identity = {"image": row["sha256"], "settings": digest(folder / "settings.json")}
    return checkpoint(folder / (row["sha256"] + ".json"), identity, generate)


def settings(folder, spec):
    path = folder / "settings.json"
    if path.exists():
        if read(path) != spec:
            raise ValueError(f"Use a separate output directory for a new protocol: {folder}")
    else:
        save(path, spec)


def model_spec(cfg, model, device):
    import torch
    import transformers

    from ..adapters import context_lines, context_paddle

    directory = Path(cfg["models"][model]["path"])
    with (directory / "model.safetensors").open("rb") as stream:
        weights = file_digest(stream, "sha256").hexdigest()
    sources = [context_lines.__file__, context_paddle.__file__]
    return {
        "model": model,
        "weights": weights,
        "assets": files(
            sorted(directory.glob("*.json"))
            + sorted((directory / "prompts").glob("*.txt"))
            + sorted(directory.glob("*.jinja"))
        ),
        "runtime": cfg["runtime"],
        "seed": cfg["seed"],
        "device": device,
        "adapters": files(sources),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }


def reader(cfg, model, device):
    import torch

    from ..adapters.context_lines import line_context

    torch.manual_seed(cfg["seed"])
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    ctx = line_context(cfg["models"][model], cfg["runtime"], device)
    if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
        raise RuntimeError("OCR weights must stay frozen")
    return ctx


def observe(ctx, image, limit):
    from torch import inference_mode

    start = perf_counter()
    with inference_mode():
        batch = ctx.prepare([image], "text")
        (result,) = ctx.greedy(batch, limit=limit)
    grid = batch["image_grid_thw"][0].tolist()
    return dict(**result, grid=grid, seconds=perf_counter() - start)


def collect(cfg, root, splits, model, device, views, *, subset="all"):
    spec = model_spec(cfg, model, device)
    code = files([__file__, ink_views.__file__])
    ctx = None
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    for split in splits:
        rows = roster(root, Path(cfg["bench_root"]), split)
        if subset != "all":
            rows = [r for r in rows if (r["source"] == "chaos_bench_block") == (subset == "chaos")]
        if not rows:
            raise ValueError("Empty selection")
        folders = {v: root / "reads" / model / v for v in views}
        for view, folder in folders.items():
            settings(folder, {"spec": spec, "code": code, "view": view})
        for i, row in enumerate(rows, 1):
            im = image_of(row)
            seen = {}
            for view, folder in folders.items():
                changed = ink_views.transform(im, view)
                pixels = (changed.size, sha256(changed.tobytes()).hexdigest())

                reuse = seen.get(pixels)

                def run(changed=changed, reuse=reuse):
                    nonlocal ctx
                    if reuse is not None:
                        return reuse
                    if ctx is None:
                        ctx = reader(cfg, model, device)
                    return observe(ctx, changed, limit)

                result = record(folder, row, run)
                seen[pixels] = result
            if i % 10 == 0 or i == len(rows):
                print(model, views, split, i, "/", len(rows), flush=True)
