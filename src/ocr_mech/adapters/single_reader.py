"""Cache one *frozen* Paddle image forward per line, preserving native 3-D positions."""

import os
from pathlib import Path

import torch
from PIL import Image

from ..config import digest, read, save
from ..data.single_reader import locked_rows, pixel_hash
from .context_paddle import ContextPaddle


def open_reader(model_path=None, device="cuda:0"):
    path = model_path or os.environ["OCR_MODEL_PADDLE18"]
    return ContextPaddle(str(path), device=device)


@torch.no_grad()
def encode_image(ctx, row):
    with Image.open(row["image"]) as raw:
        image = raw.convert("RGB")
    if row.get("pixel_sha256") and row["pixel_sha256"] != pixel_hash(image):
        raise ValueError(f"Pixels changed at {row['sample_id']}")
    batch = ctx.prepare([image], row["task"])
    emb, pos = ctx.visual(batch)
    return dict(
        emb=emb[0].detach().cpu().contiguous(),
        pos=pos[:, 0].detach().cpu().contiguous(),
        visual=batch["input_ids"][0].eq(ctx.model.config.image_token_id).cpu(),
    )


def cache_prompts(ctx, data, dest, split, chunk=64):
    if split not in ("train", "validation"):
        raise ValueError("The development cache excludes test data")
    rows = locked_rows(data, split)
    model = Path(ctx.model.config.name_or_path)
    folder = dest / split
    path = folder / "config.json"
    spec = dict(
        model=str(model), manifest=digest(data / f"{split}.jsonl"), longest_edge=ctx.longest_edge,
        weights=digest(model / "model.safetensors"), chunk=chunk,
        tokenizer=digest(model / "tokenizer.json"),
    )
    if path.exists() and read(path) != spec:
        raise ValueError(f"Stale cache at {folder}")
    save(path, spec)
    for start in range(0, len(rows), chunk):
        dest_file = folder / f"{start:06d}.pt"
        if dest_file.exists():
            continue
        items = {}
        for r in rows[start : start + chunk]:
            items[r["sample_id"]] = encode_image(ctx, r)
        tmp = dest_file.with_suffix(".tmp")
        torch.save(items, tmp)
        tmp.replace(dest_file)
        if start % (chunk * 4) == 0:
            print(split, start + len(items), "of", len(rows), flush=True)


def read_prompts(data, dest, split, limit=None):
    rows = locked_rows(data, split)[:limit]
    folder = dest / split
    spec = read(folder / "config.json")
    if spec["manifest"] != digest(data / f"{split}.jsonl"):
        raise ValueError(f"Changed data for {split}")
    cache = {}
    for start in range(0, len(rows), spec["chunk"]):
        block = torch.load(folder / f"{start:06d}.pt", weights_only=True, map_location="cpu")
        for row in rows[start : start + spec["chunk"]]:
            k = row["sample_id"]
            cache[k] = block[k]
    return cache
