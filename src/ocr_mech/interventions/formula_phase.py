"""Check formula stability over translations of the same raster within the patch grid."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ..metrics.behavior import distance
from .document_evidence import valid_proposal
from .view_replay import Reading

PLACES = ("center", "up", "down", "left", "right")


def translated_views(image, width, height, patch):
    """Resample only once. Use the same border colour and canvas size for all translations."""
    if min(width, height, patch) < 2 or width % patch or height % patch:
        raise ValueError("Invalid grid dimensions")
    raster = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
    a = np.asarray(raster)
    border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
    color = tuple(map(int, np.median(border, axis=0)))
    s = (patch + 1) // 2
    result = []
    for dx, dy in ((0, 0), (0, -s), (0, s), (-s, 0), (s, 0)):
        canvas = Image.new("RGB", (width + 2 * patch, height + 2 * patch), color)
        canvas.paste(raster, (patch + dx, patch + dy))
        result.append(canvas)
    return result


def pool(logits):
    """Arithmetically pool normalized probabilities, keeping the full vocabulary."""
    return logits.float().softmax(-1).mean(0).argmax()


def generate(reads, eos, limit):
    """Decode the pooled history and the individual greedy controls in parallel."""
    first = reads[0]
    if not all(torch.equal(x.pos, first.pos) and x.grid == first.grid for x in reads):
        raise ValueError("Different position IDs or grids")
    n = len(reads)
    emb = torch.cat([r.emb for r in reads], dim=0).repeat(2, 1, 1)
    pos = torch.cat([r.pos for r in reads] * 2, dim=1)
    mask = torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device)
    tokens = [[] for _ in range(n + 1)]
    done = [False] * (n + 1)
    cache = None
    for _ in range(limit):
        out = first.lm(
            inputs_embeds=emb,
            position_ids=pos,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
        )
        logits = first.head(out.last_hidden_state[:, -1])
        projected = pool(logits[:n])
        row = torch.cat([projected.view(1), logits[n:].argmax(-1)])
        for j, idx in enumerate(row.tolist()):
            if idx in eos:
                done[j] = True
            elif not done[j]:
                tokens[j].append(idx)
        if all(done):
            break
        ids = torch.cat([projected.expand(n), row[1:]])
        emb = first.lm.embed_tokens(ids.unsqueeze(1))
        pos = pos[..., -1:] + 1
        mask = F.pad(mask, (0, 1), value=1)
        cache = out.past_key_values
    return tokens


def medoid(texts):
    scores = [sum(distance(text, other) for other in texts) for text in texts]
    return texts[scores.index(min(scores))]


def summarize(base, info):
    """Evaluate each policy on the exact same free reads, without access to labels."""
    if info.get("skipped"):
        return {k: base for k in ("pooled", "medoid", "majority", *PLACES)}
    views = info["views"]
    if set(views) != {"pooled", *PLACES}:
        raise ValueError("Incomplete translation set")

    def guarded(key):
        text = views[key]["pred"]
        if views[key]["truncated"] or not valid_proposal("formula", base, text):
            return base
        return text

    choices = {k: guarded(k) for k in ("pooled", *PLACES)}
    independent = [choices[p] for p in PLACES]
    choices["medoid"] = medoid(independent)
    guess = choices["pooled"]
    choices["majority"] = guess if independent.count(guess) >= 3 else base
    return choices


@torch.inference_mode()
def phase_read(adapter, image, task, cached, limit, eos, area):
    if task != "formula":
        raise ValueError("Grid translation study requires a formula-only suite")
    record = {"task": task}
    batch = adapter.prepare(image, record)
    t, h, w = batch["image_grid_thw"][0].tolist()
    patch = adapter.processor.image_processor.patch_size
    if t != 1 or adapter.merge != 2:
        raise ValueError("Expected a single frame with 2x2 patch merging")
    base = cached["pred"]
    if (w + 2) * (h + 2) * patch**2 > area:
        return base, cached["n_tokens"], dict(triggers=0, phase=dict(skipped="area"))
    variants = translated_views(image, w * patch, h * patch, patch)
    reads = []
    first_ids = None
    for im in variants:
        inputs = adapter.prepare(im, record)
        if inputs["image_grid_thw"][0].tolist() != [1, h + 2, w + 2]:
            raise ValueError("The processor changed the canvas size")
        if first_ids is not None and not torch.equal(inputs["input_ids"], first_ids):
            raise ValueError("Different multimodal template")
        first_ids = inputs["input_ids"]
        reads.append(Reading(adapter, inputs))
    paths = generate(reads, eos, limit)
    obs = {
        name: dict(
            pred=adapter.tok.decode(ids, skip_special_tokens=True),
            truncated=len(ids) == limit,
            n_tokens=len(ids),
        )
        for name, ids in zip(("pooled", *PLACES), paths, strict=True)
    }
    info = dict(patch=patch, grid=[h + 2, w + 2], views=obs)
    guess = summarize(base, info)["pooled"]
    size = cached["n_tokens"] if guess == base else obs["pooled"]["n_tokens"]
    return guess, size, dict(triggers=int(guess != base), phase=info)
