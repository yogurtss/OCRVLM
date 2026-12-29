"""Next-token evidence for two competing sources at a fixed answer history."""

from __future__ import annotations

import torch

from ..data.margin_halves import VIEWS


def encode(context, prefix, text):
    """Keep the line encoding identical whether or not the preceding line is supplied."""
    previous = context.encode(prefix) if prefix else []
    tokens = context.encode(text)
    if (
        not tokens
        or context.tok.decode(tokens, skip_special_tokens=True) != text
        or context.tok.decode(previous + tokens, skip_special_tokens=True) != prefix + text
        or any(x in context.eos for x in previous + tokens)
    ):
        return dict(excluded="encoding")
    if len(tokens) < 6:
        return dict(excluded="short", size=len(tokens))
    return dict(prefix=previous, tokens=tokens)


def score(context, visual, previous, tokens):
    """Append the true prefix once per view. Query positions exclude prefix and EOS."""
    ids = previous + tokens
    inputs = context.extend(visual, [ids[:-1]])
    states = context.lm(**inputs, use_cache=False).last_hidden_state[:, -len(tokens):]
    if states.size(0) != len(VIEWS) or states.size(1) != len(tokens):
        raise ValueError("Wrong batch or number of predictions")
    # Project the vocabulary only on the queried positions, in small chunks.
    labels = torch.tensor(tokens, device=states.device).expand(states.size(0), -1)
    chosen, best = [], []
    for part, targets in zip(states.split(4, dim=1), labels.split(4, dim=1), strict=True):
        logits = context.head(part).float()
        outputs = logits.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        chosen.append(outputs - logits.logsumexp(-1))
        best.append(logits.argmax(-1))
    logp = torch.cat(chosen, dim=1)
    if not torch.isfinite(logp).all():
        raise ValueError("Invalid continuation probabilities")
    ids = torch.cat(best, dim=1)
    return {
        k: dict(logp=p, top=t)
        for k, p, t in zip(VIEWS, logp.tolist(), ids.tolist(), strict=True)
    }


@torch.inference_mode()
def measure(context, views, host, a, b, side):
    """Use each reference on every image, regardless of any free-generation result."""
    if side not in ("above", "below") or tuple(views) != VIEWS:
        raise ValueError("Expected the ordered set of crossed views on the same side")
    batch = context.prepare(list(views.values()), "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Inconsistent grid for identical image dimensions")
    visual = context.visual(batch)
    pos = visual[1]
    if pos.shape[-2] != len(VIEWS) or not torch.equal(pos, pos[..., :1, :].expand_as(pos)):
        raise ValueError("Different prompt coordinates")
    histories = {"ordered": host + "\n" if side == "below" else ""}
    if side == "below":
        histories["isolated"] = ""
    results = {}
    for name, prefix in histories.items():
        paths = {}
        for key, text in (("a", a), ("b", b)):
            record = encode(context, prefix, text)
            if "excluded" not in record:
                record["measures"] = score(context, visual, record["prefix"], record["tokens"])
            paths[key] = record
        results[name] = paths
    return dict(grid=grid[0].tolist(), histories=results)
