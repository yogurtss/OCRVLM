"""Compare complete native token paths of two image-proposed words under the same history."""

from __future__ import annotations

import numpy as np
import torch


def enc(ctx, text):
    ids = ctx.encode(text)
    restored = ctx.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return ids if restored == text else None


def branches(ctx, history, old, new, tail, limit):
    """Stop at a common word boundary. Include the first shared next token or EOS.

    In particular a two-token rival is never compared to the *first* piece of the
    original spelling. Positions are obtained by re-encoding the full current draft.
    """
    result = []
    for word in (old, new):
        prefix = enc(ctx, history + word)
        whole = enc(ctx, history + word + tail)
        if not prefix or not whole or len(whole) >= limit or whole[: len(prefix)] != prefix:
            return None
        if tail and len(whole) == len(prefix):
            return None
        result.append([*prefix, whole[len(prefix)] if tail else ctx.tok.eos_token_id])
    a, b = result
    if a[-1] != b[-1] or a == b:
        return None
    start = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if start is None:
        return None
    return a, b, start


def control_box(image, box):
    """Among disjoint rectangles of the same size choose the closest total ink."""
    left, top, right, bottom = box
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Invalid word coordinates")
    w, h = right - left, bottom - top
    if 2 * h > image.height and 2 * w > image.width:
        return None
    # Search on a half-word grid. Always include the two page edges.
    xs = np.unique(np.r_[np.arange(0, image.width - w + 1, max(1, w // 2)), image.width - w])
    ys = np.unique(np.r_[np.arange(0, image.height - h + 1, max(1, h // 2)), image.height - h])
    ink = 255 - np.asarray(image.convert("L"), dtype=np.int64)
    area = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def mass(x, y):
        return area[y + h, x + w] - area[y, x + w] - area[y + h, x] + area[y, x]

    x, y = np.meshgrid(xs, ys)
    valid = (x + w <= left) | (x >= right) | (y + h <= top) | (y >= bottom)
    if not valid.any():
        return None
    x, y = x[valid], y[valid]
    i = int(np.argmin(abs(mass(x, y) - mass(left, top))))
    a, b = int(x[i]), int(y[i])
    return [a, b, a + w, b + h]


def views(image, box):
    image = image.convert("RGB")
    away = control_box(image, box)
    if away is None:
        return None
    out = [image]
    for place in [box, away]:
        altered = image.copy()
        altered.paste((255, 255, 255), tuple(place))
        out.append(altered)
    return out, away


def paired_scores(ctx, prompt, old, new, i):
    """Equal shapes for the two forward passes, excluding right padding from both sums."""
    if i < 0 or i >= min(len(old), len(new)) or old[:i] != new[:i] or old[i] == new[i]:
        raise ValueError("Not the first divergent token")
    size = max(len(old), len(new))
    paths = [seq + [ctx.tok.eos_token_id] * (size - len(seq)) for seq in (old, new)]
    inp = ctx.extend(prompt, [seq[:-1] for seq in paths])
    hidden = ctx.lm(**inp, use_cache=False).last_hidden_state[:, i - size :]
    logits = ctx.head(hidden).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid branch logits")
    left, right = logits.chunk(2)
    drift = (left[:, 0] - right[:, 0]).abs().max().item()
    if drift > 0.04:
        raise ValueError(f"Shared-prefix logit drift {drift}")
    sums = []
    for seq, outputs in zip((old, new), (left, right), strict=True):
        indices = torch.tensor(seq[i:], device=outputs.device).expand(len(outputs), -1)
        scores = outputs[:, : indices.shape[1]].log_softmax(-1)
        sums.append(scores.gather(2, indices[..., None]).sum((1, 2)))
    return *sums, left[:, 0], drift


@torch.inference_mode()
def compare(ctx, image, history, edit, tail, limit):
    """Replay the exact same two paths on the native, word-blanked and distant views."""
    seqs = branches(ctx, history, edit["old"], edit["new"], tail, limit)
    if seqs is None:
        return {"skipped": "boundary"}
    controls = views(image, edit["box"])
    if not controls:
        return {"skipped": "outside"}
    images, away = controls
    batch = ctx.prepare(images, "text")
    grid = batch["image_grid_thw"]
    if not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Mismatched visual grids")
    prompt = ctx.visual(batch)
    old, new, i = seqs
    a, b, first, drift = paired_scores(ctx, prompt, old, new, i)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Nonfinite branch scores")
    if first.shape[0] != 3:
        raise ValueError("Incorrect batch for word comparison")
    gap = (b - a).tolist()
    # At the shared query the model has not yet seen either path.
    ranks = [(first[0] > first[0, token]).sum().item() + 1 for token in (old[i], new[i])]
    return {
        "index": i,
        "lengths": [len(old) - 1 - i, len(new) - 1 - i],
        "logp_old": a.tolist(),
        "logp_new": b.tolist(),
        "ranks": ranks,
        "native": gap[0],
        "blank": gap[1],
        "away": gap[2],
        "control_box": away,
        "grid": grid[0].tolist(),
        "query_drift": drift,
    }
