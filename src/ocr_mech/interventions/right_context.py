"""Check the first character of a multi-character OCR token against its own image.

At a native word boundary, sum *next-token* probabilities by the first emitted
Han character. No token ID is replaced in the input prefix. This is a one-step
projection, not marginalization across all encodings of a string.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from PIL import ImageFilter

from .partition import eligible, glyph_width


class HanStarts:
    def __init__(self, tokenizer, device):
        backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        surface = backend.decode_batch(
            [[i] for i in range(len(tokenizer))], skip_special_tokens=True
        )
        # Only compare characters for which the tokenizer also has an atomic reading.
        chars = sorted({s for s in surface if re.fullmatch("[一-龥]", s)})
        self.characters = [""] + chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}
        self.words = {i: s for i, s in enumerate(surface) if re.fullmatch("[一-龥]{2,}", s)}
        self.first = torch.tensor(
            [self.index.get(s[:1], 0) for s in surface], dtype=torch.long, device=device
        )

    def mass(self, logits):
        if logits.ndim != 2 or logits.shape[1] < len(self.first):
            raise ValueError("Next-token distribution does not cover this vocabulary")
        # Keep the original softmax normalizer including punctuation, EOS and non-Han.
        p = logits.float().softmax(-1)
        by_first = p.new_zeros((len(p), len(self.characters)))
        by_first.scatter_add_(1, self.first.expand(len(p), -1), p[:, : len(self.first)])
        by_first[:, 0] = 0
        return by_first


def boundaries(image, text):
    """Fit adjacent cells using vertical ink minima and an elastic width template."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    ink = np.maximum(0, np.quantile(gray, 0.85) - gray).sum(0)
    k = max(1, round(image.width / len(text) * 0.04))
    ink = np.convolve(ink, np.ones(k) / k, "same")
    ink /= max(1, ink.max())
    widths = np.array(list(map(glyph_width, text)))
    step = image.width / widths.sum()
    path = {0: (0, [0])}
    for i, (width, center) in enumerate(zip(widths, np.cumsum(widths) * step, strict=True)):
        if i == len(text) - 1:
            ends = np.array([image.width])
        else:
            grid = np.round(center + step * np.arange(-1.5, 1.51, 0.04))
            ends = np.unique(np.clip(grid, 1, image.width - 1).astype(int))
        prev = np.array(list(path))
        lengths = (ends[:, None] - prev[None, :]) / step
        cost = np.array([v[0] for v in path.values()])[None, :] + 2.5 * (lengths - width) ** 2
        cost[lengths < max(0.20, 0.45 * width)] = np.inf
        best = cost.argmin(-1)
        price = (
            cost[np.arange(len(ends)), best]
            + 2.5 * ink[np.minimum(ends, len(ink) - 1)]
            + 0.07 * ((ends - center) / step) ** 2
        )
        path = {
            int(x): (v, path[prev[j]][1] + [int(x)])
            for x, j, v in zip(ends, best, price, strict=True)
            if np.isfinite(v)
        }
        if not path:
            return None
    return path[image.width][1]


def region_views(image, bounds, i):
    """Right blur, blank right suffix, current blur, equal-width displaced blur."""
    if not 0 < i < len(bounds) - 2:
        return
    l, m, r = bounds[i : i + 3]
    w = r - m
    if min(m - l, w) < 2 or l < w:
        return

    def blur(start, end):
        view = image.copy()
        box = (start, 0, end, image.height)
        view.paste(image.crop(box).filter(ImageFilter.GaussianBlur(0.17 * image.height)), box)
        return view

    prefix = image.copy()
    prefix.paste("white", (m, 0, image.width, image.height))
    return [blur(m, r), prefix, blur(l, m), blur(l - w, l)]


def choose(edits, mode="both"):
    """All modes operate on the same native candidate. Never score an annotation."""
    best = None
    confidence = 0.5
    for e in edits:
        right, end, current, left = e["prob"]
        old = e["old_prob"]
        if mode in ("both", "target", "displaced", "no_control"):
            score = min(right, end)
            if mode in ("both", "target") and current >= old[2]:
                continue
            if mode in ("both", "displaced") and left >= old[3]:
                continue
        elif mode == "right":
            score = right
        elif mode == "end":
            score = end
        elif mode == "wrong":
            score = min(current, left)
        else:
            raise ValueError(mode)
        if score > confidence:
            confidence = score
            best = e
    return best


def projected(context, vocab, images, ids, steps):
    visual = context.visual(context.prepare(images, "text"))
    inp = context.extend(visual, [ids[:-1]])
    hidden = context.lm(**inp, use_cache=False).last_hidden_state
    q = torch.as_tensor(steps, device=hidden.device) + visual[0].size(1) - 1
    if len(images) == 1:
        vectors = hidden[0, q]
    else:
        if len(steps) != len(images):
            raise ValueError("Expected one query per altered image")
        vectors = hidden[torch.arange(len(images), device=hidden.device), q]
    return vocab.mass(context.head(vectors))


def native_sites(tokenizer, vocab, ids, base):
    """Use the decoded prefix length, including for noncanonical greedy BPE paths."""
    sites = []
    for j, token in enumerate(ids):
        word = vocab.words.get(token)
        if not word or word[0] not in vocab.index:
            continue
        prefix = tokenizer.decode(ids[:j], skip_special_tokens=True)
        if prefix and base.startswith(prefix + word):
            sites.append((j, len(prefix)))
    return sites


@torch.inference_mode()
def review(context, image, cached, limit, *, min_prob=0.01, max_sites=4):
    base = cached["pred"]
    stats = dict(right_edits=[], right_sites=0, right_views=0)
    if not eligible(image, base) or cached["at_limit"]:
        return None, stats
    ids = cached.get("token_ids")
    if not ids or context.tok.decode(ids, skip_special_tokens=True) != base:
        return None, dict(stats, right_skip="encoding")
    if not hasattr(context, "han_starts"):
        context.han_starts = HanStarts(context.tok, context.device)
    vocab = context.han_starts
    sites = native_sites(context.tok, vocab, ids, base)
    if not sites:
        return None, stats
    scores = projected(context, vocab, [image], ids, [j for j, _ in sites])
    stats.update(right_sites=len(sites), right_views=1)
    scores[range(len(sites)), [vocab.index[base[i]] for _, i in sites]] = 0
    value, idx = scores.max(-1)
    pool = []
    for (j, i), p, z in zip(sites, value.tolist(), idx.tolist(), strict=True):
        ch = vocab.characters[z]
        # If the rival simply repeats the next visible glyph, an alignment lag
        # or a whole swap is also plausible. This branch cannot resolve either.
        if p < min_prob or not ch or ch == base[i + 1]:
            continue
        alt = base[:i] + ch + base[i + 1 :]
        out = context.encode(alt)
        if len(out) >= limit or context.tok.decode(out, skip_special_tokens=True) != alt:
            continue
        pool.append(dict(pos=i, step=j, pred=alt, n_tokens=len(out), rival=p))
    if not pool:
        return None, stats
    bounds = boundaries(image, base)
    if bounds is None:
        return None, dict(stats, right_skip="geometry")
    views = []
    for e in sorted(pool, key=lambda e: -e["rival"])[:max_sites]:
        i = e["pos"]
        altered = region_views(image, bounds, i)
        if not altered:
            continue
        views.extend(altered)
        stats["right_edits"].append(dict(e, cells=bounds[i : i + 3]))
    if views:
        edits = stats["right_edits"]
        steps = [e["step"] for e in edits for _ in range(4)]
        # Batch at most two sites, so a rare long image cannot multiply peak
        # vision memory by the entire number of sites.
        for t in range(0, len(views), 8):
            masses = projected(context, vocab, views[t : t + 8], ids, steps[t : t + 8])
            for offset in range(0, len(masses), 4):
                e = edits[(t + offset) // 4]
                i = e["pos"]
                cols = [vocab.index[s[i]] for s in (base, e["pred"])]
                old, new = masses[offset : offset + 4, cols].T.tolist()
                e.update(prob=new, old_prob=old)
        stats["right_views"] += len(views)
    return choose(stats["right_edits"]), stats
