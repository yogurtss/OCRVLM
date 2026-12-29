"""Study image interference with a fixed-frequency negative control.

Only triggered images pay for the four-view replay. It never takes a full
second transcription as output. Direct re-decoding is an ablation.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq
from scipy.ndimage import gaussian_filter, uniform_filter

from .factorial import packed_scores, run_pass
from .guarded import content_edit
from .view_replay import Reading, safe_output


def carriers(image):
    """Find up to two dominant diagonal frequency bands in background pixels."""
    w, h = image.size
    x, y = max(0, (w - 576) // 2), max(0, (h - 440) // 2)
    patch = image.crop((x, y, min(w, x + 576), min(h, y + 440)))
    gray = np.asarray(patch.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if min(w, h) < 25:
        return []
    low = gaussian_filter(gray, 6.0)
    threshold = max(90, np.percentile(low, 82) - 16)
    b = gaussian_filter(gray, 1.35)
    mask = (low >= threshold) & (b >= threshold - 15)
    if mask.mean() < 0.08:
        return []
    high = (gray - b) * mask
    ft = rfft2(high, norm="ortho")
    power = ft.real**2 + ft.imag**2
    den = power.sum()
    if den < 1:
        return []
    u, v = fftfreq(h)[:, None], rfftfreq(w)[None, :]
    valid = (u * u + v * v > 0.21**2) & (abs(u) > 0.08) & (v > 0.08) & (abs(u) < 0.46) & (v < 0.46)
    # estimate energy in fixed-size bands, not a fixed number of bins
    size = tuple(2 * max(1, round(0.035 * a)) + 1 for a in (h, w))
    weighted = uniform_filter(power, size=size, mode="constant") * (size[0] * size[1]) * valid
    out = []
    for _ in range(2):
        i, j = np.unravel_index(np.argmax(weighted), weighted.shape)
        rms = (weighted[i, j] / mask.sum()) ** 0.5
        frac = weighted[i, j] / den
        if rms < 4 or frac < 0.095:
            break
        a, b = u[i, 0], v[0, j]
        out.append([float(t) for t in [a, b, rms, frac]])
        weighted[(u - a) ** 2 + (v - b) ** 2 < 0.13**2] = 0
    return out


def clean(image, peaks, mode="notch"):
    """De-emphasize detected frequency bands or displace the same filter radially."""
    if mode not in {"gray", "blur", "notch", "decoy"}:
        raise ValueError(mode)
    w, h = image.size
    if not peaks:
        return image
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if mode == "blur":
        return Image.fromarray(gaussian_filter(arr, (0.9, 0.9, 0)).round().astype("uint8"))
    if mode == "gray":
        return image.convert("L").convert("RGB")
    u, v = fftfreq(h)[:, None], rfftfreq(w)[None, :]
    filt = np.ones((h, len(v[0])), np.float32)
    for a, b, *_ in peaks:
        if mode == "decoy":
            # radial translation, same support size and strength
            scale = (np.hypot(a, b) + (0.15 if np.hypot(a, b) < 0.4 else -0.15)) / np.hypot(a, b)
            a, b = a * scale, b * scale
        for x, y in [(a, b), (-a, -b)]:
            d2 = (np.mod(u - x + 0.5, 1) - 0.5) ** 2 + (np.mod(v - y + 0.5, 1) - 0.5) ** 2
            filt *= 1 - np.exp(-0.5 * (d2 / 0.045**2) ** 2)
    filt[0, 0] = 1.0

    def filter_channel(layer):
        return irfft2(rfft2(layer) * filt, s=layer.shape)

    out = np.stack([filter_channel(z) for z in arr.transpose(2, 0, 1)], axis=-1)
    return Image.fromarray(np.clip(out.round(), 0, 255).astype("uint8"))


def scan_views(head, hidden, draft):
    """Collect proposals from either restored view with four matched log probabilities."""
    orig = []
    rows = []
    for k in range(0, len(draft), 48):
        token = draft[k : min(k + 48, len(draft))]
        lp = head(hidden[:, k : k + len(token)]).float().log_softmax(-1)
        y = lp.gather(2, token[None, :, None].expand(4, -1, 1)).squeeze(-1)
        orig.append(y)
        peaks = lp.argmax(-1)
        for a in (1, 2):
            mask = peaks[a] != token
            if a == 2:
                mask &= peaks[1] != peaks[2]
            ix = mask.nonzero().flatten()
            if not len(ix):
                continue
            sel = peaks[a, ix]
            vals = lp[:, ix, sel]
            data = torch.cat([ix[None] + k, sel[None], vals, vals - y[:, ix]], 0).T.tolist()
            rows.extend([r for r in data if r[0] < len(draft) - 1])
    return torch.cat(orig, dim=1), rows


@torch.inference_mode()
def replay(adapter, image, task, base, ids, peaks, horizon=6, budget=12):
    """Score native token substitutions with a fixed suffix in all conditions."""
    all_views = [image] + [clean(image, peaks, m) for m in ("notch", "blur", "decoy")]
    vs = [
        Reading(adapter, adapter.prepare(im, {"task": task, "sample_id": "base"}))
        for im in all_views
    ]
    view = vs[0]
    if not all(torch.equal(view.pos, v.pos) for v in vs[1:]):
        raise ValueError("The pixel views must have identical multimodal coordinates")
    device = view.emb.device
    draft = torch.tensor(ids + [adapter.tok.eos_token_id], device=device)
    prompt = torch.cat([v.emb for v in vs])
    suffix = view.lm.embed_tokens(draft[:-1])[None].expand(4, -1, -1)
    inputs = torch.cat([prompt, suffix], dim=1)
    offsets = torch.arange(inputs.shape[1], device=device)
    pos = torch.cat(
        (view.pos, view.pos[..., -1:] + torch.arange(1, len(ids) + 1, device=device)), dim=-1
    )
    out = run_pass(view, inputs, torch.cat([pos] * 4, dim=-2), offsets, len(ids), None)
    ref, rows = scan_views(view.head, out.last_hidden_state[:, prompt.size(1) - 1 :], draft)
    assert ref.shape[1] == len(draft)
    branches = []
    seen = set()
    special = set(adapter.tok.all_special_ids)
    for row in sorted(rows, key=lambda r: min(r[7], r[8]), reverse=True):
        p, t = int(row[0]), int(row[1])
        if t in special or ids[p] in special:
            continue
        changed = ids[:p] + [t] + ids[p + 1 :]
        pred = adapter.processor.decode(changed, skip_special_tokens=True)
        if (
            pred in seen
            or len(pred) != len(base)
            or not safe_output(task, base, pred)
            or not content_edit(base, pred, task)
        ):
            continue
        if sum(c != d for c, d in zip(base, pred, strict=True)) != 1:
            continue
        seen.add(pred)
        end = min(len(draft), p + 1 + horizon)
        tail = [t] + draft[p + 1 : end].tolist()
        branches.append((p, t, end, tail, pred, row))
        if len(branches) >= budget:
            break
    values = packed_scores(view, out.past_key_values, branches, len(ids), None)
    result = []
    for j, (p, t, end, _, pred, row) in enumerate(branches):
        start = values.new_tensor(row[2:6])
        effects = (start + values[:, j] - ref[:, p:end].sum(1)).tolist()
        c = next(i for i, (a, b) in enumerate(zip(base, pred, strict=True)) if a != b)
        result.append(
            dict(i=p, idx=c, token=t, ch=pred[c], old=base[c], first=row[6:], effects=effects)
        )
    return result


def score(e, mode):
    o, f, g, d = e["effects"]
    if mode == "both":
        return min(f, g)
    if mode == "blur":
        return g
    if mode == "filtered":
        return f
    if mode == "displaced":
        return d
    if mode == "first":
        o, f, g, d = e["first"]
    elif mode != "joint":
        raise ValueError(mode)
    return min(f, g) if max(o, d) <= 0 else -float("inf")


def decide(base, edits, mode="joint", margin=0.5, budget=3, horizon=6):
    """Accept only separated edits to avoid counting a changed right anchor twice."""
    changed = list(base)
    chosen = []
    for e in sorted(edits, key=lambda x: score(x, mode), reverse=True):
        if score(e, mode) <= margin:
            continue
        if any(abs(e["i"] - q["i"]) <= horizon for q in chosen):
            continue
        changed[e["idx"]] = e["ch"]
        chosen.append(e)
        if len(chosen) >= budget:
            break
    return "".join(changed), chosen


@torch.inference_mode()
def spectrum_replay(
    adapter, image, task, cached, limit, *, horizon=6, max_sites=12, margin=0.5, max_edits=3
):
    base = cached["pred"]
    stats = dict(triggers=0, peaks=[], edits=[])
    ids = cached.get("token_ids")
    if not base or cached["at_limit"] or task not in ("text", "table", "formula"):
        return base, cached["n_tokens"], stats
    peaks = carriers(image)
    if not peaks:
        return base, cached["n_tokens"], stats
    if not ids or adapter.processor.decode(ids, skip_special_tokens=True) != base:
        raise ValueError("Use a fresh baseline with the original generation IDs")
    edits = replay(adapter, image, task, base, ids, peaks, horizon, max_sites)
    stats.update(peaks=peaks, edits=edits)
    pred, chosen = decide(base, edits, margin=margin, budget=max_edits, horizon=horizon)
    if chosen:
        tokens = ids.copy()
        for edit in chosen:
            tokens[edit["i"]] = edit["token"]
        if (
            len(tokens) >= limit
            or adapter.processor.decode(tokens, skip_special_tokens=True) != pred
        ):
            return base, cached["n_tokens"], dict(stats, reason="tokenization")
    return pred, len(ids), dict(stats, triggers=len(chosen))
