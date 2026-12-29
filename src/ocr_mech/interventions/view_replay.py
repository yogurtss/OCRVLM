"""Training-free, local OCR edits under a fixed decoded prefix.

The only free-running sequence is the unmodified greedy read. A second sampling
of the same pixels suggests edits. Replay them through a shared continuation
on the original and two resampled images, with an explicit no-edit option.
"""

from __future__ import annotations

import math
import re
from copy import copy
from dataclasses import dataclass
from difflib import SequenceMatcher

import torch
from PIL import Image, ImageOps

from .bvce import _capture_prompt_embeddings
from .spatial_contrast import build_reference_grid


@dataclass(frozen=True)
class ReplayConfig:
    max_sites: int = 3
    horizon: int = 6
    margin: float = 1.0
    min_gain: float = 0.0
    scale: float = 1.55
    check_scale: float = 1.25
    span_rounds: int = 0

    def __post_init__(self):
        if self.max_sites < 1 or self.horizon < 1 or self.span_rounds < 0:
            raise ValueError("Invalid replay budget")
        if not all(math.isfinite(x) and x > 0 for x in (self.scale, self.check_scale)):
            raise ValueError("Invalid replay scales")
        if self.margin < 0 or self.min_gain < 0:
            raise ValueError("Replay thresholds must be nonnegative")


def refine_draft(view, draft, scores, special, limit, rounds):
    """Parallel greedy updates, always using the same input draft within a round.

    The original suffix is a proposal only. Never accept an unfinished read as a
    new whole sequence. Even an unfinished draft may suggest local alternatives.
    """
    eos = draft[-1]
    for step in range(1, rounds + 1):
        proposal = [int(s[2]) for s in scores]
        if eos in proposal:
            proposal = proposal[: proposal.index(eos)]
        if len(proposal) >= limit or any(t in special for t in proposal):
            return [], False, step
        proposal.append(eos)
        if proposal == draft:
            return draft[:-1], True, step
        draft = proposal
        if step < rounds:
            scores = view.score(draft, suggest=True)
    return draft[:-1], False, rounds


def changed_spans(base, proposal, gap=3):
    """Group nearby changes until a shared anchor of at least gap tokens."""
    spans = []
    for tag, i, j, u, v in SequenceMatcher(None, base, proposal, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if spans and i - spans[-1][1] < gap:
            i, _, u, _ = spans.pop()
        spans.append((i, j, u, v))
    return [(i, j, proposal[u:v]) for i, j, u, v in spans]


def resample(image, scale, shift, minimum, maximum):
    """Change the patch sampling grid without discarding any of the original crop."""
    w, h = image.size
    factor = min(math.sqrt(maximum / (w * h)), scale * max(1, math.sqrt(minimum / (w * h))))
    view = image.resize(
        (max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.LANCZOS
    )
    if shift:
        # A different origin and aspect ratio from the proposal view.
        return ImageOps.expand(view, (11, 7, 3, 5), fill="white")
    return view


def well_formed_table(text):
    """Require a rectangular OTSL grid with unambiguous rectangular merges."""
    rows = text.strip().split("<nl>")
    if rows.pop() or not rows:
        return False
    owner = {}
    width = None
    for i, line in enumerate(rows):
        tokens = re.split(r"<([felux])cel>", line)
        if tokens[0].strip() or len(tokens) == 1:
            return False
        n = len(tokens) // 2
        if width is not None and n != width:
            return False
        width = n
        for j, (tag, value) in enumerate(zip(tokens[1::2], tokens[2::2], strict=True)):
            if tag != "f" and value.strip():
                return False
            if tag in ("e", "f"):
                owner[i, j] = (i, j)
            elif tag == "l" and j and owner[i, j - 1][0] == i:
                owner[i, j] = owner[i, j - 1]
            elif tag == "u" and i and owner[i - 1, j][1] == j:
                owner[i, j] = owner[i - 1, j]
            elif tag == "x" and i and j and owner[i - 1, j] == owner[i, j - 1]:
                owner[i, j] = owner[i - 1, j]
            else:
                return False
    for (i, j), (r, c) in owner.items():
        if i > r and owner.get((r, j + 1)) == (r, c) and owner.get((i, j + 1)) != (r, c):
            return False
        if j > c and owner.get((i + 1, c)) == (r, c) and owner.get((i + 1, j)) != (r, c):
            return False
    return True


def safe_output(task, base, pred):
    if not pred.strip() or pred == base or "�" in pred:
        return False
    if task == "table":
        return well_formed_table(pred)
    if task == "formula":
        # Only change the contents, keeping the original delimiters and environments.
        anchors = r"\\(?:begin|end)\{[^}]+\}|\\.|[{}&$]"

        def structure(s):
            return [t for t in re.findall(anchors, s) if not re.match(r"\\[A-Za-z]$", t)]

        return structure(pred) == structure(base)
    return task == "text"


def alternatives(ids, pos, token):
    """Each hypothesis changes one site. The suffix starting at pos+1 is identical."""
    yield "replace", [token]
    yield "insert", [token, ids[pos]]
    if pos + 1 < len(ids) and ids[pos + 1] == token:
        yield "delete", []


def choose_edit(edits, mode, margin):
    """Use the same proposed sequences, log scores and no-edit option in every arm."""
    best = None
    for edit in edits:
        base, proposal, check = edit["gains"]
        if mode == "original":
            gain = base
        elif mode == "scale":
            gain = proposal
        elif mode == "mean":
            gain = (base + proposal + check) / 3
        elif mode == "agreement":
            if min(proposal, check) <= 0:
                continue
            gain = (base + proposal + check) / 3
        else:
            raise ValueError(mode)
        if gain > margin:
            best, margin = edit, gain
    return best


class Reading:
    """Reuse a single frozen visual prefill per view, projecting only needed logits."""

    def __init__(self, adapter, batch):
        self.lm = adapter.model.model.language_model
        self.head = adapter.model.get_output_embeddings()
        self.emb, self.pos = _capture_prompt_embeddings(adapter.model, self.lm, batch)
        if self.emb.size(0) != 1 or not batch["attention_mask"].all():
            raise ValueError("Replay requires one unpadded prompt")
        self.visual = (
            (batch["input_ids"][0] == adapter.model.config.image_token_id).nonzero().flatten()
        )
        _, h, w = batch["image_grid_thw"][0].tolist()
        self.grid = (h // adapter.merge, w // adapter.merge)

    def smoothed(self):
        """Same positions and non-image embeddings, with image detail attenuated."""
        other = copy(self)
        other.emb = self.emb.clone()
        other.emb[0, self.visual] = build_reference_grid(
            self.emb[0, self.visual], *self.grid, "2d_gaussian"
        )
        return other

    def score(self, tokens, start=0, suggest=False):
        ids = torch.tensor([tokens], device=self.emb.device, dtype=torch.long)
        emb = torch.cat([self.emb, self.lm.embed_tokens(ids[:, :-1])], dim=1)
        off = torch.arange(1, len(tokens), device=self.emb.device, dtype=self.pos.dtype)
        pos = torch.cat([self.pos, self.pos[..., -1:] + off], dim=-1)
        out = self.lm(
            inputs_embeds=emb,
            position_ids=pos,
            attention_mask=ids.new_ones(emb.shape[:2]),
            use_cache=False,
        )
        h = out.last_hidden_state[0, self.emb.shape[1] - 1 + start :]
        values = []
        for k in range(0, len(h), 128):
            logp = self.head(h[k : k + 128]).float().log_softmax(-1)
            labels = ids[0, start + k : start + k + len(logp)]
            ref = logp.gather(1, labels[:, None]).flatten()
            if suggest:
                peak, token = logp.max(-1)
                values.append(torch.stack((ref, peak - ref, token.float()), dim=1))
            else:
                values.append(ref)
        return torch.cat(values).tolist()


@torch.inference_mode()
def replay(adapter, image, task, cached, limit, cfg):
    """Use image, task prompt and baseline only. No labels, boxes, source or tier."""
    base = cached["pred"]
    ids = cached.get("token_ids")
    if ids is None:
        raise ValueError("Replay needs original Paddle token IDs. Use a fresh baseline directory.")
    stats = dict(triggers=0, sites=0, edits=[], views=0, replay_calls=0)
    if not ids or cached["at_limit"]:
        return base, len(ids), stats
    tok = adapter.tok
    eos = tok.eos_token_id
    special = set(tok.all_special_ids)
    sizes = adapter.kwargs["processor_kwargs"]["images_kwargs"]["size"]

    def reading(im):
        batch = adapter.prepare(im, {"task": task, "sample_id": "replay"})
        stats["views"] += 1
        return Reading(adapter, batch)

    def view(scale, shift):
        return reading(resample(image, scale, shift, sizes["shortest_edge"], sizes["longest_edge"]))

    proposal = view(cfg.scale, False)
    draft = ids + [eos]
    scores = proposal.score(draft, suggest=True)
    stats["replay_calls"] = 1
    sites = sorted(
        (
            (gain, i, int(t))
            for i, (_, gain, t) in enumerate(scores[:-1])
            if gain > cfg.min_gain and int(t) not in special and ids[i] not in special
        ),
        reverse=True,
    )[: cfg.max_sites]
    if cfg.span_rounds:
        other, stable, calls = refine_draft(
            proposal, draft, scores, special, limit, cfg.span_rounds
        )
        stats.update(stable=stable, replay_calls=calls)
        spans = changed_spans(ids, other) if other else []
        proposals = [(i, j, "span", repl) for i, j, repl in spans if max(j - i, len(repl)) <= 24]
        proposals.sort(key=lambda item: scores[item[0]][1], reverse=True)
        proposals = proposals[: cfg.max_sites]
        sites = proposals
    else:
        proposals = [
            (i, i + 1, op, repl)
            for _, i, tok_id in sites
            for op, repl in alternatives(ids, i, tok_id)
        ]
    stats["sites"] = len(sites)
    branches = []
    for i, j, op, replacement in proposals:
        new = ids[:i] + replacement + ids[j:]
        if len(new) >= limit:
            continue
        pred = adapter.processor.decode(new, skip_special_tokens=True)
        if safe_output(task, base, pred):
            branches.append((i, j, op, replacement, pred, len(new)))
    if not branches:
        return base, len(ids), stats
    original, check = reading(image), view(cfg.check_scale, True)
    views = [original, proposal, check]
    refs = [original.score(draft), [s[0] for s in scores], check.score(draft)]
    for i, j, op, replacement, pred, n in branches:
        end = min(j + cfg.horizon, len(draft))
        changed = draft[:i] + replacement + draft[j:end]
        gains = [
            sum(v.score(changed, start=i)) - sum(ref[i:end])
            for v, ref in zip(views, refs, strict=True)
        ]
        stats["edits"].append(dict(pos=i, op=op, gains=gains, pred=pred, n_tokens=n))
    stats["replay_calls"] += 2 + len(views) * len(branches)
    chosen = choose_edit(stats["edits"], "agreement", cfg.margin)
    if chosen is None:
        return base, len(ids), stats
    stats["triggers"] = 1
    return chosen["pred"], chosen["n_tokens"], stats


def detail_accept(gains, discount, margin):
    """Require support on both grids. A low-pass branch is not a pure language prior."""
    return min(full - discount * low for full, low in gains) > margin


@torch.inference_mode()
def detail_replay(
    adapter, image, task, cached, candidate, limit, *, discount, margin, horizon, check_scale
):
    """Check the existing BVCE-C3E output only where it differs from the single-stream read."""
    base = cached["pred"]
    pred = candidate["pred"]
    stats = {"triggers": 0, "views": 0, "gains": [], "replay_calls": 0}

    def fallback(reason):
        return base, cached["n_tokens"], dict(stats, reason=reason)

    if base == pred:
        return fallback("unchanged")
    if cached["at_limit"] or candidate["at_limit"]:
        return fallback("budget")
    if not safe_output(task, base, pred):
        return fallback("syntax")
    if task == "table" and well_formed_table(base) and pred.count("<nl>") != base.count("<nl>"):
        return fallback("row_count")

    # Symmetric re-encoding avoids comparing raw generated IDs to retokenized text.
    tok = adapter.tok
    a, b = (tok.encode(s, add_special_tokens=False) for s in (base, pred))
    if (
        len(a) >= limit
        or len(b) >= limit
        or a == b
        or tok.decode(a, skip_special_tokens=True) != base
        or tok.decode(b, skip_special_tokens=True) != pred
    ):
        return fallback("tokenization")
    lo = 0
    while lo < min(len(a), len(b)) and a[lo] == b[lo]:
        lo += 1
    common = 0
    while common < min(len(a), len(b)) - lo and a[-1 - common] == b[-1 - common]:
        common += 1
    # Compare whole divergent interval plus matching continuation, including EOS if reached.
    left, right = [(seq + [tok.eos_token_id])[: len(seq) - common + horizon] for seq in (a, b)]
    sizes = adapter.kwargs["processor_kwargs"]["images_kwargs"]["size"]
    shifted = resample(image, check_scale, True, sizes["shortest_edge"], sizes["longest_edge"])
    for im in (image, shifted):
        view = Reading(adapter, adapter.prepare(im, {"task": task, "sample_id": "replay"}))
        stats["views"] += 1
        stats["gains"].append(
            [sum(v.score(right, lo)) - sum(v.score(left, lo)) for v in (view, view.smoothed())]
        )
        stats["replay_calls"] += 4
    if not detail_accept(stats["gains"], discount, margin):
        return fallback("evidence")
    return pred, candidate["n_tokens"], dict(stats, triggers=1, reason="accepted")
