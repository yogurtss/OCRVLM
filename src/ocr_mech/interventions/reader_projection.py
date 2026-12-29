"""Finite-action calibration at the output of one frozen causal decoder."""

from __future__ import annotations

import torch


def compatible_actions(tokenizer, surface, gt, ids, choices, eos):
    """All one-token extensions that still spell a prefix of the actual transcription.

    Keep the *original* ID path for the conditioning history. Test the material
    added by an action. For incomplete byte or context-dependent token decodes,
    retain only the reference ID as a conservative fallback for this position.
    """
    if len(ids) + 1 != len(choices):
        raise ValueError("Each token boundary including EOS needs one candidate set")
    if tokenizer.decode(ids, skip_special_tokens=True) != gt:
        raise ValueError("Target must be reversibly encoded")
    out = []
    for step, (target, actions) in enumerate(zip([*ids, eos], choices, strict=True)):
        if target not in actions:
            raise ValueError("Missing reference extension")
        if target == eos:
            out.append([i == eos for i in actions])
            continue
        prefix = tokenizer.decode(ids[:step], skip_special_tokens=True)
        exact = gt.startswith(prefix) and "�" not in prefix
        offset = len(prefix)
        allowed = []
        for i in actions:
            if i == target:
                allowed.append(True)
                continue
            word = surface[i] if i < len(surface) else ""
            if not exact or not word or "�" in word or not gt.startswith(word, offset):
                allowed.append(False)
                continue
            emitted = tokenizer.decode([*ids[:step], i], skip_special_tokens=True)
            allowed.append(emitted == prefix + word)
        out.append(allowed)
    return out


def projected_target(scores, compatible):
    """KL projection of the unmodified next-token policy onto admissible actions."""
    if scores.shape != compatible.shape or not compatible.any(-1).all():
        raise ValueError("Every position needs a nonempty set of compatible actions")
    return scores.detach().float().masked_fill(~compatible, -torch.inf).softmax(-1)


def candidates(logits, k, targets=None):
    """Use the original top k. Always include the canonical action during training."""
    if not 1 < k < logits.shape[-1]:
        raise ValueError("Need at least two competing actions and space for a training target")
    ids = logits.topk(k + int(targets is not None), dim=-1).indices
    # Preserve the original greedy token even when several logits are tied.
    greedy = logits.argmax(-1)
    ids = torch.where(ids == greedy[:, None], ids[:, :1], ids)
    ids[:, 0] = greedy
    if targets is not None:
        absent = ~(ids == targets[:, None]).any(-1)
        ids[:, -1] = torch.where(absent, targets, ids[:, -1])
    return logits.gather(1, ids), ids


def choose(scores, ids, base_ids, delta, margin=0.0):
    """Only change a decision for a strict improvement after calibration."""
    adjusted = scores.float() + delta.float()
    current = adjusted.masked_fill(ids != base_ids[:, None], -torch.inf).amax(1)
    best, index = adjusted.max(-1)
    proposed = ids.gather(1, index[:, None]).squeeze(-1)
    return torch.where(best > current + margin, proposed, base_ids)
