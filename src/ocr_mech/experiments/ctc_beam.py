"""A small N-best control for the frozen line recognizer."""

import math
from collections import defaultdict

import torch

from ..adapters.ctc import path_log_probs
from ..interventions.partition import one_text_band
from ..interventions.span_fusion import score_paths


def prefixes(prob, beam=8):
    """Keep blank plus the top K labels per frame, and K collapsed histories.

    Scale all prefixes by the same factor per frame. Only the ordering is
    used for proposing strings. Later scoring sums all CTC paths afresh.
    """
    if beam < 1 or prob.ndim != 2 or prob.shape[1] < 2:
        raise ValueError("Expected a positive beam, blank and nonblank classes")
    values, ids = prob[:, 1:].topk(min(beam, prob.shape[1] - 1), dim=1)
    states = {(): (1.0, 0.0)}
    for blank, labels, probs in zip(
        prob[:, 0].tolist(), ids.tolist(), values.tolist(), strict=True
    ):
        nxt = defaultdict(lambda: [0.0, 0.0])
        for seq, (b, n) in states.items():
            nxt[seq][0] += (b + n) * blank
            for j, v in zip(labels, probs, strict=True):
                if not v:
                    continue
                t = j + 1
                repeat = bool(seq and seq[-1] == t)
                if repeat:
                    nxt[seq][1] += n * v
                nxt[(*seq, t)][1] += (b if repeat else b + n) * v
        rank = sorted((k for k in nxt if sum(nxt[k]) > 0), key=lambda k: (-sum(nxt[k]), k))[:beam]
        norm = sum(sum(nxt[k]) for k in rank)
        if not norm or not math.isfinite(norm):
            raise ValueError("Invalid frame probabilities")
        states = {k: (nxt[k][0] / norm, nxt[k][1] / norm) for k in rank}
    return states


@torch.inference_mode()
def candidates(context, ctc, image, base, greedy, limit):
    """Score the original, best-frame CTC and prefix alternatives on one image."""
    if not greedy or not one_text_band(image):
        return {}
    reading, prob = ctc.read(image)
    if reading != greedy:
        raise ValueError("Cached and replayed CTC predictions differ")
    choices = [base, reading, *("".join(ctc.chars[i] for i in h) for h in prefixes(prob))]
    texts = [s for s in dict.fromkeys(choices) if 0 < len(s) <= 144 and "�" not in s]
    c = path_log_probs(prob, ctc.alphabet, texts)
    paths = {}
    for s in texts:
        ids = context.encode(s)
        if (
            c[s] is not None
            and ids
            and len(ids) < limit
            and context.tok.decode(ids, skip_special_tokens=True) == s
        ):
            paths[s] = ids
    if base not in paths or len(paths) < 2:
        return {}
    ll = score_paths(context, image, list(paths.values()))
    return {s: dict(ctc=c[s], vlm=math.fsum(p)) for s, p in zip(paths, ll, strict=True)}
