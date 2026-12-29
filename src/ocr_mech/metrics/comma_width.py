"""Diagnostic for label conventions. The uncoded marks of the source remain unchanged."""

from __future__ import annotations

import re
import unicodedata

import numpy as np

_PAIR = re.compile(r"(?<=[\u3400-\u9fff])[,，]|[,，](?=[\u3400-\u9fff])")


def comma_width(text, convention):
    if convention not in {-1, 0, 1}:
        raise ValueError("Unknown convention")
    if not convention:
        return text
    formatted = _PAIR.sub("," if convention == 1 else "，", text)
    if unicodedata.normalize("NFKC", formatted) != unicodedata.normalize("NFKC", text):
        raise ValueError("Comma width changed normalized content")
    return formatted


def vote(text):
    difference = text.count(",") - text.count("，")
    return int(difference > 0) - int(difference < 0)


def convention(narrow, wide):
    count = narrow + wide
    if count < 24 or 4 * max(narrow, wide) < 3 * count:
        return 0
    return 1 if narrow > wide else -1


def leave_one_out(votes):
    narrow, wide = votes.count(1), votes.count(-1)
    return [convention(narrow - int(v == 1), wide - int(v == -1)) for v in votes]


def descriptor(image):
    a = np.asarray(image.convert("L"), dtype=np.float32) / 255
    if min(a.shape) < 2:
        raise ValueError("Unexpected line image")
    q = np.quantile(a, (0.02, 0.10, 0.50, 0.90, 0.98))
    ink = np.clip(q[-1] - a, 0, 1)
    boundary = np.concatenate([ink[0], ink[-1], ink[:, 0], ink[:, -1]])
    dx, dy = [np.abs(np.diff(a, axis=i)) for i in (1, 0)]
    return np.array(
        [
            *q,
            ink.mean(),
            (ink > 0.2).mean(),
            dx.mean(),
            dy.mean(),
            dx.std(),
            dy.std(),
            boundary.mean(),
            boundary.std(),
        ]
    )


def consensus(votes):
    v = np.asarray(votes)
    return convention(int((v == 1).sum()), int((v == -1).sum()))


def gallery_votes(support, labels, query):
    """A fixed library, with no neighbor selection based on text, model or source."""
    if len(labels) != len(support) or len(labels) < 64:
        raise ValueError("Need 64 or more unlabelled examples")
    bank = np.asarray(support, dtype=float)
    mean, scale = bank.mean(axis=0), bank.std(axis=0)
    scale[scale < 1e-6] = 1
    bank = (bank - mean) / scale
    features = (np.asarray(query, dtype=float) - mean) / scale
    if not np.isfinite(bank).all() or not np.isfinite(features).all():
        raise ValueError("Invalid grayscale statistics")
    whole = consensus(labels)
    labels = np.asarray(labels)
    shuffled = np.random.default_rng(20261227).permutation(labels)
    for x in features:
        nearest = np.argsort(np.sum((bank - x) ** 2, axis=1), kind="stable")[:64]
        yield dict(
            gallery=consensus(labels[nearest]),
            global_vote=whole,
            shuffled=consensus(shuffled[nearest]),
        )
