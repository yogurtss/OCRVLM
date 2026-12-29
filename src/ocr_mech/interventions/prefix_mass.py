"""Compare candidates at a shared visible endpoint.

These controls sum paths of tokens which decode individually to complete
Unicode strings, under a fixed native prompt and common token prefix. A path
ends as soon as its decoded text reaches or crosses the required prefix.
Byte fragments and alternative encodings before the fixed history are outside
this experiment. No renormalization within the allowed vocabulary.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from itertools import takewhile

import torch

from ..interventions.span_fusion import lattice

STOPS = ("character", "change", "neighbor")


class SurfaceIndex:
    def __init__(self, tokenizer):
        backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        self.eos = tokenizer.eos_token_id
        self.values = backend.decode_batch(
            [[i] for i in range(len(tokenizer))], skip_special_tokens=True
        )
        self.exact = defaultdict(list)
        for i, s in enumerate(self.values):
            if s and "�" not in s and i != self.eos:
                self.exact[s].append(i)
        self.strings = sorted(self.exact)
        self.max_len = max(map(len, self.strings))

    def starts(self, s):
        if not s or len(s) > self.max_len:
            return ()
        i = bisect_left(self.strings, s)
        result = []
        while i < len(self.strings) and self.strings[i].startswith(s):
            result.extend(self.exact[self.strings[i]])
            i += 1
        return tuple(result)

    def covers(self, text, eos=False, budget=16):
        """Enumerate disjoint first-cover events or return None if the budget is exceeded.

        Each pair specifies a strict token history and the set of all possible
        final tokens. EOS is required only after consuming the entire text.
        """
        todo = [((), text)]
        terms = []
        for history, remainder in todo:
            if not remainder:
                if eos:
                    terms.append((history, (self.eos,)))
                continue
            if not eos:
                terminal = self.starts(remainder)
                if terminal:
                    terms.append((history, terminal))
            until = min(self.max_len, len(remainder) - int(not eos))
            for j in range(1, until + 1):
                for token in self.exact.get(remainder[:j], ()):
                    if len(todo) >= budget:
                        return None
                    todo.append(((*history, token), remainder[j:]))
        return terms or None


def common_length(a, b):
    return sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(a, b, strict=False)))


def event(index, prefix, s, stop, budget=16):
    """Specify an event by an absolute character endpoint in the rendered transcript."""
    prior = "".join(index.values[t] for t in prefix)
    if "�" in prior or not s.startswith(prior) or stop <= len(prior) or stop > len(s) + 1:
        return None
    if any(not index.values[t] for t in prefix):
        return None
    terms = index.covers(s[len(prior) : stop], stop > len(s), budget)
    return (tuple(prefix), terms) if terms else None


def likelihoods(context, visual, requests, chunk=24):
    """Batch all requested histories. Keep the full head normalizer and only queried terms."""
    needs = defaultdict(set)
    for prefix, terms in requests.values():
        for h, ids in terms:
            for i, token in enumerate(h):
                needs[prefix + h[:i]].add((token,))
            needs[prefix + h].add(ids)
    histories = sorted(needs, key=lambda x: (len(x), x))
    n = visual[0].shape[0]
    hidden_start = visual[0].shape[1] - 1
    values = {}
    step = max(1, chunk // n)
    for offset in range(0, len(histories), step):
        group = histories[offset : offset + step]
        size = len(group[-1])
        pad = [list(h) + [context.tok.eos_token_id] * (size - len(h)) for h in group]
        batch = context.extend(visual, pad)
        hidden = context.lm(**batch, use_cache=False).last_hidden_state
        positions = torch.tensor(
            [hidden_start + len(h) for h in group], device=hidden.device
        ).repeat_interleave(n)
        states = hidden[torch.arange(len(group) * n, device=hidden.device), positions]
        logits = context.head(states).float().log_softmax(-1).view(len(group), n, -1)
        for j, h in enumerate(group):
            for ids in needs[h]:
                values[h, ids] = torch.logsumexp(logits[j, :, list(ids)], dim=-1)
    out = {}
    for key, (prefix, terms) in requests.items():
        scores = []
        for h, ids in terms:
            path = values[prefix + h, ids]
            for i, t in enumerate(h):
                path = path + values[prefix + h[:i], (t,)]
            scores.append(path)
        out[key] = torch.logsumexp(torch.stack(scores), dim=0)
    return out


def analyze_cross(context, index, pair, images):
    """Measure the contribution from the unmerged neighbor before later suffix terms."""
    a, b = pair[2:]
    prefix = tuple(context.encode(a[:4]))
    requests = {}
    for k, text in enumerate([a, b]):
        x, y = text[4:6]
        path = context.encode(x + y)
        split = context.encode(x) + context.encode(y)
        if len(split) != 2 or len(path) not in [1, 2]:
            raise ValueError("Expected two complete characters")
        if prefix + tuple(path) + tuple(context.encode(text[6:])) != tuple(context.encode(text)):
            raise ValueError("Misaligned native hypothesis")
        for desc, ids in [("native", path), ("split", split)]:
            requests[desc + "_first", k] = (prefix, [((), (ids[0],))])
            requests[desc + "_joint", k] = (prefix, [(tuple(ids[:-1]), (ids[-1],))])
        for name, pos in [("mass_x", 5), ("mass_xy", 6)]:
            term = event(index, prefix, text, pos)
            if term is None:
                raise ValueError("Incomplete two-character cover")
            requests[name, k] = term
    scores = likelihoods(context, context.visual(context.prepare(images, "text")), requests)
    results = {}
    for name, k in requests:
        if k == 0:
            results[name] = (scores[name, 0] - scores[name, 1]).tolist()
    return results


def analyze_line(context, index, image, base, record, margin):
    """Use the same CTC, margin, comparisons and context lattice for every stopping point."""
    if not record.get("scores"):
        return dict(chosen=dict.fromkeys(STOPS, 0), edges=[])
    spans = record["regions"]
    texts = lattice(base, record["line_read"], spans)
    paths = [context.encode(s) for s in texts]
    trials = {}
    changes = []
    for i, group in enumerate(record["edges"]):
        if not record["content"] & (1 << i):
            continue
        for e in group:
            a, b = e["a"], e["b"]
            p = common_length(paths[a], paths[b])
            prefix = tuple(paths[a][:p])
            first = common_length(texts[a], texts[b]) + 1
            l, r, s, t = spans[i]
            offset = l + sum(
                v - u - (y - x) for j, (x, y, u, v) in enumerate(spans[:i]) if a & (1 << j)
            )
            n = len(changes)
            changes.append(dict(position=i, a=a, b=b, full=e["lm"], ctc=e["ctc"]))
            for rule in STOPS:
                targets = {}
                for k, width in [(a, r - l), (b, t - s)]:
                    endpoint = (
                        first
                        if rule == "character"
                        else max(first, offset + width + int(rule == "neighbor"))
                    )
                    req = event(index, prefix, texts[k], endpoint)
                    if req is None:
                        break
                    targets[n, rule, k] = req
                if len(targets) == 2:
                    trials.update(targets)
    values = {}
    if trials:
        vectors = likelihoods(context, context.visual(context.prepare([image], "text")), trials)
        values = dict(
            zip(vectors, torch.stack(list(vectors.values())).flatten().tolist(), strict=True)
        )
    decisions = {}
    for rule in STOPS:
        scores = defaultdict(list)
        for n, e in enumerate(changes):
            if (n, rule, e["a"]) in trials:
                e[rule] = values[n, rule, e["b"]] - values[n, rule, e["a"]]
            scores[e["position"]].append(e["ctc"] + e.get(rule, e["full"]))
        decisions[rule] = sum(1 << i for i, vals in scores.items() if min(vals) > margin)
    return dict(chosen=decisions, edges=changes)
