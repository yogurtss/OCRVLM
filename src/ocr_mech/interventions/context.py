"""Paired history interventions. Only compare histories with a shared query token."""

import torch


def divergence(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    raise ValueError("Expected two branches with a divergent token")


def balanced(logits):
    """Uniform reverse-KL barycenter in logit space."""
    return torch.stack(logits).mean(0)


def patch_cache(cache, indices):
    """Exchange paired past K/V at the given positions. No modification of weights."""
    for layer in cache.layers:
        for t in (layer.keys, layer.values):
            if t.size(0) % 2:
                raise ValueError("Need equal-size paired batches")
            t[:, :, indices, :] = t[:, :, indices, :].roll(t.size(0) // 2, dims=0)


def route_probe(model, visual, histories, candidates, ref):
    """Swap direct attention sources after prefill. Recompute only the decision query."""
    a, b = histories
    if len(a) != len(b) or a[-1] != b[-1] or candidates[0] != candidates[1]:
        return None
    diffs = [i for i, (u, v) in enumerate(zip(a, b)) if u != v]
    if not diffs:
        return None
    inp = model.extend(visual, histories)
    emb, pos, mask = inp["inputs_embeds"], inp["position_ids"], inp["attention_mask"]
    prompt = visual[0].size(1)
    slots = [prompt + i for i in diffs]
    # Same number of unchanged, later positions, with the same donor histories.
    controls = [prompt + i for i in range(len(a) - 2, max(diffs), -1)][: len(slots)]
    actions = {
        "self": [],
        "history": slots,
        "intervening": list(range(max(slots) + 1, emb.size(1) - 1)),
    }
    if len(controls) == len(slots):
        actions["control"] = controls
    result = {}
    neg, pos_id = candidates[0]
    for key, indices in actions.items():
        cache = model.lm(
            inputs_embeds=emb[:, :-1],
            position_ids=pos[..., :-1],
            attention_mask=mask[:, :-1],
            use_cache=True,
        ).past_key_values
        if key == "self":
            patch_cache(cache, slots)
            patch_cache(cache, slots)
        else:
            patch_cache(cache, indices)
        last = model.lm(
            inputs_embeds=emb[:, -1:],
            position_ids=pos[..., -1:],
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        logits = model.head(last[:, 0]).float()
        margin = (logits[:, pos_id] - logits[:, neg]).reshape(2, -1)
        result[key] = margin.T.tolist()
    result["max_replay_delta"] = float((torch.tensor(result["self"]) - ref.cpu()).abs().max())
    return result


def diagnose(model, batch, rows, route=False):
    visual = model.visual(batch)
    ids = [model.encode(r["gt"]) for r in rows]
    histories, candidates, first, full, tops = [], [], [], [], []
    for h in (0, 1):
        left, right = ids[2 * h : 2 * h + 2]
        j = divergence(left, right)
        histories.append(left[:j])
        candidates.append((left[j], right[j]))
        s0, lg = model.forced(visual, left, j)
        s1, other = model.forced(visual, right, j)
        full.append(s1 - s0)
        first.append(lg[:, right[j]] - lg[:, left[j]])
        tops.append(lg.argmax(-1))
    first = torch.stack(first, dim=1)
    routes = route_probe(model, visual, histories, candidates, first) if route else None
    values = []
    for i in range(len(first)):
        values.append(
            dict(
                full=[float(v[i]) for v in full],
                first=first[i].tolist(),
                top=[int(t[i]) for t in tops],
                options=candidates,
                lengths=[len(s) for s in ids],
                routes=None
                if routes is None
                else {k: v[i] if isinstance(v, list) else v for k, v in routes.items()},
            )
        )
    return values


def matched_pair(ids, tags):
    """Locate the first repeated same-column decision using the generated grid only."""
    return next(matched_pairs(ids, tags), None)


def matched_pairs(ids, tags):
    """Yield all eligible repeated decisions, updating history on the original grid."""
    row = col = 0
    previous = {}
    for i, t in enumerate(ids):
        if t == tags["nl"]:
            row += 1
            col = 0
            continue
        if t not in tags.values():
            continue
        if t in (tags["ecel"], tags["ucel"], tags["lcel"]):
            if col in previous:
                r, j = previous[col]
                # Require a new anchor between vertical continuations.
                options = {ids[j], t}
                if tags["lcel"] in options and tags["ucel"] not in options:
                    yield j, i, (tags["ecel"], tags["lcel"])
                if tags["lcel"] not in options and row > r + 1:
                    yield j, i, (tags["ecel"], tags["ucel"])
            previous[col] = (row, i)
        col += 1


def rerank_table(model, batch, ids, limit=128):
    tags = {
        k: model.tok.convert_tokens_to_ids("<" + k + ">")
        for k in ("ecel", "ucel", "lcel", "fcel", "xcel", "nl")
    }
    pair = matched_pair(ids, tags)
    if pair is None:
        return None, "no_pair"
    j, i, options = pair
    alt = ids[:i]
    alt[j] = options[1] if ids[j] == options[0] else options[0]
    inp = model.extend(model.visual(batch), [ids[:i], alt])
    hidden = model.lm(**inp, use_cache=False).last_hidden_state
    lg = model.head(hidden[:, -1]).float()
    if int(lg[0].argmax()) != ids[i]:
        return None, "replay_mismatch"
    chosen = int(balanced([lg[0], lg[1]]).argmax())
    if chosen == ids[i] or chosen not in options:
        return None, "kept"
    return model.continue_from(batch, ids[:i] + [chosen], limit=limit), "changed"


def nested_branches(pred):
    """Infer alternatives from the transcript alone, preserving variable names and digits."""
    import re

    terms = pred.split("+")
    if len(terms) < 2:
        return None
    pattern = re.compile(r"_\{i(?:_(?:\{(\d+)\}|(\d+))|(\d+))\}")
    matches = [list(pattern.finditer(t)) for t in terms]
    if any(len(m) != 1 for m in matches):
        return None

    def make(k, bit):
        m = matches[k][0]
        d = next(g for g in m.groups() if g is not None)
        new = "_{i_{" + d + "}}" if bit else "_{i" + d + "}"
        return terms[k][: m.start()] + new + terms[k][m.end() :]

    options = [
        dict(gt="+".join([make(i, c) for i in range(len(terms) - 1)] + [make(-1, x)]))
        for c in (0, 1)
        for x in (0, 1)
    ]
    return options, [pred.rsplit("+", 1)[0] + "+" + make(-1, x) for x in (0, 1)]


def rerank_formula(model, batch, pred):
    branches = nested_branches(pred)
    if branches is None:
        return pred, "no_pair"
    rows, choices = branches
    scores = diagnose(model, batch, rows)[0]["full"]
    chosen = choices[int(sum(scores) > 0)]
    return chosen, "changed" if chosen != pred else "kept"
