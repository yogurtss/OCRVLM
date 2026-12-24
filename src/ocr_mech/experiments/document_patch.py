"""Matched image, context, position and style interventions on recorded documents."""

import torch

from ..interventions.document import ablations, block_direct, modified_head
from ..interventions.patch import same_logits, heads
from ..interventions.path import edge_edits
from .documents import load_image
from .document_trace import candidates, mapped, prefix_ids


def donors(row, m, peers):
    for other in peers:
        if other["sample_id"] == row["sample_id"]:
            continue
        if other["style"] != row["style"]:
            if (
                other["group"] == row["group"]
                and other["state"] == row["state"]
                and "clear" in (row["style"], other["style"])
            ):
                yield "style", other
        elif other["group"] != row["group"]:
            if other["state"] == row["state"] and other["cue"] in ("A", "B", "neutral"):
                yield "context", other
        elif other["targets"][m["index"]]["visible"] != m["visible"]:
            if (
                other["gt"][: m["start"]]
                + m["visible"]
                + other["gt"][other["targets"][m["index"]]["stop"] :]
                == row["gt"]
            ):
                yield "visual", other


def measurements(a, p, result, ids, opt):
    z = result.logits
    prob = z.softmax(0)
    h = opt["heads"][0]
    layer = opt["layers"][0]
    late, head = opt["compensation"]
    cache = result.cache
    weights = cache[f"weights.{layer}"][h].float()
    return dict(
        margin=float(z[ids[0]] - z[ids[1]]),
        z_normal=float(z[ids[0]]),
        z_changed=float(z[ids[1]]),
        top=a.processor.decode([int(z.argmax())]),
        top10=a.processor.batch_decode([[i] for i in z.topk(10).indices.tolist()]),
        entropy=float(torch.special.entr(prob).sum()),
        peak=int(weights[list(p.mapping.image_ids)].argmax()),
        mass=float(weights[list(p.mapping.target)].sum()),
        late_mass=float(cache[f"weights.{late}"][head, list(p.mapping.target)].float().sum()),
        late_norm=float(cache[f"head.{late}"][:, a.head_spec(late).span(head)].float().norm()),
    )


def interventions(root, a, base, row, m, peers, meta, cfg):
    opt = cfg["study"]
    layer = opt["layers"][0]
    head = opt["heads"][0]
    late = opt["compensation"][0]
    spec = a.head_spec(layer)
    p, ids, _ = candidates(a, base, row, m)
    meta = dict(**meta, query=p.query, normal_id=ids[0], changed_id=ids[1])
    monitor = [f"weights.{layer}", f"weights.{late}", f"head.{late}"]
    names = [
        "vision",
        "projector",
        "projector:other",
        f"norm.{layer}",
        f"head.{layer}",
        f"query.{layer}",
        f"key.{layer}",
        f"value.{layer}",
        f"value.{layer}:all",
        *monitor,
    ]
    sites = [f"{name}.{i}" for i in range(len(a.specs)) for name in ("attn", "mlp", "post")]
    sites += [f"post.{i}:visual" for i in range(len(a.specs))]
    original = a.forward(p, names + sites)
    same_logits(original.logits, a.forward(p).logits, a.atol)
    cache = original.cache
    before = measurements(a, p, original, ids, opt)

    def trial(label, edits=None, source="self", factor="control", rollout=False, check=False):
        result = a.forward(p, monitor, edits)
        if check:
            same_logits(original.logits, result.logits, a.atol)
        score = measurements(a, p, result, ids, opt)
        item = dict(
            **meta,
            method=label,
            source=source,
            factor=factor,
            **score,
            delta=score["margin"] - before["margin"],
        )
        if rollout and opt["rollout"]:
            item["output"] = a.generate(p, edits)
            item["fired"] = p.meta["fired"]
        return item

    yield trial("baseline", check=True)
    if opt.get("compare_text_only", True):
        z = a.text_only(p)
        margin = float(z[ids[0]] - z[ids[1]])
        yield dict(
            **meta,
            method="text_only",
            factor="control",
            source="self",
            margin=margin,
            delta=margin - before["margin"],
            top=a.processor.decode([int(z.argmax())]),
            top10=a.processor.batch_decode([[i] for i in z.topk(10).indices.tolist()]),
        )
    yield trial("self_head", {f"head.{layer}": cache[f"head.{layer}"]}, check=True)
    yield trial("self_edge", edge_edits(a, [(layer, head)], cache, cache, p), check=True)
    yield trial("self_projector", {"projector": cache["projector"]}, check=True)
    yield trial(
        "mean_projector",
        {"projector": cache["projector:other"].mean(0, keepdim=True).expand_as(cache["projector"])},
    )
    yield trial("zero_projector", {"projector": torch.zeros_like(cache["projector"])})
    for label, layers, positions in [
        ("block_focus", [layer], p.mapping.target),
        ("block_all", range(len(a.specs)), p.mapping.target),
        ("block_image", range(len(a.specs)), p.mapping.image_ids),
    ]:
        with block_direct(a, p, layers, positions):
            yield trial(label)
    for label, edits in ablations(a, opt, cfg["seed"]):
        yield trial(
            label,
            edits,
            factor="ablation",
            rollout=label in ("zero_" + str(head), "all_late"),
            check=label == "scale_1",
        )

    # Compare the two single-character steps under controlled segmentation.
    # A split is artificial if the tokenizer generates the entire pair at once.
    if len(m["visible"]) == 2 and m["changed"] == m["normal"][::-1]:
        for offset in (0, 1):
            first, second = m["start"] + offset, m["start"] + 1 - offset
            recipient = a.append_ids(base, a.encode(row["gt"][:first]))
            other = a.append_ids(base, a.encode(row["gt"][:second]))
            q = f"query.{layer}"
            orig = a.forward(recipient, [q, f"weights.{layer}"])
            swapped = a.forward(other, [q])
            chars = [m[k][offset] for k in ("normal", "changed")]
            choices = [a.encode(c) for c in chars]
            if any(len(c) != 1 for c in choices):
                yield dict(
                    **meta,
                    method="split_excluded",
                    reason="not_single_character_token",
                    offset=offset,
                )
                continue
            pair = [c[0] for c in choices]
            cells = [
                mapped(base, row["size"], [row["boxes"][i]], a.merge).mapping.target
                for i in (first, second)
            ]
            for label, edit in [
                ("split", None),
                ("position_query", {q: heads(spec, [head], swapped.cache[q])}),
            ]:
                out = a.forward(recipient, [f"weights.{layer}"], edit)
                w = out.cache[f"weights.{layer}"][head].float()
                margin = float(out.logits[pair[0]] - out.logits[pair[1]])
                delta = margin - float(orig.logits[pair[0]] - orig.logits[pair[1]])
                yield dict(
                    **dict(meta, query=recipient.query, normal_id=pair[0], changed_id=pair[1]),
                    method=label,
                    offset=offset,
                    factor="position",
                    margin=margin,
                    delta=delta,
                    mass=float(w[list(cells[0])].sum()),
                    other_mass=float(w[list(cells[1])].sum()),
                    shared_keys=len(set(cells[0]) & set(cells[1])),
                    top=a.processor.decode([int(out.logits.argmax())]),
                )

    for factor, other in donors(row, m, peers):
        image = load_image(root, other)
        source = other["sample_id"]
        prompt = a.prepare(image, (0, 0, *image.size))
        target = other["targets"][m["index"]]
        alt = mapped(prompt, image.size, other["boxes"][target["start"] : target["stop"]], a.merge)
        if factor == "context":
            # Change image and forced prefix separately, including unequal prefix lengths.
            for condition, inp, history in [
                ("image", alt, row),
                ("prefix", base, other),
                ("both", alt, other),
            ]:
                mix, _, _ = candidates(
                    a, inp, row, m, prefix_ids(a, history, history["targets"][m["index"]])
                )
                z = a.forward(mix).logits
                margin = float(z[ids[0]] - z[ids[1]])
                yield dict(
                    **dict(meta, query=mix.query),
                    method=condition,
                    factor=factor,
                    source=source,
                    margin=margin,
                    delta=margin - before["margin"],
                )
        donor, _, _ = candidates(a, alt, row, m)
        if donor.mapping != p.mapping or donor.query != p.query or other["size"] != row["size"]:
            yield dict(
                **meta,
                method="excluded",
                source=source,
                factor=factor,
                reason="grid_or_span_mismatch",
            )
            continue
        donor_cache = a.forward(donor, names + sites).cache
        for site in ["vision", "projector", "projector:other", *sites]:
            yield trial(site, {site: donor_cache[site]}, source, factor)
        for h in opt["heads"]:
            receiver = f"mlp.{layer}"
            sender = modified_head(a, p, layer, h, cache, donor_cache, "output")
            sent = a.forward(p, [receiver], sender)
            yield trial(f"h{h}_mediation", {receiver: sent.cache[receiver]}, source, factor)
            yield trial(f"h{h}_clamp", {**sender, receiver: cache[receiver]}, source, factor)
            direct = edge_edits(a, [(layer, h)], cache, donor_cache, p)
            yield trial(f"h{h}_edge", direct, source, factor)
            for part in ("q", "k", "v", "kv", "map", "output"):
                edits = modified_head(a, p, layer, h, cache, donor_cache, part)
                yield trial(
                    f"h{h}_{part}", edits, source, factor, rollout=h == head and part == "output"
                )
