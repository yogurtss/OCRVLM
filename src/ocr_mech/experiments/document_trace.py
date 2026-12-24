"""Recorded greedy prefixes, teacher-forced windows and controlled candidate scores."""

from collections import defaultdict
from dataclasses import replace

import pandas as pd
import torch

from ..config import read, save
from ..data.align import Evidence, evidence
from ..interventions.patch import same_logits, group_edits
from .documents import load_image
from .exp1_probe import probe


def mapped(p, size, boxes, merge):
    h, w = p.mapping.grid
    maps = [evidence(size, b, (1, h * merge, w * merge), merge, p.mapping.image_ids) for b in boxes]

    def union(name):
        return tuple(sorted({i for m in maps for i in getattr(m, name)}))

    # Never include an entire line between two characters straddling a wrap.
    return replace(p, mapping=Evidence((h, w), union("raw"), union("merged"), p.mapping.image_ids))


def selected(row, opt):
    for m in row["targets"]:
        if opt["all_targets"] or m["mask"] or m["changed_on"] and opt.get("trace_edits", False):
            yield m


def prefix_ids(a, row, m):
    return a.encode(row["gt"][: m["start"]])


def candidates(a, base, row, m, ids=None):
    ids = prefix_ids(a, row, m) if ids is None else ids
    # Controlled segmentation: both continuations start at exactly the same
    # token boundary. Include one right anchor to distinguish length changes.
    anchor = row["gt"][m["stop"] : m["stop"] + 1]
    seqs = [a.encode(m[k]) + a.encode(anchor) for k in ("normal", "changed")]
    offset = 0
    while offset < min(map(len, seqs)) and seqs[0][offset] == seqs[1][offset]:
        offset += 1
    if offset == min(map(len, seqs)):
        raise ValueError(f"No divergent candidate token at {row['sample_id']}")
    p = a.append_ids(base, ids + seqs[0][:offset])
    return p, [seq[offset] for seq in seqs], seqs


def seq_scores(a, base, ids, seqs):
    result = {}
    for seq in seqs:
        for j, tok in enumerate(seq):
            key = tuple(seq[:j])
            if key not in result:
                result[key] = a.forward(a.append_ids(base, ids + list(key))).logits.log_softmax(0)
    return [sum(float(result[tuple(seq[:j])][tok]) for j, tok in enumerate(seq)) for seq in seqs]


def token_windows(a, ids, lo, hi):
    # Only completed UTF-8 characters count. Whitespace is excluded from OCR comparison.
    start = 0
    for j in range(len(ids)):
        text = a.processor.decode(ids[: j + 1], skip_special_tokens=True)
        stop = len("".join(text.rstrip("\ufffd").split()))
        if stop > lo and start < hi:
            yield j, start, stop
        start = stop
        if start >= hi:
            break


def window(a, base, row, m, pred, opt, meta, history, root):
    left = m["start"]
    right = m["stop"]
    if history == "free":
        span = next(s for s in pred["spans"] if s["index"] == m["index"])
        if span["output_start"] is None or span["output_stop"] is None:
            return
        left, right = span["output_start"], span["output_stop"]
        tokens = pred["tokens"]
    else:
        tokens = a.encode(row["gt"])
    depth = range(len(a.specs))
    # Both scores at the first divergent token, under the *same* history.
    forced, choice, _ = candidates(a, base, row, m)
    boundary = forced.tensors["input_ids"][0, forced.meta["prompt"] :].tolist()
    names = [f"{site}.{i}" for i in depth for site in ("post", "weights", "norm", "head", "mlp")]
    for j, start, end in token_windows(a, tokens, left - opt["window"], right + opt["window"]):
        p = a.append_ids(base, tokens[:j])
        result = a.forward(p, names)
        probs = result.logits.softmax(0)
        cache = result.cache
        token = tokens[j]
        hidden = torch.cat([cache[f"{site}.{i}"] for site in ("post", "norm") for i in depth])
        if opt.get("save_hidden", False):
            folder = root / "activations" / meta["sample_id"]
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(
                {name: t for name, t in cache.items() if not name.startswith("weights.")},
                folder / f"{m['index']}_{history}_{j}.pt",
            )
        lens = a.logit_lens(hidden)
        top = int(probs.argmax())
        same_logits(lens[len(a.specs) - 1, [token, top]], result.logits[[token, top]], a.atol)
        common = dict(
            **meta,
            history=history,
            step=j,
            offset=start - left,
            end=end - left,
            token=token,
            emitted=a.processor.decode([token]),
            top=top,
            prob=float(probs[token]),
            entropy=float(torch.special.entr(probs).sum()),
            top_matches_token=top == token,
            at_candidate_prefix=tokens[:j] == boundary,
            normal_id=choice[0],
            changed_id=choice[1],
            normal_probability=float(probs[choice[0]]),
            changed_probability=float(probs[choice[1]]),
        )
        for i in depth:
            att = cache[f"weights.{i}"].float()
            image = att[:, list(p.mapping.image_ids)]
            target = att[:, list(p.mapping.target)]
            stats = {}
            if i in opt["layers"]:
                spec = a.head_spec(i)
                for h in opt["heads"]:
                    ablated = a.forward(p, edits=group_edits(a, [(i, h)])).logits
                    stats.update(
                        {
                            f"h{h}_zero_delta": float(ablated[token] - result.logits[token]),
                            f"h{h}_norm": float(cache[f"head.{i}"][:, spec.span(h)].float().norm()),
                            f"h{h}_mass": float(target[h].sum()),
                            f"h{h}_peak": int(image[h].argmax()),
                        }
                    )
            yield dict(
                **common,
                layer=i,
                lens=float(lens[i, token]),
                candidate_margin=float(lens[i, choice[0]] - lens[i, choice[1]]),
                mlp_delta=float(lens[i, token] - lens[len(a.specs) + i, token]),
                mlp_norm=float(cache[f"mlp.{i}"].float().norm()),
                hidden_norm=float(cache[f"post.{i}"].float().norm()),
                image_mass=float(image.sum(1).mean()),
                target_mass=float(target.sum(1).mean()),
                prefix_mass=float(att[:, p.meta["prompt"] :].sum(1).mean()),
                **stats,
            )


def decisions(a, base, row, m, peers, meta):
    prefixes = {"gt": prefix_ids(a, row, m)}
    if row["experiment"] == "history" and m["tag"] == "B":
        for peer in peers:
            if peer["style"] == row["style"] and peer["state"] in ("none", "A"):
                prefixes["forced_" + peer["state"]] = prefix_ids(a, peer, m)
    if row["experiment"] == "context":
        for peer in peers:
            if peer["style"] == row["style"] and peer["state"] == "A":
                prefixes["cue_" + peer["cue"]] = prefix_ids(a, peer, m=peer["targets"][0])
    for label, ids in prefixes.items():
        p, pair, seqs = candidates(a, base, row, m, ids)
        z = a.forward(p).logits
        normal, changed = seq_scores(a, base, ids, seqs)
        yield dict(
            **meta,
            prefix=label,
            query=p.query,
            normal_tokens=seqs[0],
            changed_tokens=seqs[1],
            normal_logp=normal,
            changed_logp=changed,
            sequence_margin=normal - changed,
            normal_probability=float(z.softmax(0)[pair[0]]),
            changed_probability=float(z.softmax(0)[pair[1]]),
            margin=float(z[pair[0]] - z[pair[1]]),
            top10=a.processor.batch_decode([[i] for i in z.topk(10).indices.tolist()]),
        )


def features(a, base, row, m):
    p = a.append_ids(base, prefix_ids(a, row, m))
    names = ["vision", "projector", "projector:other"]
    names += [
        f"{site}.{i}{suffix}"
        for i in range(len(a.specs))
        for site, suffix in (
            ("post", ":visual"),
            ("post", ":far"),
            ("post", ""),
            ("attn", ""),
            ("mlp", ""),
        )
    ]
    return {name: vec.float().mean(0).numpy() for name, vec in a.forward(p, names).cache.items()}


def run_probe(root, records, a, cfg):
    data = defaultdict(list)
    for r in records:
        if r["experiment"] != "probe":
            continue
        m = r["targets"][0]
        p = a.prepare(load_image(root, r), r["boxes"][m["start"]])
        for site, x in features(a, p, r, m).items():
            data[site].append((x, m["visible"], r["split"], r["style"]))
    if not data:
        raise ValueError("Select the probe profile")
    results = []
    for site, examples in data.items():
        for style in sorted({e[3] for e in examples}):
            sub = [e for e in examples if e[3] == style]
            x, y, s, _ = zip(*sub)
            for score in probe(x, y, s, [0.01, 0.1, 1.0, 10.0], cfg["seed"]):
                results.append(dict(site=site, style=style, **score))
    pd.DataFrame(results).to_csv(root / "probe.csv", index=False)


def analyze(root, records, preds, a, cfg, mode):
    if mode == "patch":
        from .document_patch import interventions
    from ..report.documents import plot_traces, paired_effects

    if mode == "probe":
        return run_probe(root, records, a, cfg)
    opt = cfg["study"]
    groups = list(dict.fromkeys(r["group"] for r in records))[: opt[mode + "_groups"]]
    chunks = defaultdict(list)
    for row in records:
        if row["group"] not in groups:
            continue
        if mode == "patch" and (
            row["style"] not in opt["patch_styles"] or row["state"] not in opt["patch_states"]
        ):
            continue
        key = row["sample_id"]
        image = load_image(root, row)
        peers = [
            r
            for r in records
            if r["group"] == row["group"]
            or (row["experiment"] == "context" and r["doc"] == row["doc"])
        ]
        prompt = a.prepare(image, (0, 0, *image.size))
        for m in selected(row, opt):
            if (
                mode == "patch"
                and not m["changed_on"]
                and row["experiment"] not in ("context", "probe")
                and not opt.get("patch_controls", False)
            ):
                continue
            index = m["index"]
            path = root / mode / f"{key}_{index}.json"
            if not path.exists():
                base = mapped(prompt, image.size, row["boxes"][m["start"] : m["stop"]], a.merge)
                meta = {
                    k: row.get(k)
                    for k in ("doc", "split", "experiment", "style", "group", "state", "cue", "gap")
                }
                meta.update(
                    sample_id=key,
                    index=index,
                    tag=m["tag"],
                    grid=list(base.mapping.grid),
                    positions=list(base.mapping.merged),
                    start=m["start"],
                    changed_on=m["changed_on"],
                )
                if mode == "trace":
                    dec = list(decisions(a, base, row, m, peers, meta))
                    steps = [
                        x
                        for hist in ("gt", "free")
                        for x in window(a, base, row, m, preds[key], opt, meta, hist, root)
                    ]
                    payload = dict(steps=steps, decisions=dec)
                else:
                    payload = dict(
                        effects=list(interventions(root, a, base, row, m, peers, meta, cfg))
                    )
                save(path, payload)
            for name, items in read(path).items():
                chunks[name].extend(items)
        print(mode, key, flush=True)
    if not chunks:
        raise ValueError("No targets selected")
    for name, items in chunks.items():
        df = pd.DataFrame(items)
        df.to_parquet(root / f"{name}.parquet", index=False)
        if name == "steps":
            plot_traces(root, df)
        if name == "decisions":
            paired_effects(root, df)
        if name == "effects":
            from ..report.documents import summarize_effects

            summarize_effects(root, df, opt)
            df.to_csv(root / "effects.csv", index=False)
