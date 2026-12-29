"""Train a constrained readout on one frozen OCR decoder, and run actual generation."""

import time

import torch
from torch.nn import functional as F

from ..adapters.single_reader import read_prompts
from ..config import digest, read, save
from ..data.single_reader import locked_rows
from ..interventions.prefix_mass import SurfaceIndex
from ..interventions.reader_projection import (
    candidates,
    choose,
    compatible_actions,
    projected_target,
)
from ..tracing.reader import observe_writes, readout_delta, readout_features


def prompt_batch(ctx, examples, ids=None):
    """Teacher force right-padded lines or start generation with left-padded images."""
    n = len(examples)
    prompts = [p["emb"].shape[0] for p in examples]
    sizes = [0] * n if ids is None else [len(v) for v in ids]
    width = max(p + k for p, k in zip(prompts, sizes, strict=True))
    x = examples[0]["emb"].new_zeros((n, width, examples[0]["emb"].size(-1)))
    pos = examples[0]["pos"].new_zeros((3, n, width))
    mask = torch.zeros((n, width), dtype=torch.long)
    for i, (p, size, sample) in enumerate(zip(prompts, sizes, examples, strict=True)):
        start = width - p if ids is None else 0
        x[i, start : start + p] = sample["emb"]
        pos[:, i, start : start + p] = sample["pos"]
        if size:
            pos[:, i, p : p + size] = pos[:, i, p - 1 : p] + torch.arange(1, size + 1)
        mask[i, start : start + p + size] = 1
    x = x.to(ctx.device)
    if ids is not None:
        ii, jj, tt = [], [], []
        for i, (p, seq) in enumerate(zip(prompts, ids, strict=True)):
            ii.extend([i] * len(seq))
            jj.extend(range(p, p + len(seq)))
            tt.extend(seq)
        if tt:
            x[ii, jj] = ctx.lm.embed_tokens(torch.tensor(tt, device=x.device))
    out = {"inputs_embeds": x, "position_ids": pos.to(x.device)}
    if ids is None:
        out["attention_mask"] = mask.to(x.device)
    return out


def teacher_batch(ctx, examples, sequences):
    inputs = prompt_batch(ctx, examples, sequences)
    ii, jj, labels = [], [], []
    for i, (item, seq) in enumerate(zip(examples, sequences, strict=True)):
        p = len(item["emb"])
        ii.extend([i] * (len(seq) + 1))
        jj.extend(range(p - 1, p + len(seq)))
        labels.extend([*seq, ctx.tok.eos_token_id])
    return inputs, (ii, jj), torch.tensor(labels, device=ctx.device)


@torch.no_grad()
def extract_batch(ctx, rows, cache, sequences, surface, k):
    examples = [cache[r["sample_id"]] for r in rows]
    inputs, positions, labels = teacher_batch(ctx, examples, sequences)
    with observe_writes(ctx.lm, positions) as captured:
        states = ctx.lm(**inputs, use_cache=False).last_hidden_state[positions]
    logits = ctx.head(states).float()
    greedy = logits.argmax(-1)
    scores, actions = candidates(logits, k, labels)
    features = readout_features(ctx, captured, actions)
    allowed = []
    offset = 0
    ids = actions.tolist()
    for row, seq in zip(rows, sequences, strict=True):
        end = offset + len(seq) + 1
        allowed.extend(
            compatible_actions(ctx.tok, surface, row["gt"], seq, ids[offset:end], ctx.tok.eos_token_id)
        )
        offset = end
    return {
        "scores": scores.cpu(),
        "actions": actions.cpu(),
        "labels": labels.cpu(),
        "old": greedy.cpu(),
        "compatible": torch.tensor(allowed),
        "features": (features - features[:, :1]).half().cpu(),
        "in_topk": (actions[:, :k] == labels[:, None]).any(-1).cpu(),
        "lengths": torch.tensor([len(seq) + 1 for seq in sequences]),
    }


@torch.no_grad()
def extract(ctx, data, cache_dir, split, dest, *, batch=8, k=8, limit=None):
    if split not in {"train", "validation"}:
        raise ValueError("Training does not read test predictions")
    cache = read_prompts(data, cache_dir, split, limit)
    rows = locked_rows(data, split)[:limit]
    surface = SurfaceIndex(ctx.tok).values
    accepted = []
    for row in rows:
        seq = ctx.encode(row["gt"])
        if ctx.tok.decode(seq, skip_special_tokens=True) == row["gt"]:
            accepted.append((row, seq))
    accepted.sort(key=lambda q: len(cache[q[0]["sample_id"]]["emb"]) + len(q[1]))
    measurements = []
    start = time.monotonic()
    for i in range(0, len(accepted), batch):
        group, sequences = zip(*accepted[i : i + batch], strict=True)
        part = extract_batch(ctx, group, cache, sequences, surface, k)
        measurements.append(part)
        if i % (batch * 32) == 0:
            print(split, "features", i, len(accepted), round(time.monotonic() - start, 1), flush=True)
    values = {name: torch.cat([r[name] for r in measurements]) for name in measurements[0]}
    values["sample_ids"] = [r["sample_id"] for r, _ in accepted]
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / f"{split}.pt"
    torch.save(values, file)
    save(file.with_suffix(".json"), {
        "source":read(cache_dir / split / "config.json"),
        "split": split, "k": k, "included": len(accepted), "requested": len(rows),
        "positions": len(values["scores"]), "sha256": digest(file),
    })
    return values


def features_at(path, split):
    file = path / f"{split}.pt"
    cfg = read(file.with_suffix(".json"))
    if cfg["split"] != split or cfg["sha256"] != digest(file):
        raise ValueError("Feature provenance mismatch")
    return torch.load(file, weights_only=True, map_location="cpu")


def target_distribution(batch, mode):
    scores = batch["scores"]
    positive = batch["compatible"]
    if mode == "canonical":
        positive = batch["actions"] == batch["labels"][:, None]
    elif mode != "prefix":
        raise ValueError(mode)
    return projected_target(scores, positive)


def fit(batch, *, mode="prefix", penalty=0.01, device="cpu", components="heads", steps=80):
    """Convex KL fit on logit differences. The trainable parameters are decoder write gains."""
    if penalty <= 0:
        raise ValueError("A positive penalty identifies a unique minimizer")
    targets = target_distribution(batch, mode)
    keep = (batch["scores"][:, 0] - batch["scores"][:, 1] < 22) | (targets[:, 0] < 0.9999)
    targets = targets[keep].to(device)
    scores = batch["scores"][keep].to(device)
    features = batch["features"][keep].to(device).float()
    dims = features.shape[-2:]
    if components == "layers":
        features = torch.stack([features[..., :-1].sum(-1), features[..., -1]], -1)
    elif components == "attention":
        features[..., -1] = 0
    elif components == "mlp":
        features[..., :-1] = 0
    elif components != "heads":
        raise ValueError(components)
    features = features.flatten(2)
    params = torch.zeros(features.size(-1), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([params], max_iter=steps, line_search_fn="strong_wolfe", tolerance_change=1e-10)

    def closure():
        opt.zero_grad(set_to_none=True)
        logits = scores + features @ params
        risk = -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        loss = risk + 0.5 * penalty * params.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    values = params.detach().cpu()
    if components == "layers":
        values = values.view(-1, 2)
        return torch.cat([values[:, :1].expand(-1, dims[1] - 1), values[:, -1:]], -1)
    return values.view(*dims)


@torch.no_grad()
def token_eval(data, weights, margin=0.0):
    """Teacher-forced diagnostics on the original top k, without access to injected targets."""
    scores = data["scores"]
    ids = data["actions"]
    allowed = data["compatible"]
    delta = data["features"].float().flatten(2) @ weights.flatten()
    delta[:, -1] = -torch.inf
    before = data["old"]
    after = choose(scores, ids, before, delta, margin)
    was = ((before[:, None] == ids) & allowed).any(-1)
    now = ((after[:, None] == ids) & allowed).any(-1)
    return {
        "positions": len(before), "base_errors": int((~was).sum()), "errors": int((~now).sum()),
        "rescue": int((~was & now).sum()), "damage": int((was & ~now).sum()),
        "changed": int((before != after).sum()),
        "other_valid": int((was & now & (before != after)).sum()),
        "norm": float(weights.norm()),
    }


@torch.no_grad()
def generate_batch(ctx, examples, weights=None, *, k=8, margin=0.0, limit=512):
    """A single autoregressive pass. All choices use the actually generated token IDs."""
    inputs = prompt_batch(ctx, examples)
    if weights is not None:
        weights = weights.to(ctx.device)
    results = [[] for _ in examples]
    edits = [[] for _ in examples]
    done = [False] * len(examples)
    for step in range(limit):
        if weights is None:
            out = ctx.lm(**inputs, use_cache=True)
        else:
            with observe_writes(ctx.lm, None) as captured:
                out = ctx.lm(**inputs, use_cache=True)
        logits = ctx.head(out.last_hidden_state[:, -1]).float()
        old = logits.argmax(-1)
        if weights is None:
            new = old
        else:
            scores, ids = candidates(logits, k)
            change = readout_delta(ctx, captured, ids, weights)
            new = choose(scores, ids, old, change, margin)
        for i, (token, original) in enumerate(torch.stack([new, old], 1).tolist()):
            if done[i]:
                continue
            if token != original:
                edits[i].append((step, original, token))
            if token in ctx.eos:
                done[i] = True
            else:
                results[i].append(token)
        if all(done):
            break
        inputs = {
            "inputs_embeds": ctx.lm.embed_tokens(new[:, None]),
            "position_ids": inputs["position_ids"][..., -1:] + 1,
            "attention_mask": F.pad(inputs["attention_mask"], (0, 1), value=1),
            "past_key_values": out.past_key_values,
        }
    return [
        {"pred":ctx.tok.decode(seq, skip_special_tokens=True), "token_ids":seq,
         "at_limit":not finished, "changes":changes}
        for seq, finished, changes in zip(results, done, edits, strict=True)
    ]


def generate_set(ctx, rows, cache, weights, *, batch=16, k=8, margin=0.0, limit=512):
    """Keep padding groups fixed across policies. No reference or length is used to decode."""
    ordered = sorted(rows, key=lambda row: len(cache[row["sample_id"]]["emb"]))
    predictions = {}
    for i in range(0, len(ordered), batch):
        group = ordered[i : i + batch]
        examples = [cache[r["sample_id"]] for r in group]
        items = generate_batch(ctx, examples, weights, k=k, margin=margin, limit=limit)
        for row, item in zip(group, items, strict=True):
            sid = row["sample_id"]
            predictions[sid] = dict(sample_id=sid, task="text", **item)
    return predictions
