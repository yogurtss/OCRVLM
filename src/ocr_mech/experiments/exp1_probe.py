import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .common import write
from ..config import save
from ..interventions.patch import same_logits
from ..metrics.causal import contrasts, flip, logits, sign
from ..report.plots import curves


def probe(features, labels, splits, regularization, seed):
    train, select, test = (np.array(splits) == s for s in ("discovery", "selection", "heldout"))
    x, y = np.asarray(features), np.asarray(labels)
    rows = []
    for control in ("visual", "permuted"):
        target = y[train].copy()
        if control == "permuted":
            np.random.default_rng(seed).shuffle(target)
        trials = []
        for c in regularization:
            clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=seed)
            clf.fit(x[train], target)
            trials.append((clf.score(x[select], y[select]), c, clf))
        accuracy, c, clf = max(trials, key=lambda item: item[0])
        rows.append(
            dict(
                control=control,
                C=c,
                selection=accuracy,
                heldout=clf.score(x[test], y[test]),
                train_n=train.sum(),
                selection_n=select.sum(),
                test_n=test.sum(),
            )
        )
    return rows


def run(ctx, out):
    a = ctx.adapter
    depth = len(a.specs)
    cfg = ctx.cfg["probe"]
    layers, features, labels, splits, effects, flips = (
        [],
        {"vision": [], "projector": []},
        [],
        [],
        [],
        [],
    )
    features.update({site: [] for site in a.sites if site.startswith("vision.")})
    sites = [f"{part}.{i}" for i in range(depth) for part in ("pre", "attn", "mlp", "post")]
    for q in ctx.groups():
        scores = [{} for _ in range(depth)]
        for k in q.rows:
            plain = q.forward(k)
            trace = q.forward(k, [*features, *sites])
            same_logits(plain.logits, trace.logits, a.atol)
            meta = q.meta(k)
            labels.append(k[0])
            splits.append(meta["split"])
            for part, values in features.items():
                values.append(trace.cache[part].float().mean(0).numpy())
            margins = []
            for site in sites:
                part, index = site.split(".")
                layer = int(index)
                activation = trace.cache[site]
                row = dict(
                    **meta,
                    layer=layer,
                    component=part,
                    query=q.prepared[k].query,
                    candidate_a=q.ids[0],
                    candidate_b=q.ids[1],
                    consistent=k[0] == k[1],
                    norm=float(activation.float().norm()),
                    valid=True,
                )
                if part in ("pre", "post"):
                    lens = a.logit_lens(activation)[0]
                    result = logits(lens, q.ids)
                    gt_score = sign(k[0]) * result["L"]
                    row.update(**result, gt_score=gt_score, M=gt_score if k[0] != k[1] else None)
                    if part == "post":
                        scores[layer][k] = result["L"]
                        margins.append(gt_score)
                        if layer == depth - 1:
                            same_logits(lens[list(q.ids)], plain.logits[list(q.ids)], a.atol)
                layers.append(row)
            if k[0] != k[1]:
                flips.append(dict(**meta, flip=flip(margins, cfg["flip_layers"])))
        for i, values in enumerate(scores):
            effects.append(dict(**q.meta("AA"), layer=i, **contrasts(values)))
    df = write(layers, out / "layer_scores.parquet")
    effect = write(effects, out / "layer_contrasts.parquet")
    write(flips, out / "flips.parquet")
    probes = pd.DataFrame(
        [
            dict(site=site, **row)
            for site, x in features.items()
            for row in probe(x, labels, splits, cfg["regularization"], ctx.cfg["seed"])
        ]
    )
    probes.to_csv(out / "probe_scores.csv", index=False)
    ranking = effect[effect.split == "discovery"].groupby("layer")[["beta_V", "beta_P"]].mean()
    change = ranking.diff()
    change.iloc[0] = ranking.iloc[0]
    candidates = change.abs().sum(axis=1).nlargest(ctx.limits["head_layers"]).index.tolist()
    save(
        out / "candidate_layers.json",
        dict(layers=candidates, criterion="discovery absolute change in beta_V and beta_P"),
    )
    curves(ctx, df, effect, probes, out)
    return dict(
        samples=len(labels),
        layers=depth,
        flips=sum(r["flip"] is not None for r in flips),
        conflicts=len(flips),
        lens_and_hook_parity=True,
        candidates=candidates,
    )
