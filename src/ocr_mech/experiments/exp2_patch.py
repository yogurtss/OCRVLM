import random
from .common import write, checkpointed_groups
from ..config import save, read
from ..metrics.causal import logits, sign
from ..metrics.statistics import compare
from ..interventions.patch import same_logits, heads
from ..report.plots import maps


def run(ctx, out):
    a = ctx.adapter
    coarse = read(ctx.root / "exp1/candidate_layers.json")["layers"]
    sites = ["vision", "projector", "vision:other", "projector:other"]
    sites += [f"{name}.{i}" for i in range(len(a.specs)) for name in ("post", "attn", "mlp")]
    sites += [f"pre.{i}" for i in coarse]
    rows = []
    rng = random.Random(ctx.cfg["seed"])
    for q in checkpointed_groups(ctx, out, rows, rng=rng):
        pairs = list(q.pairs())
        traces = {key: q.forward(key, sites + [f"head.{i}" for i in coarse]) for key in q.prepared}
        for k, d, meta in pairs:
            base, donor = traces[k], traces[d]
            before = logits(base.logits, q.ids)
            gap = logits(donor.logits, q.ids)["L"] - before["L"]
            for i in coarse:
                spec = a.head_spec(i)
                name = f"head.{i}"
                for j in range(ctx.limits["random_controls"] + 1):
                    h = rng.randrange(1, spec.count) if j else 0
                    edit = heads(spec, [h], donor.cache[name])
                    patch = logits(q.forward(k, edits={name: edit}).logits, q.ids)
                    delta = patch["L"] - before["L"]
                    rows.append(
                        dict(
                            **meta,
                            layer=i,
                            module="head",
                            head=h,
                            position_scope="query",
                            before=before["L"],
                            before_a=before["z_a"],
                            before_b=before["z_b"],
                            after=patch["L"],
                            after_a=patch["z_a"],
                            after_b=patch["z_b"],
                            effect=delta,
                            aligned_effect=meta["sign"] * delta,
                            control="matched_random" if j else "anchor",
                            replicate=j,
                            delta_M=sign(k[0]) * delta if meta["conflict"] else None,
                        )
                    )
            for site in sites:
                module, _, index = site.partition(".")
                layer = int(index) if index else -1
                other = site.endswith(":other")
                control = "irrelevant" if other else "target"
                after = q.forward(k, edits={site: donor.cache[site]})
                result = logits(after.logits, q.ids)
                delta = result["L"] - before["L"]
                rescue = meta["factor"] == "prior" and meta["conflict"]
                row = dict(
                    **meta,
                    layer=layer,
                    module=module,
                    position_scope="query" if index else "other" if other else "bbox",
                    before=before["L"],
                    before_a=before["z_a"],
                    before_b=before["z_b"],
                    after=result["L"],
                    after_a=result["z_a"],
                    after_b=result["z_b"],
                    effect=delta,
                    control=control,
                    aligned_effect=meta["sign"] * delta,
                    delta_M=sign(k[0]) * delta if meta["conflict"] else None,
                    recovery=delta / gap
                    if rescue and abs(gap) >= ctx.cfg["patch"]["min_recovery_gap"]
                    else None,
                )
                rows.append(row)
                if meta["factor"] == "visual" and site in ("projector", f"post.{coarse[0]}"):
                    sham = q.forward(k, edits={site: base.cache[site]})
                    same_logits(sham.logits, base.logits, a.atol)
                    observed = logits(sham.logits, q.ids)
                    shift = observed["L"] - before["L"]
                    rows.append(
                        dict(
                            row,
                            donor=meta["sample_id"],
                            donor_image=meta["sample_id"],
                            donor_prefix=meta["sample_id"],
                            control="self",
                            direction="same",
                            after=observed["L"],
                            after_a=observed["z_a"],
                            after_b=observed["z_b"],
                            effect=shift,
                            aligned_effect=shift,
                            delta_M=sign(k[0]) * shift if meta["conflict"] else None,
                        )
                    )
        print(f"exp2: {q.rows['AA']['group_id']}", flush=True)
    df = write(rows, out / "patch_effects.parquet")
    target = df[df.control == "target"]
    rank = target[
        (target.split != "heldout")
        & (target.module == "attn")
        & target.factor.isin(["visual", "prior"])
    ]
    scores = (
        rank.groupby(["split", "factor", "layer"])
        .aligned_effect.mean()
        .abs()
        .groupby("layer")
        .mean()
    )
    layers = scores.nlargest(ctx.limits["head_layers"]).index.tolist()
    save(
        out / "candidates.json",
        dict(
            layers=layers,
            criterion="mean absolute signed attention effect by discovery and selection split",
        ),
    )
    save(
        out / "statistics.json",
        compare(target, ["split", "factor", "layer", "module"], "aligned_effect", ctx.cfg),
    )
    maps(ctx, target, out / "heatmap.png", "module", "layer", "activation patch / signed shift")
    return dict(
        rows=len(rows),
        candidates=layers,
        shams=int((df.control == "self").sum()),
        irrelevant=int((df.control == "irrelevant").sum()),
    )
