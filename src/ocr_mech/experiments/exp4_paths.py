import random

from .common import write, checkpointed_groups
from .head_sets import matched
from ..config import read, save
from ..interventions.patch import group_edits, same_logits
from ..interventions.path import mediation, edge_edits
from ..metrics.causal import logits
from ..metrics.statistics import compare
from ..report.plots import circuit


def validate(q, k, meta, base, donor, heads, control):
    a = q.ctx.adapter
    initial = logits(base.logits, q.ids)["L"]
    joint = group_edits(a, heads, donor.cache)
    clamp = {f"mlp.{i}": base.cache[f"mlp.{i}"] for i, h in heads}
    total = q.score(k, joint) - initial
    blocked = q.score(k, {**joint, **clamp}) - initial
    result = dict(
        **meta,
        control=control,
        heads=str(heads),
        joint=total,
        clamped=blocked,
        blocked=total - blocked,
        aligned_joint=total * meta["sign"],
    )
    if a.edge:
        # Each receiver gets an independently recomputed output on the baseline background.
        direct = edge_edits(a, heads, base.cache, donor.cache, q.prepared[k])
        joint_edge = q.score(k, direct) - initial
        result.update(
            joint_edge=joint_edge,
            unexplained=total - joint_edge,
            leave_one_out=[
                joint_edge - (q.score(k, {s: x for s, x in direct.items() if s != site}) - initial)
                for site in direct
            ],
        )
    return result


def run(ctx, out):
    a = ctx.adapter
    rng = random.Random(ctx.cfg["seed"])
    sets = read(ctx.root / "exp3/head_sets.json")
    paths = {}
    for factor in ("visual", "prior"):
        by_layer = {}
        for i, h in sets[factor]:
            by_layer.setdefault(i, h)
        paths[factor] = list(by_layer.items())[: ctx.limits["path_pairs"]]
    sites = {
        f"{part}.{i}"
        for heads in paths.values()
        for i, h in heads
        for part in ("norm", "head", "mlp")
    }
    rows, heldout = [], []
    for q in checkpointed_groups(ctx, out, rows, heldout, rng=rng):
        traces = {k: q.forward(k, sites) for k in q.rows}
        for k, d, meta in q.pairs(["visual", "prior"]):
            factor = meta["factor"]
            base = traces[k]
            chosen = paths[factor]
            controls = [("selected", chosen, d), ("self", chosen, k)]
            controls += [
                ("random", matched(chosen, a.specs, rng), d)
                for _ in range(ctx.limits["random_controls"])
            ]
            for j, (control, heads, source) in enumerate(controls):
                donor = traces[source]
                if meta["split"] == "heldout" and control != "self":
                    heldout.append(
                        dict(validate(q, k, meta, base, donor, heads, control), replicate=j)
                    )
                for i, h in heads:
                    record = dict(
                        **meta,
                        control=control,
                        replicate=j,
                        sender=f"head.{i}.{h}",
                        receiver=f"mlp.{i}",
                        channel="pre_mlp_residual",
                    )
                    if control == "self":
                        record.update(
                            donor=meta["sample_id"],
                            donor_image=meta["sample_id"],
                            donor_prefix=meta["sample_id"],
                            direction="same",
                        )
                    effects = mediation(q, k, base, donor, i, h, control == "self")
                    rows.append(
                        dict(
                            **record,
                            method="receiver_mediation",
                            **effects,
                            aligned_effect=effects["ME"] * meta["sign"],
                        )
                    )
                    if a.edge:
                        edits = edge_edits(a, [(i, h)], base.cache, donor.cache, q.prepared[k])
                        changed = q.forward(k, edits=edits)
                        if control == "self":
                            same_logits(changed.logits, base.logits, a.atol)
                        delta = logits(changed.logits, q.ids)["L"] - effects["L0"]
                        rows.append(
                            dict(
                                **record,
                                method="edge_path_patching",
                                L0=effects["L0"],
                                edge_effect=delta,
                                aligned_effect=delta * meta["sign"],
                            )
                        )
    df = write(rows, out / "path_effects.parquet")
    validation = write(heldout, out / "joint.parquet")
    selected = df[(df.control == "selected") & (df.split == "heldout")]
    keys = ["factor", "method", "sender", "receiver"]
    edges = compare(selected, keys, "aligned_effect", ctx.cfg)
    for edge in edges:
        edge.update(status="candidate", direction="signed toward donor A/B", unit="template")
    nodes = sorted(set(selected.sender) | set(selected.receiver))
    save(out / "circuit_edges.json", edges)
    save(out / "circuit_nodes.json", nodes)
    save(
        out / "heldout_validation.json",
        dict(
            joint=compare(validation, ["factor", "control"], "aligned_joint", ctx.cfg),
            conditional=compare(
                selected, keys + ["conflict", "evidence_level"], "aligned_effect", ctx.cfg
            ),
            controls=compare(
                df[df.split == "heldout"],
                ["factor", "control", "method"],
                "aligned_effect",
                ctx.cfg,
            ),
        ),
    )
    circuit(ctx, edges, selected, out)
    return dict(
        rows=len(df),
        mediations=int((df.method == "receiver_mediation").sum()),
        direct_edges=int((df.method == "edge_path_patching").sum()),
        joint_runs=len(validation),
        candidates=len(edges),
    )
