import random
import pandas as pd

from .common import write, checkpointed_groups
from .head_sets import matched, select
from ..config import read, save
from ..interventions.patch import group_edits, same_logits
from ..metrics.behavior import score
from ..metrics.causal import logits, sign
from ..metrics.statistics import compare
from ..report.plots import maps


def scan(ctx, layers, out):
    rows, alignment = [], []
    a = ctx.adapter
    sites = [f"{part}.{i}" for i in layers for part in ("head", "weights")]
    baseline = pd.read_parquet(ctx.root / "behavior/transcriptions.parquet").set_index("sample_id")
    for q in checkpointed_groups(ctx, out, rows, alignment):
        pairs = list(q.pairs())
        traces = {k: q.forward(k, sites) for k in q.prepared}
        for k, r in q.rows.items():
            m = q.prepared[k].mapping
            for i in layers:
                weights = traces[k].cache[f"weights.{i}"].float()
                if weights.shape != (a.head_spec(i).count, q.prepared[k].query + 1):
                    raise ValueError("Attention/query mismatch")
                for h, w in enumerate(weights):
                    visual = float(w[list(m.image_ids)].sum())
                    target = float(w[list(m.target)].sum())
                    alignment.append(
                        dict(
                            **q.meta(k),
                            layer=i,
                            head=h,
                            conflict=k[0] != k[1],
                            correct=bool(baseline.loc[r["sample_id"], "exact"]),
                            hit=int(w.argmax()) in m.target,
                            target_mass=target,
                            visual_mass=visual,
                            relative=target / visual if visual else None,
                        )
                    )
        for k, d, meta in pairs:
            before = logits(traces[k].logits, q.ids)["L"]
            for i in layers:
                for h in range(a.head_spec(i).count):
                    edits = group_edits(a, [(i, h)], traces[d].cache)
                    after = q.score(k, edits)
                    delta = after - before
                    rows.append(
                        dict(
                            **meta,
                            layer=i,
                            head=h,
                            before=before,
                            after=after,
                            effect=delta,
                            aligned_effect=delta * meta["sign"],
                        )
                    )
        print(f"head scan: {q.rows['AA']['group_id']}", flush=True)
    write(alignment, out / "head_alignment.parquet")
    return write(rows, out / "head_scores.parquet")


def value_test(ctx, q, k, d, meta, traces, selected):
    rows = []
    a = ctx.adapter
    for i, h in selected:
        base, donor = traces[k], traces[d]
        before = logits(base.logits, q.ids)["L"]
        change = a.value_patch(i, h, q.prepared[k], donor.cache, base.cache)
        weight = f"weights.{i}"
        head = f"head.{i}"
        result = q.forward(k, [weight, head], {head: change})
        same_logits(base.cache[weight], result.cache[weight], 0)
        same_logits(change(base.cache[head]), result.cache[head], a.atol)
        after = logits(result.logits, q.ids)["L"]
        rows.append(
            dict(
                **meta,
                layer=i,
                head=h,
                before=before,
                after=after,
                effect=after - before,
                aligned_effect=(after - before) * meta["sign"],
                fixed_attention=True,
            )
        )
    return rows


def ablations(ctx, sets, rng, out):
    a = ctx.adapter
    selected = sets["visual"][: ctx.limits["value_heads"]]
    sites = {f"head.{i}" for factor in ("visual", "prior") for i, h in sets[factor]}
    sites.update(f"{name}.{i}" for name in ("weights", "value") for i, h in selected)
    rows, values, rollouts = [], [], []
    controls = {
        factor: [sets[factor]]
        + [matched(sets[factor], a.specs, rng) for _ in range(ctx.limits["random_controls"])]
        for factor in ("visual", "prior")
    }
    tested = 0
    for q in ctx.groups():
        if q.rows["AA"]["split"] != "heldout":
            continue
        capture = sites | {
            f"head.{i}" for group in controls.values() for heads in group for i, h in heads
        }
        traces = {k: q.forward(k, capture) for k in q.rows}
        for k, d, meta in q.pairs(["visual", "prior"]):
            base = logits(traces[k].logits, q.ids)["L"]
            factor = meta["factor"]
            if factor == "visual":
                values.extend(value_test(ctx, q, k, d, meta, traces, selected))
            for j, chosen in enumerate(controls[factor]):
                for method, source in (("patch", traces[d].cache), ("zero", None)):
                    edits = group_edits(a, chosen, source)
                    after = q.score(k, edits)
                    record = dict(
                        **meta,
                        method=method,
                        control="random" if j else "selected",
                        replicate=j,
                        heads=str(chosen),
                        before=base,
                        after=after,
                        effect=after - base,
                        delta_gt=sign(k[0]) * (after - base),
                    )
                    rows.append(record)
                    if tested < ctx.limits["rollout_groups"] and j <= 1:
                        output = a.generate(q.prepared[k], edits)
                        rollouts.append(
                            dict(
                                **record,
                                fired=q.prepared[k].meta["fired"],
                                scope="target_step_if_prefix_matches",
                                gt=q.rows[k]["gt"],
                                **score(q.rows[k], output),
                            )
                        )
        tested += 1
    # On natural normal strings, intervene at the first position that would be swapped.
    normals = [r for r in ctx.samples() if r["kind"] == "normal" and r["split"] == "heldout"]
    for r in normals[: ctx.limits["rollout_groups"]]:
        prepared = ctx.prepare(r)
        for factor in controls:
            for j, chosen in enumerate(controls[factor][:2]):
                output = a.generate(prepared, group_edits(a, chosen))
                rollouts.append(
                    dict(
                        sample_id=r["sample_id"],
                        group_id=r["group_id"],
                        split="heldout",
                        method="zero",
                        control="random" if j else "selected",
                        heads=str(chosen),
                        factor=factor,
                        fired=prepared.meta["fired"],
                        scope="normal_first_swapped_step",
                        gt=r["gt"],
                        **score(r, output),
                    )
                )
    write(rows, out / "ablation_results.parquet")
    write(values, out / "value_patch_results.parquet")
    write(rollouts, out / "rollouts.parquet")
    return dict(group_interventions=len(rows), value_patches=len(values), rollouts=len(rollouts))


def run(ctx, out):
    layers = read(ctx.root / "exp2/candidates.json")["layers"]
    rng = random.Random(ctx.cfg["seed"])
    df = scan(ctx, layers, out)
    sets = select(df, ctx, rng)
    save(out / "head_sets.json", sets)
    save(
        out / "statistics.json",
        compare(df, ["split", "factor", "layer", "head"], "aligned_effect", ctx.cfg),
    )
    maps(ctx, df, out / "head_maps.png", "layer", "head", "head patch / signed shift")
    return dict(
        scanned_layers=layers,
        single_patches=len(df),
        visual=sets["visual"],
        prior=sets["prior"],
        **ablations(ctx, sets, rng, out),
    )
