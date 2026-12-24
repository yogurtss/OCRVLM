from pathlib import Path

import pandas as pd


def report(root, records, preds):
    docs, spans = [], []
    for r in records:
        p = preds[r["sample_id"]]
        meta = {
            k: r.get(k)
            for k in (
                "sample_id",
                "doc",
                "split",
                "experiment",
                "group",
                "state",
                "style",
                "count",
                "placement",
                "gap",
                "edit_type",
                "cue",
            )
        }
        meta.update(length=len(r["gt"]), truncated=p["truncated"])
        docs.append(
            dict(
                **meta,
                gt=r["gt"],
                raw=p["raw"],
                canonical=r["canonical"],
                grid=p["grid"],
                exact=p["exact"],
                cer=p["cer"],
                outside_cer=p["outside_cer"],
            )
        )
        spans.extend(dict(**meta, **m) for m in p["spans"])
    df = pd.DataFrame(docs)
    s = pd.DataFrame(spans)
    df.to_parquet(root / "transcriptions.parquet", index=False)
    s.to_parquet(root / "spans.parquet", index=False)
    s.to_csv(root / "spans.csv", index=False)
    lines = [
        "# 段落转录",
        "",
        f"共 {len(df)} 张，整段正确 {df.exact.sum()} 张，截断 {df.truncated.sum()} 张。截断保留在总分母中，单列核查。",
        "",
        "| 实验 | 视觉条件 | 版本 | 异常跨度 | 忠实 | 恢复 | 其他 | 未对齐 | 恢复率 | 恢复率下界 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if s.experiment.isin(["context", "probe"]).any():
        lines.extend(
            [
                "",
                "单字组的 A、B 是字形标签。请按语境和可见字查看 character_accuracy.csv，遮挡组只用于测候选偏好。",
            ]
        )
        chars = s[s.experiment.isin(["context", "probe"])].copy()
        chars["correct"] = chars.status == "faithful"
        chars.groupby(["experiment", "style", "cue", "state"], dropna=False).correct.agg(
            ["count", "mean"]
        ).to_csv(root / "character_accuracy.csv")
    edited = s[s.changed_on & ~s.experiment.isin(["context", "probe"])]
    for (exp, style, state), g in edited.groupby(["experiment", "style", "state"]):
        f, r, o, u = (sum(g.status == k) for k in ("faithful", "restored", "other", "unaligned"))
        rate = f"{r / (len(g) - u):.2%}" if len(g) > u else "—"
        lines.append(f"|{exp}|{style}|{state}|{len(g)}|{f}|{r}|{o}|{u}|{rate}|{r / len(g):.2%}|")
    cols = ["doc", "group", "state", "index", "tag", "changed_on", "start", "visible"]
    s.pivot(index=cols, columns="style", values="status").to_csv(root / "style_pairs.csv")
    s.pivot(index=["group", "style", "index", "tag"], columns="state", values="status").to_csv(
        root / "state_pairs.csv"
    )
    group_cols = ["group", "state", "index"]
    pairs = edited.pivot(index=group_cols, columns="style", values="status")
    if "clear" in pairs:
        for style in pairs.columns.difference(["clear"]):
            both = pairs[["clear", style]].notna().all(axis=1)
            if not both.any():
                continue
            ok = pairs.loc[both, ["clear", style]].eq("faithful")
            categories = (
                ok["clear"].map({True: "correct", False: "error"})
                + "_"
                + ok[style].map({True: "correct", False: "error"})
            )
            pairs.loc[both, ["clear", style]].assign(pair=categories).to_csv(
                root / f"paired_clear_{style}.csv"
            )
    Path(root, "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def plot_traces(root, df):
    import matplotlib.pyplot as plt

    # Compare the same spatial anchor and relative character offset.
    for (group, style, index), g in df[df.history == "gt"].groupby(["group", "style", "index"]):
        base = g[g.state.isin(["none", "normal", "A"])]
        if g.experiment.iloc[0] == "history":
            base = g[g.state == "none"]
        if base.empty:
            continue
        for sample, t in g[g.changed_on].groupby("sample_id"):
            st = ["offset", "layer"]
            cols = [
                "target_mass",
                "image_mass",
                "prefix_mass",
                "entropy",
                "hidden_norm",
                "mlp_norm",
            ]
            delta = t.groupby(st)[cols].mean() - base.groupby(st)[cols].mean()
            folder = root / "plots"
            folder.mkdir(exist_ok=True)
            name = folder / f"{sample}_{index}"
            delta.to_csv(name.with_suffix(".csv"))
            fig, ax = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
            for col, panel in zip(["target_mass", "hidden_norm"], ax):
                mat = delta[col].unstack("offset")
                lim = max(1e-8, mat.abs().max().max())
                im = panel.imshow(
                    mat, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim
                )
                panel.set_xticks(range(len(mat.columns)), mat.columns)
                panel.set(
                    xlabel="Character offset at token start",
                    ylabel="Decoder layer",
                    title=f"Change in {col}",
                )
                fig.colorbar(im, ax=panel)
            fig.savefig(name.with_suffix(".png"))
            plt.close(fig)


def paired_effects(root, df):
    from ..metrics.causal import contrasts

    df.to_csv(root / "decisions.csv", index=False)
    summaries = []
    for (doc, style), g in df[df.experiment == "context"].groupby(["doc", "style"]):
        for factor in ["both", "prefix", "image"]:
            for cue in ["A", "B"] if factor != "both" else ["gt"]:
                sub = (
                    g[g.prefix == "gt"]
                    if factor == "both"
                    else (
                        g[(g.cue == cue) & g.prefix.isin(["cue_A", "cue_B"])]
                        if factor == "prefix"
                        else g[g.prefix == "cue_" + cue]
                    )
                )
                scores = {
                    r.state + (r.prefix[-1] if factor == "prefix" else r.cue): r.margin
                    for r in sub.itertuples()
                }
                if {"AA", "AB", "BA", "BB"} <= scores.keys():
                    summaries.append(
                        dict(doc=doc, style=style, factor=factor, fixed=cue, **contrasts(scores))
                    )
    if summaries:
        context = df[(df.experiment == "context") & (df.prefix == "gt")]
        blocked = (
            context[context["style"] == "mask"]
            .groupby(["doc", "cue"])
            .margin.mean()
            .rename("masked_margin")
        )
        calibration = context.join(blocked, on=["doc", "cue"])
        calibration.to_csv(root / "calibration.csv", index=False)
        pd.DataFrame(summaries).to_csv(root / "context_effects.csv", index=False)
    history = df[df.experiment == "history"]
    if len(history):
        history.pivot(
            index=["group", "gap", "style", "tag", "prefix"],
            columns="state",
            values="sequence_margin",
        ).to_csv(root / "history.csv")


def summarize_effects(root, df, opt):
    keys = ["sample_id", "index"]
    ablation = df[df.factor == "ablation"].pivot(index=keys, columns="method", values="delta")
    first = "zero_" + str(opt["heads"][0])
    ablation["late_after_first"] = ablation["first_late"] - ablation[first]
    ablation["interaction"] = ablation["late_after_first"] - ablation["late"]
    ablation.to_csv(root / "compensation.csv")
    paths = []
    for h in opt["heads"]:
        labels = [f"h{h}_{name}" for name in ("output", "mediation", "clamp", "edge")]
        subset = df[df.method.isin(labels)]
        if subset.empty:
            continue
        table = subset.pivot(index=keys + ["factor", "source"], columns="method", values="delta")
        paths.append(
            table.assign(
                head=h,
                TE=table[labels[0]],
                ME=table[labels[1]],
                BE=table[labels[0]] - table[labels[2]],
                edge=table[labels[3]],
            )[["head", "TE", "ME", "BE", "edge"]]
        )
    if paths:
        pd.concat(paths).to_csv(root / "paths.csv")
