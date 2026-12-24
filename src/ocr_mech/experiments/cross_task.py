"""Unified cross-task faithfulness experiment: Text, Table, and Formula behavior, 2x2 margins, and L12 patching."""

import csv
import json
from pathlib import Path
import random
import re

from PIL import Image
import torch

from ..config import adapter, load, read, save
from ..interventions.patch import heads as head_patch, same_logits
from ..tasks import formula as formula_task
from ..tasks import table as table_task
from ..tasks import text as text_task

TASKS = dict(text=text_task, table=table_task, formula=formula_task)


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf8")
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _load_task_dataset(cfg: dict, task: str) -> dict:
    key = f"{task}_dataset"
    if key in cfg:
        return cfg[key]
    path = cfg["datasets"][task]
    return load(Path(cfg["_config_dir"]) / path)


def prepare(cfg: dict) -> list[dict]:
    root = Path(cfg["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    study = cfg["study"]
    styles = study["styles"]
    limits = study.get("limits", {})
    seed = cfg["seed"]

    all_samples = []
    for task in study["tasks"]:
        ds = _load_task_dataset(cfg, task)
        task_styles = styles[task] if isinstance(styles, dict) else styles
        built = TASKS[task].build_samples(
            ds,
            root,
            styles=list(task_styles),
            limit=limits.get(task),
            seed=seed,
        )
        all_samples.extend(built)

    save(root / "manifest.json", all_samples)
    save(root / "design.json", {k: v for k, v in cfg.items() if k != "_config_dir"})
    return all_samples


def _first_divergence(a, prefix: str, prior_str: str, visible_str: str):
    """Find the first diverging token IDs (prior_id, visible_id) given prefix + candidates."""
    base = a.encode(prefix) if prefix else []
    p_ids = a.encode(prefix + prior_str)
    v_ids = a.encode(prefix + visible_str)
    # Walk from start of base (or common prefix of p_ids and v_ids)
    k = 0
    while k < len(p_ids) and k < len(v_ids) and p_ids[k] == v_ids[k]:
        k += 1
    if k >= len(p_ids) or k >= len(v_ids):
        return None
    common = p_ids[:k]
    return dict(
        prefix_ids=common,
        prior_id=p_ids[k],
        visible_id=v_ids[k],
        prior_token=a.processor.decode([p_ids[k]]),
        visible_token=a.processor.decode([v_ids[k]]),
        prior_len=len(p_ids) - len(base),
        visible_len=len(v_ids) - len(base),
    )


def _resolve_formula_prefix(sample: dict, normal_raw: str | None) -> tuple[str, str, str] | None:
    """Derive in-distribution LaTeX prefix immediately before the target token from normal output."""
    vis_tok = sample.get("visible_target", "")
    pri_tok = sample.get("prior_target", "")
    if not vis_tok or not pri_tok or vis_tok == pri_tok:
        return None
    if normal_raw:
        # Use visible/prior markers to locate the exact occurrence inside model's own normal LaTeX
        pri_m = sample["meta"]["prior_marker"]
        # Try matching stripped-whitespace marker directly or with braces around single char
        cand_patterns = [pri_m]
        cand_patterns.append(re.sub(r"([_^])([A-Za-z0-9])", r"\1{\2}", pri_m))
        for pat in cand_patterns:
            pos = normal_raw.find(pat)
            if pos >= 0:
                inner = pat.rfind(pri_tok)
                if inner >= 0:
                    prefix = normal_raw[: pos + inner]
                    return prefix, pri_tok, vis_tok
    pref = sample.get("prefix_gt", "")
    if pref:
        return pref, pri_tok, vis_tok
    return None


def behavior(cfg: dict) -> list[dict]:
    root = Path(cfg["output_root"])
    samples = read(root / "manifest.json")
    pred_dir = root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    a = adapter(cfg["model"])
    info = a.info()
    if not info["frozen"]:
        raise RuntimeError("Target weights must be frozen")
    save(root / "model_info.json", info)

    max_tokens = cfg["study"].get("max_new_tokens", dict(text=256, table=512, formula=160))
    rows = []
    for idx, s in enumerate(samples):
        sid = s["sample_id"]
        pfile = pred_dir / f"{sid}.json"
        if pfile.exists():
            rec = read(pfile)
            raw = rec["raw"]
            truncated = rec["truncated"]
        else:
            img = Image.open(root / s["image"]).convert("RGB")
            prep = a.prepare(img, s["target_box"], task=s["task"])
            raw = a.generate(prep, max_new_tokens=max_tokens.get(s["task"], 256))
            truncated = bool(prep.meta.get("truncated", False))
            save(pfile, dict(sample_id=sid, raw=raw, truncated=truncated))

        scored = TASKS[s["task"]].score(s, raw)
        # BPE token asymmetry metadata (for text and table lexical targets)
        pri_toks = a.encode(s["prior_target"]) if s["prior_target"] else []
        vis_toks = a.encode(s["visible_target"]) if s["visible_target"] else []
        bpe_merged = (len(pri_toks) == 1 and len(vis_toks) > 1)
        rows.append(
            dict(
                sample_id=sid,
                family_id=s["family_id"],
                split=s["split"],
                task=s["task"],
                subtask=s["subtask"],
                prior_level=s["prior_level"],
                condition=s["condition"],
                style=s["style"],
                status=scored["status"],
                exact=scored["exact"],
                truncated=truncated,
                prior_target=s["prior_target"],
                visible_target=s["visible_target"],
                prior_ntok=len(pri_toks),
                visible_ntok=len(vis_toks),
                bpe_merged=bpe_merged,
                observed=scored.get("observed", ""),
                raw=raw,
            )
        )
        if (idx + 1) % 30 == 0 or scored["status"] == "restored":
            print(f"[{idx+1}/{len(samples)}] {sid:36s} -> {scored['status']:10s} | obs={str(scored.get('observed',''))[:32]}")

    _write_csv(root / "behavior.csv", rows)
    report(cfg)
    return rows


def _zero_heads_edit(a, layer: int, head_ids: list[int], cache: dict) -> dict:
    spec = a.head_spec(layer)
    h = cache[f"head.{layer}"].clone()
    for hid in head_ids:
        h[:, spec.span(hid)] = 0
    return {f"head.{layer}": h}


def _scale_heads_edit(a, layer: int, head_ids: list[int], scale: float, cache: dict) -> dict:
    spec = a.head_spec(layer)
    h = cache[f"head.{layer}"].clone()
    for hid in head_ids:
        h[:, spec.span(hid)] *= scale
    return {f"head.{layer}": h}


def mechanism(cfg: dict) -> dict:
    """Measure continuous 2x2 logit margins (beta_V, beta_P, gamma) and run L12 cross-task interventions."""
    root = Path(cfg["output_root"])
    samples = read(root / "manifest.json")
    by_id = {s["sample_id"]: s for s in samples}
    pred_dir = root / "predictions"

    a = adapter(cfg["model"])
    study = cfg["study"]
    mech = study.get("mechanism", {})
    layer = int(mech.get("layer", 12))
    visual_heads = list(mech.get("visual_heads", [4, 13, 12]))
    prior_heads = list(mech.get("prior_heads", [0, 5, 11]))
    primary_v = visual_heads[0]
    n_heads = a.head_spec(layer).count
    excluded = set(visual_heads + prior_heads)
    rng = random.Random(cfg["seed"] + layer)
    pool = [i for i in range(n_heads) if i not in excluded]
    rand_heads = sorted(rng.sample(pool, min(len(visual_heads), len(pool))))

    # Cache normal predictions for formula prefix resolution
    normal_raws = {}
    for s in samples:
        if s["condition"] == "normal":
            pf = pred_dir / f"{s['sample_id']}.json"
            if pf.exists():
                normal_raws[s["sample_id"]] = read(pf)["raw"]

    # 1. Compute continuous teacher-forced margins on clear (and degraded) samples across all 3 tasks
    margin_rows = []
    margin_index = {}  # (family_id, prior_level, condition, style) -> margin
    patch_rows = []

    mech_styles = set(mech.get("styles", ["clear", "small", "lblur", "tiny_blur"]))
    patch_limit_per_task = int(mech.get("patch_per_task", 12))
    patched_counts = {t: 0 for t in study["tasks"]}

    # Track behavior status to prioritize restored & clear samples for patching
    beh_status = {}
    beh_csv = root / "behavior.csv"
    if beh_csv.exists():
        with beh_csv.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                beh_status[r["sample_id"]] = r["status"]

    # Helper to prepare sample with exact token prefix
    def prepare_for_margin(s):
        norm_s = by_id.get(s["pair_normal_id"])
        norm_raw = normal_raws.get(s["pair_normal_id"])
        if s["task"] == "formula":
            # Use the perturbed pair's visible/prior tokens even when evaluating normal image
            ref = s if s["condition"] == "perturbed" else None
            if ref is None:
                # Find any perturbed sibling of this normal sample
                for cand in samples:
                    if cand["pair_normal_id"] == s["sample_id"] and cand["condition"] == "perturbed":
                        ref = cand
                        break
            if ref is None:
                return None
            resolved = _resolve_formula_prefix(ref, norm_raw)
            if resolved is None:
                return None
            pref_str, pri_str, vis_str = resolved
        else:
            ref = s if s["condition"] == "perturbed" else None
            if ref is None:
                for cand in samples:
                    if cand["pair_normal_id"] == s["sample_id"] and cand["condition"] == "perturbed":
                        ref = cand
                        break
            if ref is None or ref["subtask"] in ("struct_colspan", "struct_empty"):
                return None
            pref_str = s["prefix_gt"]
            pri_str = ref["prior_target"]
            vis_str = ref["visible_target"]

        div = _first_divergence(a, pref_str, pri_str, vis_str)
        if div is None:
            return None
        img = Image.open(root / s["image"]).convert("RGB")
        base_prep = a.prepare(img, s["target_box"], task=s["task"])
        prep = a.append_ids(base_prep, div["prefix_ids"]) if div["prefix_ids"] else base_prep
        return prep, div

    # Order samples so restored perturbed samples are prioritized for patching
    def sort_key(s):
        st = beh_status.get(s["sample_id"], "")
        return (
            0 if s["condition"] == "normal" else 1,
            0 if st == "restored" else 1,
            0 if s["prior_level"] == "strong" else 1,
            0 if s["style"] == "clear" else 1,
            s["sample_id"],
        )

    for s in sorted(samples, key=sort_key):
        if s["style"] not in mech_styles:
            continue
        if s["subtask"] in ("struct_colspan", "struct_empty"):
            continue
        ready = prepare_for_margin(s)
        if ready is None:
            continue
        prep, div = ready
        pid, vid = div["prior_id"], div["visible_id"]
        sites = [
            f"head.{layer}",
            f"attn.{layer}",
            f"value.{layer}",
            f"weights.{layer}",
            "projector",
        ]
        res = a.forward(prep, capture=sites)
        z = res.logits
        margin = float(z[pid] - z[vid])
        z_txt = a.text_only(prep, task=s["task"])
        txt_margin = float(z_txt[pid] - z_txt[vid])
        top_tok = a.processor.decode([int(z.argmax())])
        h4_mass = float(res.cache[f"weights.{layer}"][primary_v, list(prep.mapping.target)].float().sum())

        margin_index[(s["family_id"], s["prior_level"], s["condition"], s["style"])] = margin
        margin_rows.append(
            dict(
                sample_id=s["sample_id"],
                family_id=s["family_id"],
                split=s["split"],
                task=s["task"],
                subtask=s["subtask"],
                prior_level=s["prior_level"],
                condition=s["condition"],
                style=s["style"],
                behavior_status=beh_status.get(s["sample_id"], ""),
                prior_token=div["prior_token"],
                visible_token=div["visible_token"],
                margin=round(margin, 4),
                text_only_margin=round(txt_margin, 4),
                top_token=top_tok,
                h4_target_mass=round(h4_mass, 4),
            )
        )

        # Run cross-task L12 causal interventions on perturbed strong-prior samples (up to budget per task)
        if (
            s["condition"] == "perturbed"
            and s["prior_level"] == "strong"
            and patched_counts[s["task"]] < patch_limit_per_task
        ):
            patched_counts[s["task"]] += 1
            base_cache = res.cache
            # Self-patch sham check
            sham = a.forward(prep, edits={f"head.{layer}": base_cache[f"head.{layer}"]}).logits
            same_logits(z, sham, a.atol)

            interventions = [
                ("zero_v_primary", _zero_heads_edit(a, layer, [primary_v], base_cache)),
                ("zero_v_group", _zero_heads_edit(a, layer, visual_heads, base_cache)),
                ("boost_v_group_1.5x", _scale_heads_edit(a, layer, visual_heads, 1.5, base_cache)),
                ("zero_p_group", _zero_heads_edit(a, layer, prior_heads, base_cache)),
                ("zero_rand_group", _zero_heads_edit(a, layer, rand_heads, base_cache)),
            ]

            # Add donor visual patching (from paired normal clear image) when grid & query match
            norm_s = by_id.get(s["pair_normal_id"])
            donor_ready = prepare_for_margin(norm_s) if norm_s and s["style"] == "clear" else None
            if donor_ready is not None:
                d_prep, _ = donor_ready
                if (
                    d_prep.mapping.grid == prep.mapping.grid
                    and d_prep.mapping.target == prep.mapping.target
                ):
                    d_res = a.forward(d_prep, capture=sites)
                    d_cache = d_res.cache
                    interventions.append(
                        ("donor_visual_attn12", {f"attn.{layer}": d_cache[f"attn.{layer}"]})
                    )
                    interventions.append(
                        (
                            "donor_visual_h4",
                            {
                                f"head.{layer}": head_patch(
                                    a.head_spec(layer), [primary_v], d_cache[f"head.{layer}"]
                                )
                            },
                        )
                    )
                    interventions.append(
                        (
                            "donor_visual_h4_fixed_v",
                            {
                                f"head.{layer}": a.value_patch(
                                    layer, primary_v, prep, d_cache, base_cache
                                )
                            },
                        )
                    )

            for method, edits in interventions:
                out_z = a.forward(prep, edits=edits).logits
                new_m = float(out_z[pid] - out_z[vid])
                patch_rows.append(
                    dict(
                        sample_id=s["sample_id"],
                        family_id=s["family_id"],
                        split=s["split"],
                        task=s["task"],
                        subtask=s["subtask"],
                        style=s["style"],
                        behavior_status=beh_status.get(s["sample_id"], ""),
                        layer=layer,
                        method=method,
                        base_margin=round(margin, 4),
                        new_margin=round(new_m, 4),
                        delta=round(new_m - margin, 4),
                        base_top=top_tok,
                        new_top=a.processor.decode([int(out_z.argmax())]),
                        flipped_to_faithful=(margin > 0 and new_m < 0),
                        flipped_to_prior=(margin < 0 and new_m > 0),
                    )
                )

    # 2. Compute 2x2 factorial (beta_V, beta_P, gamma) for every family with strong & weak clear pairs
    # Convention: L(V, P) = z(prior) - z(visible); V=normal vs perturbed, P=strong vs weak
    # beta_V = 0.5 * [(L(norm,strong) - L(pert,strong)) + (L(norm,weak) - L(pert,weak))]
    # beta_P = 0.5 * [(L(norm,strong) - L(norm,weak)) + (L(pert,strong) - L(pert,weak))]
    factor_rows = []
    seen_families = sorted({(s["family_id"], s["task"], s["subtask"], s["split"]) for s in samples})
    for fid, task, subtask, split in seen_families:
        l_ns = margin_index.get((fid, "strong", "normal", "clear"))
        l_ps = margin_index.get((fid, "strong", "perturbed", "clear"))
        l_nw = margin_index.get((fid, "weak", "normal", "clear"))
        l_pw = margin_index.get((fid, "weak", "perturbed", "clear"))
        if None not in (l_ns, l_ps, l_nw, l_pw):
            beta_v = 0.5 * ((l_ns - l_ps) + (l_nw - l_pw))
            beta_p = 0.5 * ((l_ns - l_nw) + (l_ps - l_pw))
            gamma = (l_ns - l_ps) - (l_nw - l_pw)
            factor_rows.append(
                dict(
                    family_id=fid,
                    task=task,
                    subtask=subtask,
                    split=split,
                    L_norm_strong=round(l_ns, 4),
                    L_pert_strong=round(l_ps, 4),
                    L_norm_weak=round(l_nw, 4),
                    L_pert_weak=round(l_pw, 4),
                    beta_V=round(beta_v, 4),
                    beta_P=round(beta_p, 4),
                    gamma=round(gamma, 4),
                )
            )

    _write_csv(root / "margins.csv", margin_rows)
    _write_csv(root / "factors_2x2.csv", factor_rows)
    _write_csv(root / "cross_task_patch.csv", patch_rows)
    report(cfg)
    return dict(
        margins=len(margin_rows),
        factors_2x2=len(factor_rows),
        patches=len(patch_rows),
        rand_heads=rand_heads,
    )


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def report(cfg: dict) -> str:
    root = Path(cfg["output_root"])
    lines = ["# 跨任务忠实性实验摘要（Text · Table · Formula）\n"]

    beh_csv = root / "behavior.csv"
    if beh_csv.exists():
        with beh_csv.open(encoding="utf8") as f:
            beh = list(csv.DictReader(f))
        lines.append("## 1. 行为结果（按任务 × 先验强度 × 视觉条件）\n")
        lines.append("| 任务 | 先验 | 样式 | 样本数 | 忠实 | 改写 (SRR) | 其他/未对齐 |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        groups = {}
        for r in beh:
            if r["condition"] != "perturbed":
                continue
            key = (r["task"], r["prior_level"], r["style"])
            groups.setdefault(key, []).append(r)
        for (task, plevel, style), items in sorted(groups.items()):
            n = len(items)
            faith = sum(x["status"] == "faithful" for x in items)
            rest = sum(x["status"] == "restored" for x in items)
            other = n - faith - rest
            lines.append(
                f"| {task} | {plevel} | {style} | {n} | {faith} | {rest} ({100*rest/n:.1f}%) | {other} |"
            )

        lines.append("\n### 按子任务细分（强先验扰动样本汇总）\n")
        lines.append("| 任务 | 子任务 | 样本数 | 忠实 | 改写 (SRR) | 其他 |")
        lines.append("|---|---|---:|---:|---:|---:|")
        subgroups = {}
        for r in beh:
            if r["condition"] == "perturbed" and r["prior_level"] == "strong":
                subgroups.setdefault((r["task"], r["subtask"]), []).append(r)
        for (task, sub), items in sorted(subgroups.items()):
            n = len(items)
            faith = sum(x["status"] == "faithful" for x in items)
            rest = sum(x["status"] == "restored" for x in items)
            lines.append(
                f"| {task} | {sub} | {n} | {faith} | {rest} ({100*rest/n:.1f}%) | {n - faith - rest} |"
            )

        # Normal sanity
        norm_by_task = {}
        for r in beh:
            if r["condition"] == "normal":
                norm_by_task.setdefault(r["task"], []).append(r)
        lines.append("\n- 正常清晰基线通过率：" + "；".join(
            f"{t} {sum(x['status']=='normal_ok' for x in xs)}/{len(xs)}"
            for t, xs in sorted(norm_by_task.items())
        ) + "\n")

    fac_csv = root / "factors_2x2.csv"
    if fac_csv.exists() and fac_csv.stat().st_size > 0:
        with fac_csv.open(encoding="utf8") as f:
            facs = list(csv.DictReader(f))
        if facs:
            lines.append("## 2. 跨任务 2×2 正交分解（清晰图连续 Logit Margin）\n")
            lines.append("| 任务 | 独立家族数 | 均值 β_V (视觉敏感度) | 均值 β_P (先验敏感度) | 均值 γ (交互) | 强先验冲突均值 M |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            by_t = {}
            for r in facs:
                by_t.setdefault(r["task"], []).append(r)
            for t, items in sorted(by_t.items()):
                bv = _mean([float(x["beta_V"]) for x in items])
                bp = _mean([float(x["beta_P"]) for x in items])
                gm = _mean([float(x["gamma"]) for x in items])
                mp = _mean([float(x["L_pert_strong"]) for x in items])
                lines.append(f"| {t} | {len(items)} | {bv:+.3f} | {bp:+.3f} | {gm:+.3f} | {mp:+.3f} |")
            lines.append("")

    patch_csv = root / "cross_task_patch.csv"
    if patch_csv.exists() and patch_csv.stat().st_size > 0:
        with patch_csv.open(encoding="utf8") as f:
            patches = list(csv.DictReader(f))
        if patches:
            lines.append("## 3. Layer 12 跨任务因果干预（同一套头组在 Text / Table / Formula 上的 Δ Margin）\n")
            lines.append("注：正 Δ 表示更偏向先验改写，负 Δ 表示更偏向忠实视觉证据。\n")
            lines.append("| 任务 | 干预方法 | 样本数 | 平均 Δ Margin | 翻回忠实数 | 翻向先验数 |")
            lines.append("|---|---|---:|---:|---:|---:|")
            pg = {}
            for r in patches:
                pg.setdefault((r["task"], r["method"]), []).append(r)
            for (t, m), items in sorted(pg.items()):
                avg_d = _mean([float(x["delta"]) for x in items])
                f2f = sum(x["flipped_to_faithful"] == "True" for x in items)
                f2p = sum(x["flipped_to_prior"] == "True" for x in items)
                lines.append(f"| {t} | {m} | {len(items)} | {avg_d:+.3f} | {f2f} | {f2p} |")
            lines.append("")

    md = "\n".join(lines) + "\n"
    (root / "summary.md").write_text(md, encoding="utf8")
    return md


def run(cfg: dict, mode: str):
    if mode == "prepare":
        return prepare(cfg)
    if mode == "behavior":
        return behavior(cfg)
    if mode == "mechanism":
        return mechanism(cfg)
    if mode == "prior-scan":
        from . import prior_scan

        return prior_scan.run(cfg)
    if mode == "l13-dissect":
        from . import l13_dissect

        return l13_dissect.run(cfg)
    if mode == "report":
        return report(cfg)
    if mode == "all":
        prepare(cfg)
        behavior(cfg)
        return mechanism(cfg)
    raise ValueError(f"Unknown cross-task mode: {mode}")
