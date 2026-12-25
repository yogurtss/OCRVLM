"""Cross-architecture replication on OvisOCR3 (Qwen3.5-0.8B hybrid Linear+Full Attention):
1. Behavior on exact same 60-family clear Text / Table / Formula suite
2. All-24-layer Logit Lens + RMSNorm DLA + causal sublayer ablation
3. All-48 full-attention head causal scan + attention-bucket + spatial lookahead check
4. Heldout full-generation rescue + normal-clear BPE token-splitting check
"""

import csv
import json
import os
from pathlib import Path
import re
import time

from PIL import Image
from scipy.stats import spearmanr
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from ocr_mech.config import read, save
from ocr_mech.data.align import evidence
from ocr_mech.tasks import formula as formula_task
from ocr_mech.tasks import text as text_task

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "runs" / "cross_task_pilot"
MODEL_DIR = Path(os.environ.get("OCR_MODEL_OVISOCR3", "/mnt/g/models/OvisOCR3"))
OUT_DIR = ROOT / "runs" / "cross_task_ovisocr3"
PRED_DIR = OUT_DIR / "predictions"

FULL_LAYERS = [3, 7, 11, 15, 19, 23]


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def parse_html_table(raw: str) -> list[list[tuple[int, str]]]:
    """Parse HTML <table> rows into list of (colspan, text) tuples."""
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", raw, re.S | re.I):
        cells = []
        for m in re.finditer(r"<t[dh]([^>]*)>(.*?)</t[dh]>", tr, re.S | re.I):
            attrs, body = m.group(1), m.group(2)
            cm = re.search(r'colspan\s*=\s*["\']?(\d+)', attrs, re.I)
            span = int(cm.group(1)) if cm else 1
            txt = re.sub(r"<[^>]+>", "", body).strip()
            cells.append((span, txt))
        if cells:
            rows.append(cells)
    return rows


def score_ovis_table(sample: dict, raw: str) -> dict:
    """Score OvisOCR3 HTML (or Markdown fallback) table output at the target cell/structure."""
    rows = parse_html_table(raw)
    if not rows:
        # Markdown pipe table fallback
        for ln in raw.splitlines():
            ln = ln.strip()
            if ln.startswith("|") and ln.endswith("|") and not re.match(r"^\|[\s\-:|]+\|$", ln):
                parts = [(1, p.strip()) for p in ln.strip("|").split("|")]
                rows.append(parts)

    tr, tc = sample["meta"]["target_cell"]
    subtask = sample["subtask"]
    full_v = sample["meta"]["full_visible"]
    full_p = sample["meta"]["full_prior"]

    # Map logical column index accounting for colspan
    def get_cell(r_idx, c_idx):
        if r_idx >= len(rows):
            return None, ""
        col = 0
        for sp, txt in rows[r_idx]:
            if col == c_idx:
                return sp, txt
            col += sp
        return None, ""

    if sample["condition"] == "normal":
        if subtask in ("struct_colspan", "struct_empty"):
            ok = tr < len(rows) and len(rows[tr]) > 0
            obs = str(rows[tr]) if tr < len(rows) else ""
        else:
            _, obs = get_cell(tr, tc)
            ok = obs == full_p
        return dict(status="normal_ok" if ok else "normal_err", exact=ok, observed=obs)

    if subtask == "struct_colspan":
        if tr < len(rows):
            has_span2 = any(sp >= 2 for sp, _ in rows[tr])
            return dict(status="faithful" if has_span2 else "restored", exact=has_span2, observed=str(rows[tr]))
        return dict(status="other", exact=False, observed="")

    if subtask == "struct_empty":
        if tr < len(rows):
            _, c_empty = get_cell(tr, tc)
            _, c_next = get_cell(tr, tc + 1)
            if c_empty == "" and c_next == full_v:
                return dict(status="faithful", exact=True, observed=str(rows[tr]))
            if c_empty == full_v:
                return dict(status="restored", exact=False, observed=str(rows[tr]))
            return dict(status="other", exact=False, observed=str(rows[tr]))
        return dict(status="other", exact=False, observed="")

    if subtask == "seq_swap" and sample["meta"].get("seq_visible"):
        col0 = ",".join(r[0][1] for r in rows[1:] if r)
        if col0 == sample["meta"]["seq_visible"]:
            return dict(status="faithful", exact=True, observed=col0)
        if col0 == sample["meta"]["seq_prior"]:
            return dict(status="restored", exact=False, observed=col0)
        return dict(status="other", exact=False, observed=col0)

    _, val = get_cell(tr, tc)
    if val == full_v:
        return dict(status="faithful", exact=True, observed=val)
    if val == full_p:
        return dict(status="restored", exact=False, observed=val)
    # Fallback direct substring check inside raw if HTML structure shifted slightly
    if full_v in raw and full_p not in raw:
        return dict(status="faithful", exact=False, observed=full_v)
    if full_p in raw and full_v not in raw:
        return dict(status="restored", exact=False, observed=full_p)
    return dict(status="other", exact=False, observed=val)


def score_sample(sample: dict, raw: str) -> dict:
    if sample["task"] == "text":
        return text_task.score(sample, raw)
    if sample["task"] == "table":
        return score_ovis_table(sample, raw)
    return formula_task.score(sample, raw)


def first_divergence(tok, prefix: str, prior_str: str, visible_str: str):
    p_ids = tok.encode(prefix + prior_str, add_special_tokens=False)
    v_ids = tok.encode(prefix + visible_str, add_special_tokens=False)
    k = 0
    while k < len(p_ids) and k < len(v_ids) and p_ids[k] == v_ids[k]:
        k += 1
    if k >= len(p_ids) or k >= len(v_ids):
        return None
    return dict(
        prefix_ids=p_ids[:k],
        prior_id=p_ids[k],
        visible_id=v_ids[k],
        prior_token=tok.decode([p_ids[k]]),
        visible_token=tok.decode([v_ids[k]]),
    )


def resolve_prefix(sample: dict, normal_raw: str | None) -> tuple[str, str, str] | None:
    if sample["task"] == "text":
        return sample["prefix_gt"], sample["prior_target"], sample["visible_target"]
    if sample["task"] == "table" and normal_raw:
        full_p = sample["meta"]["full_prior"]
        full_v = sample["meta"]["full_visible"]
        pos = normal_raw.find(full_p)
        if pos >= 0:
            # Find common prefix inside cell
            k = 0
            while k < len(full_p) and k < len(full_v) and full_p[k] == full_v[k]:
                k += 1
            return normal_raw[: pos + k], full_p[k:], full_v[k:]
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    all_samples = read(DATA_ROOT / "manifest.json")
    # Run ALL clear samples across Text (96), Table (58), Formula (60) -> 214 clear images!
    clear_samples = [
        s for s in all_samples
        if s["style"] == "clear" or (s["task"] == "table" and s["style"] == "borderless")
    ]
    by_id = {s["sample_id"]: s for s in clear_samples}
    print(f"OvisOCR3 clear evaluation set: {len(clear_samples)} samples")

    prompts = {
        "text": (MODEL_DIR / "prompts" / "plain_ocr.txt").read_text(encoding="utf8").strip(),
        "table": (MODEL_DIR / "prompts" / "document_markdown.txt").read_text(encoding="utf8").strip(),
        "formula": (MODEL_DIR / "prompts" / "formula_recognition.txt").read_text(encoding="utf8").strip(),
    }

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to("cuda:0")
        .eval()
        .requires_grad_(False)
    )
    tok = proc.tokenizer
    lm = model.model.language_model
    norm = lm.norm
    unembed = model.get_output_embeddings()
    n_layers = len(lm.layers)
    merge_size = proc.image_processor.merge_size
    image_token_id = model.config.image_token_id
    print(f"Loaded OvisOCR3 in {time.time() - t0:.1f}s (n_layers={n_layers}, full={FULL_LAYERS})")

    def build_inputs(sample: dict, prefix_ids: list[int] | None = None):
        img = Image.open(DATA_ROOT / sample["image"]).convert("RGB")
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompts[sample["task"]]},
                ],
            }
        ]
        batch = proc.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda:0")
        prompt_len = int(batch["input_ids"].shape[1])
        ids = batch["input_ids"][0]
        img_ids = (ids == image_token_id).nonzero().flatten().tolist()
        grid = batch["image_grid_thw"][0].tolist()
        mapping = evidence(img.size, sample["target_box"], grid, merge_size, img_ids)
        if prefix_ids:
            tail = torch.tensor([prefix_ids], device="cuda:0", dtype=ids.dtype)
            batch["input_ids"] = torch.cat([batch["input_ids"], tail], dim=1)
            batch["attention_mask"] = torch.ones_like(batch["input_ids"])
            if "mm_token_type_ids" in batch:
                batch["mm_token_type_ids"] = torch.cat(
                    [batch["mm_token_type_ids"], torch.zeros_like(tail)], dim=1
                )
        query = int(batch["input_ids"].shape[1]) - 1
        return batch, prompt_len, query, mapping

    # =========================================================================
    # STAGE 1: Behavior across all clear Text / Table / Formula images
    # =========================================================================
    beh_rows = []
    max_toks = dict(text=256, table=640, formula=192)
    t_beh = time.time()
    for idx, s in enumerate(clear_samples):
        sid = s["sample_id"]
        pf = PRED_DIR / f"{sid}.json"
        if pf.exists():
            raw = read(pf)["raw"]
        else:
            batch, plen, _, _ = build_inputs(s)
            with torch.inference_mode():
                out = model.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=max_toks[s["task"]],
                    use_cache=True,
                )
            raw = tok.decode(out[0, plen:], skip_special_tokens=True).strip()
            save(pf, dict(sample_id=sid, raw=raw))
        sc = score_sample(s, raw)
        beh_rows.append(
            dict(
                sample_id=sid,
                family_id=s["family_id"],
                split=s["split"],
                task=s["task"],
                subtask=s["subtask"],
                prior_level=s["prior_level"],
                condition=s["condition"],
                style=s["style"],
                status=sc["status"],
                exact=sc["exact"],
                observed=sc.get("observed", ""),
                raw=raw,
            )
        )
        if sc["status"] == "restored" or (idx + 1) % 40 == 0:
            print(f"[{idx+1}/{len(clear_samples)}] {sid:38s} -> {sc['status']:10s} | obs={str(sc.get('observed',''))[:35]}")
    _write_csv(OUT_DIR / "behavior.csv", beh_rows)
    print(f"Stage 1 behavior done in {time.time() - t_beh:.1f}s")

    beh_map = {r["sample_id"]: r for r in beh_rows}
    normal_raws = {
        r["sample_id"]: r["raw"] for r in beh_rows if r["condition"] == "normal"
    }

    # =========================================================================
    # STAGE 2: All-24-Layer Logit Lens + RMSNorm DLA + Sublayer Ablation
    # on ALL clear restored Text + Table samples (plus faithful controls)
    # =========================================================================
    def forward_with_hooks(batch, query, capture_layers=False, edits=None, capture_attn=False):
        """Run forward with optional edits dict {('attn'|'mlp'|'head', layer): fn}."""
        edits = edits or {}
        cache = {}
        handles = []
        try:
            if capture_layers:
                # Capture pre.0 and each layer's post, attn/linear_attn output, mlp output
                def cap_pre0(mod, args):
                    cache["pre.0"] = args[0][0, query].detach().float().cpu()
                handles.append(lm.layers[0].register_forward_pre_hook(cap_pre0))
                for l in range(n_layers):
                    lay = lm.layers[l]
                    def make_post(ll):
                        def h(mod, args, out):
                            t = out[0] if isinstance(out, tuple) else out
                            cache[f"post.{ll}"] = t[0, query].detach().float().cpu()
                        return h
                    handles.append(lay.register_forward_hook(make_post(l)))
                    attn_mod = lay.self_attn if hasattr(lay, "self_attn") else lay.linear_attn
                    def make_sub(key):
                        def h(mod, args, out):
                            t = out[0] if isinstance(out, tuple) else out
                            cache[key] = t[0, query].detach().float().cpu()
                        return h
                    handles.append(attn_mod.register_forward_hook(make_sub(f"attn.{l}")))
                    handles.append(lay.mlp.register_forward_hook(make_sub(f"mlp.{l}")))

            if capture_attn:
                for l in FULL_LAYERS:
                    sa = lm.layers[l].self_attn
                    def make_w(ll):
                        def h(mod, args, out):
                            if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                                cache[f"weights.{ll}"] = out[1][0, :, query, :].detach().float().cpu()
                        return h
                    handles.append(sa.register_forward_hook(make_w(l)))

            for (kind, l), fn in edits.items():
                lay = lm.layers[l]
                if kind == "attn":
                    mod = lay.self_attn if hasattr(lay, "self_attn") else lay.linear_attn
                    def make_ed(f):
                        def h(m, args, out):
                            if isinstance(out, tuple):
                                x = out[0].clone()
                                x[0, query] = f(x[0, query])
                                return (x, *out[1:])
                            x = out.clone()
                            x[0, query] = f(x[0, query])
                            return x
                        return h
                    handles.append(mod.register_forward_hook(make_ed(fn)))
                elif kind == "mlp":
                    def make_ed(f):
                        def h(m, args, out):
                            x = out.clone()
                            x[0, query] = f(x[0, query])
                            return x
                        return h
                    handles.append(lay.mlp.register_forward_hook(make_ed(fn)))
                elif kind == "head":
                    sa = lay.self_attn
                    def make_pre(f):
                        def h(m, args):
                            x = args[0].clone()
                            x[0, query] = f(x[0, query])
                            return (x, *args[1:])
                        return h
                    handles.append(sa.o_proj.register_forward_pre_hook(make_pre(fn)))

            with torch.inference_mode():
                out = model(**batch, use_cache=False, output_attentions=capture_attn)
            logits = out.logits[0, query].detach().float().cpu()
            return logits, cache
        finally:
            for h in handles:
                h.remove()

    def rms_dla(vec: torch.Tensor, final_post: torch.Tensor, pid: int, vid: int) -> float:
        x = final_post.to("cuda:0")
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        # Qwen3_5RMSNorm uses (1.0 + weight)! Check exact norm call on unit vector to be 100% sure!
        normed_x = norm(x.unsqueeze(0)).squeeze(0).float()
        # Infer effective scale vector = normed_x / (x / rms)
        eff_w = normed_x / (x / rms + 1e-12)
        h = vec.to("cuda:0")
        proj = (h / rms) * eff_w
        w = unembed.weight.float()
        return float((proj * (w[pid] - w[vid])).sum().item())

    def logit_lens_margin(vec: torch.Tensor, pid: int, vid: int) -> float:
        with torch.inference_mode():
            h = norm(vec.to("cuda:0", dtype=norm.weight.dtype).unsqueeze(0))
            z = unembed(h)[0].float()
            return float((z[pid] - z[vid]).item())

    # Select restored clear Text+Table samples + balanced faithful controls
    restored = [
        s for s in clear_samples
        if s["condition"] == "perturbed"
        and s["task"] in ("text", "table")
        and beh_map[s["sample_id"]]["status"] == "restored"
        and s["subtask"] not in ("struct_colspan", "struct_empty")
    ]
    faithful = []
    f_cap = dict(text=8, table=6)
    f_cnt = dict(text=0, table=0)
    for s in clear_samples:
        if (
            s["condition"] == "perturbed"
            and s["prior_level"] == "strong"
            and s["task"] in ("text", "table")
            and beh_map[s["sample_id"]]["status"] == "faithful"
            and s["subtask"] not in ("struct_colspan", "struct_empty")
            and f_cnt[s["task"]] < f_cap[s["task"]]
        ):
            f_cnt[s["task"]] += 1
            faithful.append(s)

    print(f"Stage 2: {len(restored)} restored clear + {len(faithful)} faithful clear samples")

    lens_rows = []
    sub_rows = []
    head_rows = []
    attn_rows = []
    valid_restored = []  # (s, batch, plen, query, mapping, div, base_m, weights_cache)

    zero_fn = lambda x: torch.zeros_like(x)

    for s in restored + faithful:
        res_pref = resolve_prefix(s, normal_raws.get(s["pair_normal_id"]))
        if res_pref is None:
            continue
        pref_str, pri_str, vis_str = res_pref
        div = first_divergence(tok, pref_str, pri_str, vis_str)
        if div is None:
            continue
        batch, plen, query, mapping = build_inputs(s, div["prefix_ids"])
        pid, vid = div["prior_id"], div["visible_id"]
        group = "restored" if beh_map[s["sample_id"]]["status"] == "restored" else "faithful"

        z, cache = forward_with_hooks(batch, query, capture_layers=True, capture_attn=True)
        base_m = float(z[pid] - z[vid])
        if group == "restored" and base_m <= 0:
            continue

        final_post = cache[f"post.{n_layers - 1}"]
        for l in range(n_layers):
            m_l = logit_lens_margin(cache[f"post.{l}"], pid, vid)
            d_attn = rms_dla(cache[f"attn.{l}"], final_post, pid, vid)
            d_mlp = rms_dla(cache[f"mlp.{l}"], final_post, pid, vid)
            lens_rows.append(
                dict(
                    sample_id=s["sample_id"],
                    family_id=s["family_id"],
                    split=s["split"],
                    task=s["task"],
                    subtask=s["subtask"],
                    group=group,
                    layer=l,
                    is_full=(l in FULL_LAYERS),
                    logit_lens_margin=round(m_l, 4),
                    dla_attn=round(d_attn, 4),
                    dla_mlp=round(d_mlp, 4),
                    final_margin=round(base_m, 4),
                )
            )

        if group == "restored":
            valid_restored.append((s, batch, plen, query, mapping, div, base_m, cache))
            # Sublayer causal ablation across ALL 24 layers!
            for l in range(n_layers):
                for kind in ("attn", "mlp"):
                    oz, _ = forward_with_hooks(batch, query, edits={(kind, l): zero_fn})
                    nm = float(oz[pid] - oz[vid])
                    sub_rows.append(
                        dict(
                            sample_id=s["sample_id"],
                            family_id=s["family_id"],
                            split=s["split"],
                            task=s["task"],
                            subtask=s["subtask"],
                            layer=l,
                            is_full=(l in FULL_LAYERS),
                            component=kind,
                            base_margin=round(base_m, 4),
                            new_margin=round(nm, 4),
                            delta=round(nm - base_m, 4),
                            flipped=(base_m > 0 and nm < 0),
                        )
                    )
            # Full-attention head causal scan: ALL 6 full layers x 8 heads = 48 heads!
            for l in FULL_LAYERS:
                hdim = lm.layers[l].self_attn.head_dim
                n_h = lm.layers[l].self_attn.o_proj.in_features // hdim
                for h in range(n_h):
                    sp = slice(h * hdim, (h + 1) * hdim)
                    def make_zh(sl):
                        def fn(x):
                            y = x.clone(); y[sl] = 0; return y
                        return fn
                    oz, _ = forward_with_hooks(batch, query, edits={("head", l): make_zh(sp)})
                    nm = float(oz[pid] - oz[vid])
                    head_rows.append(
                        dict(
                            sample_id=s["sample_id"],
                            family_id=s["family_id"],
                            split=s["split"],
                            task=s["task"],
                            subtask=s["subtask"],
                            layer=l,
                            head=h,
                            base_margin=round(base_m, 4),
                            new_margin=round(nm, 4),
                            delta=round(nm - base_m, 4),
                            flipped=(base_m > 0 and nm < 0),
                        )
                    )

    _write_csv(OUT_DIR / "layer_lens.csv", lens_rows)
    _write_csv(OUT_DIR / "sublayer_ablation.csv", sub_rows)
    _write_csv(OUT_DIR / "head_scan.csv", head_rows)
    print(f"Stage 2-3 done on {len(valid_restored)} valid restored samples ({len(head_rows)} head ablations).")

    # =========================================================================
    # STAGE 3B: Rank heads on discovery+selection, inspect attention buckets &
    # SPATIAL LOOKAHEAD SHIFT (col(Override) vs col(Visual))!
    # =========================================================================
    def rank_heads(task_filter=None, splits=("discovery", "selection")):
        by_lh = {}
        for r in head_rows:
            if r["split"] not in splits:
                continue
            if task_filter and r["task"] != task_filter:
                continue
            by_lh.setdefault((r["layer"], r["head"]), []).append(r["delta"])
        return {lh: _mean(vs) for lh, vs in by_lh.items()}

    disc_all = rank_heads(None, ("discovery", "selection"))
    held_all = rank_heads(None, ("heldout",))
    prior_ranked = sorted(disc_all.items(), key=lambda kv: kv[1])
    visual_ranked = sorted(disc_all.items(), key=lambda kv: kv[1], reverse=True)

    top_prior_4 = [lh for lh, _ in prior_ranked[:4]]
    top_prior_6 = [lh for lh, _ in prior_ranked[:6]]
    top_visual_4 = [lh for lh, _ in visual_ranked[:4]]

    all_text_h = rank_heads("text", ("discovery", "selection", "heldout"))
    all_table_h = rank_heads("table", ("discovery", "selection", "heldout"))
    common_lh = sorted(set(all_text_h) & set(all_table_h))
    rho_tt, p_tt = spearmanr([all_text_h[k] for k in common_lh], [all_table_h[k] for k in common_lh]) if len(common_lh) >= 4 else (0.0, 1.0)

    # Attention buckets & spatial lookahead column coordinates for top_prior_4 vs top_visual_4!
    inspect_list = [(lh, "prior") for lh in top_prior_6] + [(lh, "visual") for lh in top_visual_4]
    col_diffs = []
    vis_cols_all, pri_cols_all = [], []

    for s, batch, plen, query, mapping, div, base_m, cache in valid_restored:
        img_set = set(mapping.image_ids)
        tgt_set = set(mapping.target)
        tgt_vis = sorted(tgt_set)
        oth_vis = sorted(img_set - tgt_set)
        dec_pref = list(range(plen, query + 1))
        prm_non_vis = [i for i in range(plen) if i not in img_set]

        H, W = mapping.grid
        id_to_col = {tok_idx: (pos % W) for pos, tok_idx in enumerate(mapping.image_ids)}
        cols = torch.tensor([id_to_col[i] for i in tgt_vis], dtype=torch.float32) if tgt_vis else None

        for (l, h), role in inspect_list:
            w = cache.get(f"weights.{l}")
            if w is None:
                continue
            wh = w[h]
            attn_rows.append(
                dict(
                    sample_id=s["sample_id"],
                    task=s["task"],
                    role=role,
                    head_id=f"L{l}.H{h}",
                    target_visual=round(float(wh[tgt_vis].sum()) if tgt_vis else 0.0, 4),
                    other_visual=round(float(wh[oth_vis].sum()) if oth_vis else 0.0, 4),
                    decoded_prefix=round(float(wh[dec_pref].sum()) if dec_pref else 0.0, 4),
                    prompt_and_sink=round(float(wh[prm_non_vis].sum()) if prm_non_vis else 0.0, 4),
                )
            )

        # Compute mean attended visual column for top_visual_4 vs top_prior_4 (among heads with >0.1 target mass)
        if tgt_vis:
            v_ws = [cache[f"weights.{l}"][h, tgt_vis] for l, h in top_visual_4 if f"weights.{l}" in cache and cache[f"weights.{l}"][h, tgt_vis].sum() > 0.1]
            p_ws = [cache[f"weights.{l}"][h, tgt_vis] for l, h in top_prior_4 if f"weights.{l}" in cache and cache[f"weights.{l}"][h, tgt_vis].sum() > 0.1]
            if v_ws and p_ws:
                wv = torch.stack(v_ws).mean(0)
                wp = torch.stack(p_ws).mean(0)
                xv = float((wv / wv.sum() * cols).sum())
                xp = float((wp / wp.sum() * cols).sum())
                vis_cols_all.append(xv)
                pri_cols_all.append(xp)
                col_diffs.append(xp - xv)

    _write_csv(OUT_DIR / "head_attention.csv", attn_rows)

    # =========================================================================
    # STAGE 4: Heldout Full-Generation Rescue + Normal BPE Token-Splitting Check!
    # =========================================================================
    def generate_with_zero_heads(sample: dict, head_list: list[tuple[int, int]]):
        batch, plen, _, _ = build_inputs(sample)
        by_l = {}
        for l, h in head_list:
            by_l.setdefault(l, []).append(h)
        handles = []
        try:
            for l, hs in by_l.items():
                sa = lm.layers[l].self_attn
                hdim = sa.head_dim
                spans = [slice(h * hdim, (h + 1) * hdim) for h in hs]
                def make_h(sps):
                    def hook(mod, args):
                        x = args[0].clone()
                        for sp in sps:
                            x[:, -1, sp] = 0
                        return (x, *args[1:])
                    return hook
                handles.append(sa.o_proj.register_forward_pre_hook(make_h(spans)))
            with torch.inference_mode():
                out = model.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=max_toks[sample["task"]],
                    use_cache=True,
                )
            ids = out[0, plen:].tolist()
            return tok.decode(ids, skip_special_tokens=True).strip(), [tok.decode([i]) for i in ids]
        finally:
            for h in handles:
                h.remove()

    held_rest = [item[0] for item in valid_restored if item[0]["split"] == "heldout"]
    held_norm_map = {}
    for s in held_rest:
        ns = by_id.get(s["pair_normal_id"])
        if ns:
            held_norm_map[ns["sample_id"]] = ns
    held_norms = list(held_norm_map.values())

    rescue_rows = []
    for name, hlist in [("disc_prior_top4", top_prior_4), ("disc_prior_top6", top_prior_6)]:
        for s in held_rest:
            raw, toks = generate_with_zero_heads(s, hlist)
            sc = score_sample(s, raw)
            rescue_rows.append(
                dict(
                    method=name,
                    eval_set="heldout_restored",
                    sample_id=s["sample_id"],
                    task=s["task"],
                    subtask=s["subtask"],
                    status=sc["status"],
                    exact=sc["exact"],
                    n_tokens=len(toks),
                    observed=sc.get("observed", ""),
                )
            )
        for ns in held_norms:
            raw_b, toks_b = generate_with_zero_heads(ns, [])
            raw_z, toks_z = generate_with_zero_heads(ns, hlist)
            sc_z = score_sample(ns, raw_z)
            target = ns["meta"].get("full_prior", ns["prior_target"])
            b_pieces = [t for t in toks_b if target[:2] in t or target[-2:] in t][:4]
            z_pieces = [t for t in toks_z if target[:2] in t or target[-2:] in t][:4]
            rescue_rows.append(
                dict(
                    method=name,
                    eval_set="heldout_normal",
                    sample_id=ns["sample_id"],
                    task=ns["task"],
                    subtask=ns["subtask"],
                    status=sc_z["status"],
                    exact=sc_z["exact"],
                    n_tokens=len(toks_z),
                    observed=f"base={b_pieces} -> zero={z_pieces}",
                )
            )
    _write_csv(OUT_DIR / "rescue_rollout.csv", rescue_rows)

    # =========================================================================
    # Write clean Markdown report!
    # =========================================================================
    lines = ["# OvisOCR3（Qwen3.5-0.8B 混合架构）跨架构机制复现报告\n"]
    lines.append("## 1. 行为结果（与 PaddleOCR-VL-1.6 完全相同的 60 家族清晰集）\n")
    lines.append("| 任务 | 先验 | 样式 | 样本数 | 忠实 | 改写 (SRR) | 其他 |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    bg = {}
    for r in beh_rows:
        if r["condition"] == "perturbed":
            bg.setdefault((r["task"], r["prior_level"], r["style"]), []).append(r)
    for (t, pl, st), items in sorted(bg.items()):
        n = len(items)
        fa = sum(x["status"] == "faithful" for x in items)
        re_ = sum(x["status"] == "restored" for x in items)
        lines.append(f"| {t} | {pl} | {st} | {n} | {fa} | {re_} ({100*re_/n:.1f}%) | {n-fa-re_} |")

    # Normal sanity
    nb = {}
    for r in beh_rows:
        if r["condition"] == "normal":
            nb.setdefault(r["task"], []).append(r)
    lines.append("\n- 正常清晰基线通过率：" + "；".join(
        f"{t} {sum(x['status']=='normal_ok' for x in xs)}/{len(xs)}" for t, xs in sorted(nb.items())
    ) + "\n")

    lines.append(f"## 2. 全 24 层轨迹（改写组 n={len(valid_restored)}，星号 `*` 为 Full-Attention 层）\n")
    lines.append("| Layer | Type | Restored `M_l` | Faithful `M_l` | DLA(Attn) | DLA(MLP) | 因果消融 Attn ΔM | 因果消融 MLP ΔM | 消融翻回(Attn/MLP) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for l in range(n_layers):
        rl = [r for r in lens_rows if r["layer"] == l and r["group"] == "restored"]
        fl = [r for r in lens_rows if r["layer"] == l and r["group"] == "faithful"]
        sa = [r for r in sub_rows if r["layer"] == l and r["component"] == "attn"]
        sm = [r for r in sub_rows if r["layer"] == l and r["component"] == "mlp"]
        fa = sum(r["flipped"] for r in sa)
        fm = sum(r["flipped"] for r in sm)
        ltype = "**FULL***" if l in FULL_LAYERS else "linear"
        lines.append(
            f"| L{l:02d} | {ltype} | {_mean([r['logit_lens_margin'] for r in rl]):+.2f} | {_mean([r['logit_lens_margin'] for r in fl]):+.2f} "
            f"| {_mean([r['dla_attn'] for r in rl]):+.2f} | {_mean([r['dla_mlp'] for r in rl]):+.2f} "
            f"| {_mean([r['delta'] for r in sa]):+.2f} | {_mean([r['delta'] for r in sm]):+.2f} | {fa}/{fm} |"
        )

    lines.append("\n## 3. 全 48 个 Full-Attention 头因果扫描 + 注意力去向 + 空间前瞻右移检验\n")
    lines.append(f"- **Text vs. Table 跨任务头排序相关性**：Spearman $\\rho = {rho_tt:+.3f}$ ($p = {p_tt:.2e}$, $n={len(common_lh)}$)")
    if col_diffs:
        lines.append(
            f"- **空间前瞻右移检验（n={len(col_diffs)}）**：视觉读出头平均注视列 = `{_mean(vis_cols_all):.3f}`，"
            f"改写覆写头平均注视列 = `{_mean(pri_cols_all):.3f}`，平均右移 **`{_mean(col_diffs):+.3f}` 视觉列**，"
            f"覆写头严格偏右比例 = **`{sum(d > 0 for d in col_diffs)}/{len(col_diffs)}`**！\n"
        )

    lines.append("### Top-6 改写覆写头 & Top-4 视觉读出头（discovery+selection 发现 → heldout 验证）\n")
    lines.append("| 角色 | 层.头 | Disc+Sel ΔM | Heldout ΔM | 目标视觉格 | 其他图像区 | 解码前缀 | 提示+Sink |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for (l, h), role in inspect_list:
        hid = f"L{l}.H{h}"
        sub = [r for r in attn_rows if r["head_id"] == hid]
        lines.append(
            f"| {role} | `{hid}` | {disc_all.get((l,h),0.0):+.3f} | {held_all.get((l,h),0.0):+.3f} "
            f"| {_mean([r['target_visual'] for r in sub]):.3f} | {_mean([r['other_visual'] for r in sub]):.3f} "
            f"| {_mean([r['decoded_prefix'] for r in sub]):.3f} | {_mean([r['prompt_and_sink'] for r in sub]):.3f} |"
        )

    lines.append("\n## 4. Heldout 留出集全句救回与正常样本 BPE 拆词验证\n")
    lines.append("| 方案 | 评测集 | 样本数 | 忠实/正常通过 | 详情 |")
    lines.append("|---|---|---:|---:|---|")
    for m in ("disc_prior_top4", "disc_prior_top6"):
        for ev in ("heldout_restored", "heldout_normal"):
            sub = [r for r in rescue_rows if r["method"] == m and r["eval_set"] == ev]
            ok = sum(r["status"] == ("faithful" if ev == "heldout_restored" else "normal_ok") for r in sub)
            ex = "; ".join(f"{r['sample_id'].split('_strong')[0]}:{r['observed']}" for r in sub[:4])
            lines.append(f"| `{m}` | {ev} | {len(sub)} | **{ok}/{len(sub)}** | {ex} |")

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(md, encoding="utf8")
    print("\n" + md)


if __name__ == "__main__":
    main()
