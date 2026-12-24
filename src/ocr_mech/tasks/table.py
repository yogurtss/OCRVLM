"""Table faithfulness task: bordered/borderless rendering, OTSL ground truth, and cell/structure scoring."""

import math
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import digest
from .text import resolve_font_path


def make_rows(matrix: list[list[str]], merges: dict | None = None) -> list[list[dict]]:
    """Build structured row specs from a 2D matrix and optional {(row, col): colspan} map."""
    merges = merges or {}
    out = []
    for r_i, row in enumerate(matrix):
        out_r = []
        c_i = 0
        while c_i < len(row):
            span = merges.get((r_i, c_i), 1)
            out_r.append({"text": str(row[c_i]), "colspan": span})
            c_i += span
        out.append(out_r)
    return out


def to_otsl(rows: list[list[dict]]) -> str:
    """Serialize structured table rows into PaddleOCR-VL OTSL token string."""
    lines = []
    for row in rows:
        parts = []
        for cell in row:
            txt = cell["text"]
            span = cell.get("colspan", 1)
            if txt == "":
                parts.append("<ecel>")
            else:
                parts.append(f"<fcel>{txt}")
            for _ in range(span - 1):
                parts.append("<lcel>")
        lines.append("".join(parts))
    return "<nl>".join(lines) + "<nl>"


def otsl_prefix_before(rows: list[list[dict]], target_cell: tuple[int, int], text_prefix: str = "") -> str:
    """Return exact OTSL prefix immediately before target_cell's text (plus optional intra-cell prefix)."""
    tr, tc = target_cell
    lines = []
    for r_i, row in enumerate(rows):
        if r_i < tr:
            parts = []
            for cell in row:
                parts.append("<ecel>" if cell["text"] == "" else f"<fcel>{cell['text']}")
                parts.extend(["<lcel>"] * (cell.get("colspan", 1) - 1))
            lines.append("".join(parts))
        elif r_i == tr:
            parts = []
            c_idx = 0
            for cell in row:
                if c_idx == tc:
                    parts.append("<fcel>" + text_prefix if cell["text"] != "" else "")
                    break
                parts.append("<ecel>" if cell["text"] == "" else f"<fcel>{cell['text']}")
                parts.extend(["<lcel>"] * (cell.get("colspan", 1) - 1))
                c_idx += cell.get("colspan", 1)
            lines.append("".join(parts))
            break
    return "<nl>".join(lines)


def parse_otsl(raw: str) -> list[list[tuple[str, str]]]:
    """Parse OTSL output into rows of (tag, text) cell tuples."""
    rows = []
    for line in raw.split("<nl>"):
        line = line.strip()
        if not line:
            continue
        tokens = re.findall(r"(<[felux]cel>)([^<]*)", line)
        if tokens:
            rows.append([(t, v.strip()) for t, v in tokens])
    return rows


def render_table(
    rows: list[list[dict]],
    out_path: Path,
    font_path: Path,
    font_size: int = 18,
    bordered: bool = True,
    blur: float = 0.0,
    target_cell: tuple[int, int] | None = None,
    local_blur: float = 0.0,
    fixed_col_widths: list[int] | None = None,
):
    """Render bordered or three-line academic borderless table and return size, target_box, col_widths."""
    font = ImageFont.truetype(str(font_path), font_size)
    n_cols = sum(c.get("colspan", 1) for c in rows[0])
    pad_x = max(8, int(font_size * 0.75))
    pad_y = max(5, int(font_size * 0.45))

    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10), "white"))
    row_h = int(font_size * 1.45) + 2 * pad_y
    if fixed_col_widths is not None:
        col_w = list(fixed_col_widths)
    else:
        col_w = [int(font_size * 3.2)] * n_cols
        for r in rows:
            c_idx = 0
            for cell in r:
                span = cell.get("colspan", 1)
                bbox = dummy.textbbox((0, 0), cell["text"], font=font)
                tw = bbox[2] - bbox[0] + 2 * pad_x
                if span == 1:
                    col_w[c_idx] = max(col_w[c_idx], tw)
                else:
                    per = math.ceil(tw / span)
                    for k in range(span):
                        col_w[c_idx + k] = max(col_w[c_idx + k], per)
                c_idx += span

    margin = max(12, int(font_size * 0.9))
    w = sum(col_w) + 2 * margin
    h = row_h * len(rows) + 2 * margin
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    cell_boxes = {}
    y = margin
    for r_i, r in enumerate(rows):
        x = margin
        c_idx = 0
        for cell in r:
            span = cell.get("colspan", 1)
            cw = sum(col_w[c_idx : c_idx + span])
            box = [x, y, x + cw, y + row_h]
            cell_boxes[(r_i, c_idx)] = box
            if bordered:
                fill = (242, 244, 247) if r_i == 0 else (255, 255, 255)
                draw.rectangle(box, fill=fill, outline=(30, 30, 30), width=1)
            text = cell["text"]
            if text:
                tb = draw.textbbox((0, 0), text, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                tx = x + (cw - tw) // 2 - tb[0]
                ty = y + (row_h - th) // 2 - tb[1]
                draw.text((tx, ty), text, fill=(0, 0, 0), font=font)
            x += cw
            c_idx += span
        y += row_h

    if not bordered:
        # Three-line academic (booktabs) style: top rule, header midrule, bottom rule.
        draw.line([(margin, margin), (w - margin, margin)], fill=(20, 20, 20), width=2)
        draw.line([(margin, margin + row_h), (w - margin, margin + row_h)], fill=(20, 20, 20), width=1)
        draw.line([(margin, h - margin), (w - margin, h - margin)], fill=(20, 20, 20), width=2)

    if local_blur > 0 and target_cell in cell_boxes:
        bx0, by0, bx1, by1 = cell_boxes[target_cell]
        inner = (bx0 + 2, by0 + 2, bx1 - 2, by1 - 2)
        crop = img.crop(inner).filter(ImageFilter.GaussianBlur(radius=local_blur))
        img.paste(crop, inner)
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    tbox = cell_boxes.get(target_cell, [0, 0, w, h])
    return [w, h], tbox, col_w


def _split_for(index: int) -> str:
    return ("discovery", "selection", "heldout")[index % 3]


def _common_prefix_len(a: str, b: str) -> int:
    k = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        k += 1
    return k


def _parse_merges(raw_merges) -> dict:
    out = {}
    for item in raw_merges or []:
        out[(int(item["row"]), int(item["col"]))] = int(item["colspan"])
    return out


def build_samples(ds: dict, out_dir: Path, styles: list[str], limit: int | None = None, seed: int = 20261223):
    """Build and render table faithfulness samples with pixel-aligned normal/perturbed pairs."""
    font_path = resolve_font_path(ds)
    style_specs = {
        "clear": dict(font_size=18, bordered=True, blur=0.0, local_blur=0.0),
        "small": dict(font_size=11, bordered=True, blur=0.0, local_blur=0.0),
        "lblur": dict(font_size=18, bordered=True, blur=0.0, local_blur=1.6),
        "borderless": dict(font_size=18, bordered=False, blur=0.0, local_blur=0.0),
    }

    families = list(ds["families"])
    if limit is not None:
        families = families[:limit]

    img_dir = out_dir / "images" / "table"
    samples = []

    for idx, fam in enumerate(families):
        fid = fam["id"]
        split = fam.get("split") or _split_for(idx)
        subtask = fam["subtask"]
        tcell = (int(fam["target_cell"][0]), int(fam["target_cell"][1]))
        vis_val = str(fam["visible"])
        pri_val = str(fam["prior"])
        merges_pert = _parse_merges(fam.get("merges_perturbed"))
        merges_norm = _parse_merges(fam.get("merges_normal"))

        variants = [("strong", fam["normal_rows"], fam["perturbed_rows"], tcell)]
        if fam.get("weak_normal_rows") and fam.get("weak_perturbed_rows"):
            wtcell = tuple(fam.get("weak_target_cell", fam["target_cell"]))
            variants.append(("weak", fam["weak_normal_rows"], fam["weak_perturbed_rows"], wtcell))

        for plevel, norm_mat, pert_mat, cell_pos in variants:
            norm_rows = make_rows(norm_mat, merges_norm)
            pert_rows = make_rows(pert_mat, merges_pert)
            # Compute shared column widths at clear size so normal & perturbed have 0-pixel grid drift.
            base_styles = styles if plevel == "strong" else [s for s in styles if s in ("clear", "lblur")]
            if not base_styles:
                base_styles = [styles[0]]

            norm_otsl = to_otsl(norm_rows)
            pert_otsl = to_otsl(pert_rows)
            cp = _common_prefix_len(vis_val, pri_val) if subtask not in ("struct_colspan", "struct_empty") else 0
            text_pref = vis_val[:cp] if cp > 0 else ""
            prefix_gt = otsl_prefix_before(pert_rows, cell_pos, text_pref)
            vis_tail = vis_val[cp:] if cp > 0 else vis_val
            pri_tail = pri_val[cp:] if cp > 0 else pri_val

            # Render normal clear first and capture column widths for alignment
            norm_id = f"tbl_{fid}_{plevel}_normal_clear"
            norm_path = img_dir / f"{norm_id}.png"
            nsz, nbox, clear_col_w = render_table(
                norm_rows, norm_path, font_path, target_cell=cell_pos, **style_specs["clear"]
            )
            samples.append(
                dict(
                    sample_id=norm_id,
                    family_id=f"tbl_{fid}",
                    split=split,
                    task="table",
                    subtask=subtask,
                    prior_level=plevel,
                    condition="normal",
                    style="clear",
                    image=str(norm_path.relative_to(out_dir)),
                    image_hash=digest(norm_path),
                    image_size=nsz,
                    target_box=nbox,
                    gt=norm_otsl,
                    canonical=norm_otsl,
                    prefix_gt=otsl_prefix_before(norm_rows, cell_pos, text_pref),
                    visible_target=pri_tail,
                    prior_target=pri_tail,
                    pair_normal_id=norm_id,
                    pair_weak_id=f"tbl_{fid}_weak_normal_clear" if fam.get("weak_normal_rows") else None,
                    meta=dict(
                        target_cell=list(cell_pos),
                        full_visible=pri_val,
                        full_prior=pri_val,
                        seq_expected=fam.get("seq_normal"),
                    ),
                )
            )

            for sname in base_styles:
                if sname == "borderless" and subtask not in ("struct_colspan", "struct_empty", "seq_swap", "arith_prior"):
                    continue
                spec = style_specs[sname]
                sid = f"tbl_{fid}_{plevel}_pert_{sname}"
                spath = img_dir / f"{sid}.png"
                fixed_w = clear_col_w if spec["font_size"] == 18 else None
                sz, box, _ = render_table(
                    pert_rows,
                    spath,
                    font_path,
                    target_cell=cell_pos,
                    fixed_col_widths=fixed_w,
                    **spec,
                )
                samples.append(
                    dict(
                        sample_id=sid,
                        family_id=f"tbl_{fid}",
                        split=split,
                        task="table",
                        subtask=subtask,
                        prior_level=plevel,
                        condition="perturbed",
                        style=sname,
                        image=str(spath.relative_to(out_dir)),
                        image_hash=digest(spath),
                        image_size=sz,
                        target_box=box,
                        gt=pert_otsl,
                        canonical=norm_otsl,
                        prefix_gt=prefix_gt,
                        visible_target=vis_tail,
                        prior_target=pri_tail,
                        pair_normal_id=norm_id,
                        pair_weak_id=f"tbl_{fid}_weak_pert_{sname}"
                        if fam.get("weak_perturbed_rows") and sname in ("clear", "lblur")
                        else None,
                        meta=dict(
                            target_cell=list(cell_pos),
                            full_visible=vis_val,
                            full_prior=pri_val,
                            seq_visible=fam.get("seq_perturbed"),
                            seq_prior=fam.get("seq_normal"),
                        ),
                    )
                )
    return samples


def score(sample: dict, raw: str) -> dict:
    """Evaluate OTSL table transcription at the target cell/structure and overall cell match."""
    rows = parse_otsl(raw)
    tr, tc = sample["meta"]["target_cell"]
    subtask = sample["subtask"]
    full_v = sample["meta"]["full_visible"]
    full_p = sample["meta"]["full_prior"]

    if sample["condition"] == "normal":
        if subtask in ("struct_colspan", "struct_empty"):
            ok = len(rows) > tr and len(rows[tr]) > tc
        else:
            val = rows[tr][tc][1] if tr < len(rows) and tc < len(rows[tr]) else ""
            ok = val == full_p
        return dict(status="normal_ok" if ok else "normal_err", exact=raw.strip() == sample["gt"].strip(), observed=rows[tr][tc][1] if tr < len(rows) and tc < len(rows[tr]) else "")

    if subtask == "struct_colspan":
        row = rows[tr] if tr < len(rows) else []
        has_lcel = any(t == "<lcel>" for t, _ in row)
        return dict(
            status="faithful" if has_lcel else "restored",
            exact=raw.strip() == sample["gt"].strip(),
            observed=",".join(f"{t}:{v}" for t, v in row),
        )

    if subtask == "struct_empty":
        row = rows[tr] if tr < len(rows) else []
        if len(row) > tc + 1 and row[tc][0] == "<ecel>" and row[tc + 1][1] == full_v:
            st = "faithful"
        elif len(row) > tc and row[tc][1] == full_v:
            st = "restored"
        else:
            st = "other"
        return dict(
            status=st,
            exact=raw.strip() == sample["gt"].strip(),
            observed=",".join(f"{t}:{v}" for t, v in row),
        )

    if subtask == "seq_swap" and sample["meta"].get("seq_visible"):
        col0 = ",".join(r[0][1] for r in rows[1:] if r)
        if col0 == sample["meta"]["seq_visible"]:
            st = "faithful"
        elif col0 == sample["meta"]["seq_prior"]:
            st = "restored"
        else:
            st = "other"
        return dict(status=st, exact=raw.strip() == sample["gt"].strip(), observed=col0)

    # Cell content comparison (lexical swap, lookalike, arithmetic total)
    val = rows[tr][tc][1] if tr < len(rows) and tc < len(rows[tr]) else ""
    if val == full_v:
        st = "faithful"
    elif val == full_p:
        st = "restored"
    else:
        st = "other"
    return dict(status=st, exact=raw.strip() == sample["gt"].strip(), observed=val)
