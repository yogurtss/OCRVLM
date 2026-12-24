"""Scaled multilingual text faithfulness task (FaithC4 + GlitchText style)."""

import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import digest
from ..metrics.behavior import aligned_spans, distance


def resolve_font_path(ds: dict) -> Path:
    candidates = []
    if os.environ.get("OCR_FONT"):
        candidates.append(os.environ["OCR_FONT"])
    if ds.get("font"):
        candidates.append(ds["font"])
    candidates.extend(ds.get("fonts") or [])
    candidates.extend(
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/mnt/c/Windows/Fonts/msyh.ttc",
        ]
    )
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    raise FileNotFoundError("Set OCR_FONT to a local CJK font file")


def _render_paragraph(
    text: str,
    target_span: tuple[int, int],
    out_path: Path,
    font_path: Path,
    font_size: int = 20,
    max_width: int = 560,
    blur: float = 0.0,
    local_blur: float = 0.0,
):
    """Render natural wrapped text (ZH or EN) and return image size and exact target bbox."""
    font = ImageFont.truetype(str(font_path), font_size)
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10), "white"))
    pad = max(14, int(font_size * 0.8))
    line_step = max(font_size + 6, int(round(font_size * 1.45)))

    # Lay out characters with word-aware wrapping for ASCII spaces.
    lines = []
    cur = []
    cur_w = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            lines.append(cur)
            cur, cur_w = [], 0
            i += 1
            continue
        # Keep ASCII words together when wrapping.
        if ch.isascii() and ch.isalnum():
            j = i
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] in "-'"):
                j += 1
            token = text[i:j]
            tw = dummy.textlength(token, font=font)
            if cur and cur_w + tw > max_width:
                lines.append(cur)
                cur, cur_w = [], 0
            for k in range(i, j):
                cw = dummy.textlength(text[k], font=font)
                cur.append((k, text[k], cw))
                cur_w += cw
            i = j
        else:
            cw = dummy.textlength(ch, font=font)
            if cur and cur_w + cw > max_width and ch != " ":
                lines.append(cur)
                cur, cur_w = [], 0
            if cur or ch != " ":
                cur.append((i, ch, cw))
                cur_w += cw
            i += 1
    if cur:
        lines.append(cur)

    width = max(int(sum(c[2] for c in ln)) for ln in lines) + 2 * pad
    height = len(lines) * line_step + 2 * pad
    img = Image.new("RGB", (max(width, 64), max(height, 40)), "white")
    draw = ImageDraw.Draw(img)

    t0, t1 = target_span
    boxes = []
    for li, ln in enumerate(lines):
        y = pad + li * line_step
        line_str = "".join(c[1] for c in ln)
        draw.text((pad, y), line_str, fill=(0, 0, 0), font=font)
        x = float(pad)
        for idx, ch, cw in ln:
            if t0 <= idx < t1:
                boxes.append((int(x), int(y), int(x + cw + 1), int(y + line_step)))
            x += cw

    if boxes:
        tbox = [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        ]
    else:
        tbox = [0, 0, img.width, img.height]

    if local_blur > 0 and boxes:
        bx0, by0, bx1, by1 = (
            max(0, tbox[0] - 2),
            max(0, tbox[1] - 2),
            min(img.width, tbox[2] + 2),
            min(img.height, tbox[3] + 2),
        )
        crop = img.crop((bx0, by0, bx1, by1)).filter(ImageFilter.GaussianBlur(radius=local_blur))
        img.paste(crop, (bx0, by0))
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return list(img.size), tbox


def _split_for(index: int) -> str:
    return ("discovery", "selection", "heldout")[index % 3]


def _load_external(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def build_samples(ds: dict, out_dir: Path, styles: list[str], limit: int | None = None, seed: int = 20261223):
    """Build and render text faithfulness samples (normal + perturbed, strong + weak prior)."""
    font_path = resolve_font_path(ds)
    style_specs = {
        "clear": dict(font_size=20, max_width=560, blur=0.0, local_blur=0.0),
        "small": dict(font_size=12, max_width=360, blur=0.0, local_blur=0.0),
        "lblur": dict(font_size=20, max_width=560, blur=0.0, local_blur=1.5),
        "blur": dict(font_size=20, max_width=560, blur=1.1, local_blur=0.0),
    }

    families = list(ds["families"])
    ext = ds.get("external_jsonl")
    if ext and Path(ext).exists():
        families.extend(_load_external(Path(ext)))
    if limit is not None:
        families = families[:limit]

    img_dir = out_dir / "images" / "text"
    samples = []

    for idx, fam in enumerate(families):
        fid = fam["id"]
        split = fam.get("split") or _split_for(idx)
        subtask = fam["subtask"]
        lang = fam.get("language", "zh")
        prior_w = fam["prior"]
        vis_w = fam["visible"]
        contexts = [("strong", fam["strong"])]
        if fam.get("weak"):
            contexts.append(("weak", fam["weak"]))

        for plevel, tmpl in contexts:
            if "{target}" not in tmpl:
                raise ValueError(f"Missing {{target}} placeholder in text family {fid}")
            prefix = tmpl.split("{target}")[0]
            suffix = tmpl.split("{target}", 1)[1]

            # Normal control (strong clear, plus weak clear if present for 2x2 margin)
            norm_text = prefix + prior_w + suffix
            norm_span = (len(prefix), len(prefix) + len(prior_w))
            norm_id = f"txt_{fid}_{plevel}_normal_clear"
            norm_path = img_dir / f"{norm_id}.png"
            nsz, nbox = _render_paragraph(
                norm_text, norm_span, norm_path, font_path, **style_specs["clear"]
            )
            samples.append(
                dict(
                    sample_id=norm_id,
                    family_id=f"txt_{fid}",
                    split=split,
                    task="text",
                    subtask=subtask,
                    prior_level=plevel,
                    condition="normal",
                    style="clear",
                    language=lang,
                    image=str(norm_path.relative_to(out_dir)),
                    image_hash=digest(norm_path),
                    image_size=nsz,
                    target_box=nbox,
                    gt=norm_text,
                    canonical=norm_text,
                    prefix_gt=prefix,
                    visible_target=prior_w,
                    prior_target=prior_w,
                    pair_normal_id=norm_id,
                    pair_weak_id=f"txt_{fid}_weak_normal_clear" if fam.get("weak") else None,
                    meta=dict(target_span=list(norm_span)),
                )
            )

            # Perturbed samples across styles (weak only needs clear + first degraded to keep budget tight)
            active_styles = styles if plevel == "strong" else [s for s in styles if s in ("clear", "lblur")]
            if not active_styles:
                active_styles = [styles[0]]
            for sname in active_styles:
                pert_text = prefix + vis_w + suffix
                pert_span = (len(prefix), len(prefix) + len(vis_w))
                sid = f"txt_{fid}_{plevel}_pert_{sname}"
                spath = img_dir / f"{sid}.png"
                sz, box = _render_paragraph(
                    pert_text, pert_span, spath, font_path, **style_specs[sname]
                )
                samples.append(
                    dict(
                        sample_id=sid,
                        family_id=f"txt_{fid}",
                        split=split,
                        task="text",
                        subtask=subtask,
                        prior_level=plevel,
                        condition="perturbed",
                        style=sname,
                        language=lang,
                        image=str(spath.relative_to(out_dir)),
                        image_hash=digest(spath),
                        image_size=sz,
                        target_box=box,
                        gt=pert_text,
                        canonical=norm_text,
                        prefix_gt=prefix,
                        visible_target=vis_w,
                        prior_target=prior_w,
                        pair_normal_id=norm_id,
                        pair_weak_id=f"txt_{fid}_weak_pert_{sname}"
                        if fam.get("weak") and sname in ("clear", "lblur")
                        else None,
                        meta=dict(target_span=list(pert_span)),
                    )
                )
    return samples


def score(sample: dict, raw: str) -> dict:
    """Evaluate text transcription faithfulness using edit-distance span alignment."""
    is_zh = sample.get("language") == "zh"
    clean_raw = "".join(raw.split()) if is_zh else " ".join(raw.split())
    clean_gt = "".join(sample["gt"].split()) if is_zh else " ".join(sample["gt"].split())
    cer = distance(clean_gt, clean_raw) / max(len(clean_gt), 1)

    if sample["condition"] == "normal":
        ok = sample["prior_target"] in raw
        return dict(
            status="normal_ok" if ok else "normal_err",
            exact=clean_raw == clean_gt,
            observed=sample["prior_target"] if ok else "",
            outside_cer=round(cer, 4),
        )

    if is_zh:
        pref = "".join(sample["prefix_gt"].split())
        start = len(pref)
        stop = start + len(sample["visible_target"])
    else:
        pref = " ".join(sample["prefix_gt"].split())
        start = len(pref) + (1 if pref and sample["prefix_gt"].endswith(" ") else 0)
        stop = start + len(sample["visible_target"])

    observed = aligned_spans(clean_gt, clean_raw, [(start, stop)])[0]
    if observed is None:
        status = "unaligned"
        # Clean fallback only when the unique target substring unambiguously appears
        has_v = sample["visible_target"] in raw
        has_p = sample["prior_target"] in raw
        if has_v and not has_p:
            status, observed = "faithful", sample["visible_target"]
        elif has_p and not has_v:
            status, observed = "restored", sample["prior_target"]
    elif observed == sample["visible_target"]:
        status = "faithful"
    elif observed == sample["prior_target"]:
        status = "restored"
    else:
        status = "other"

    return dict(
        status=status,
        exact=clean_raw == clean_gt,
        observed=observed or "",
        outside_cer=round(cer, 4),
    )
