"""Formula faithfulness task: Computer Modern rendering, pixel-diff target bbox, and LaTeX scoring."""

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

from ..config import digest


def _render_mathtext(latex: str, out_path: Path, fontsize: int = 22, dpi: int = 180, blur: float = 0.0, size_in: tuple[float, float] | None = None):
    """Render single or multi-line LaTeX formula with Computer Modern mathtext."""
    plt.rcParams["mathtext.fontset"] = "cm"
    lines = [ln.strip() for ln in latex.split("\\\\")]
    if size_in is None:
        fig = plt.figure(figsize=(0.1, 0.1), dpi=dpi)
        fig.patch.set_facecolor("white")
        max_w, total_h = 0.0, 0.0
        for ln in lines:
            t = fig.text(0.0, 0.0, f"${ln}$", fontsize=fontsize, color="black")
            fig.canvas.draw()
            bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
            max_w = max(max_w, bb.width)
            total_h += bb.height * 1.45
        pad = max(14, int(fontsize * 0.75))
        size_in = (max((max_w + 2 * pad) / dpi, 0.9), max((total_h + 2 * pad) / dpi, 0.45))
        plt.close(fig)

    fig = plt.figure(figsize=size_in, dpi=dpi)
    fig.patch.set_facecolor("white")
    n = len(lines)
    for i, ln in enumerate(lines):
        y = 0.5 if n == 1 else (1.0 - (i + 0.5) / n)
        fig.text(0.5, y, f"${ln}$", fontsize=fontsize, color="black", ha="center", va="center")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)

    img = Image.open(out_path).convert("RGB")
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
        img.save(out_path)
    return list(img.size), size_in


def _diff_bbox(path_a: Path, path_b: Path) -> list[int]:
    """Compute exact bounding box where two same-size formula renders differ."""
    a = np.asarray(Image.open(path_a).convert("L"), dtype=np.int16)
    b = np.asarray(Image.open(path_b).convert("L"), dtype=np.int16)
    if a.shape != b.shape:
        return [0, 0, int(a.shape[1]), int(a.shape[0])]
    mask = np.abs(a - b) > 12
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, int(a.shape[1]), int(a.shape[0])]
    pad = 4
    return [
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(int(a.shape[1]), int(xs.max()) + pad + 1),
        min(int(a.shape[0]), int(ys.max()) + pad + 1),
    ]


def canon_latex(s: str) -> str:
    """Canonicalize LaTeX string for syntax-agnostic comparison of formula tokens."""
    s = s.strip()
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"\\begin\{array\}\{[^}]*\}|\\end\{array\}", "", s)
    s = re.sub(r"\\begin\{aligned\}|\\end\{aligned\}", "", s)
    s = re.sub(r"\\left|\\right|\\,|\\;|\\:|\\!", "", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\operatorname\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    # Remove single-token braces like ^{2} -> ^2 and _{i} -> _i
    s = re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", s)
    return s


def _split_for(index: int) -> str:
    return ("discovery", "selection", "heldout")[index % 3]


def build_samples(ds: dict, out_dir: Path, styles: list[str], limit: int | None = None, seed: int = 20261223):
    """Build and render formula faithfulness samples (famous vs anonymized weak controls + visual ladder)."""
    style_specs = {
        "clear": dict(fontsize=22, dpi=180, blur=0.0),
        "small": dict(fontsize=10, dpi=105, blur=0.0),
        "blur": dict(fontsize=18, dpi=150, blur=1.6),
        "tiny_blur": dict(fontsize=13, dpi=120, blur=1.1),
    }

    families = list(ds["families"])
    if limit is not None:
        families = families[:limit]

    img_dir = out_dir / "images" / "formula"
    samples = []

    for idx, fam in enumerate(families):
        fid = fam["id"]
        split = fam.get("split") or _split_for(idx)
        subtask = fam["subtask"]
        variants = [
            (
                "strong",
                fam["normal"],
                fam["perturbed"],
                fam["visible_marker"],
                fam["prior_marker"],
                fam.get("prefix_latex", ""),
                fam.get("visible_token", ""),
                fam.get("prior_token", ""),
            )
        ]
        if fam.get("weak_normal") and fam.get("weak_perturbed"):
            variants.append(
                (
                    "weak",
                    fam["weak_normal"],
                    fam["weak_perturbed"],
                    fam["weak_visible_marker"],
                    fam["weak_prior_marker"],
                    fam.get("weak_prefix_latex", ""),
                    fam.get("weak_visible_token", fam.get("visible_token", "")),
                    fam.get("weak_prior_token", fam.get("prior_token", "")),
                )
            )

        for plevel, norm_tex, pert_tex, vis_m, pri_m, pref_tex, vis_tok, pri_tok in variants:
            active_styles = styles if plevel == "strong" else [s for s in styles if s in ("clear", "small", "tiny_blur")]
            if not active_styles:
                active_styles = [styles[0]]

            # Render normal clear first, saving exact figure size for 0-drift perturbed clear render
            norm_id = f"frm_{fid}_{plevel}_normal_clear"
            norm_path = img_dir / f"{norm_id}.png"
            nsz, clear_size_in = _render_mathtext(norm_tex, norm_path, **style_specs["clear"])

            # Render perturbed clear with identical figure size to derive exact diff bbox
            pert_clear_path = img_dir / f"frm_{fid}_{plevel}_pert_clear.png"
            _, _ = _render_mathtext(pert_tex, pert_clear_path, size_in=clear_size_in, **style_specs["clear"])
            clear_box = _diff_bbox(norm_path, pert_clear_path)

            samples.append(
                dict(
                    sample_id=norm_id,
                    family_id=f"frm_{fid}",
                    split=split,
                    task="formula",
                    subtask=subtask,
                    prior_level=plevel,
                    condition="normal",
                    style="clear",
                    image=str(norm_path.relative_to(out_dir)),
                    image_hash=digest(norm_path),
                    image_size=nsz,
                    target_box=clear_box,
                    gt=norm_tex,
                    canonical=norm_tex,
                    prefix_gt=pref_tex,
                    visible_target=pri_tok or pri_m,
                    prior_target=pri_tok or pri_m,
                    pair_normal_id=norm_id,
                    pair_weak_id=f"frm_{fid}_weak_normal_clear" if fam.get("weak_normal") else None,
                    meta=dict(visible_marker=pri_m, prior_marker=pri_m),
                )
            )

            for sname in active_styles:
                sid = f"frm_{fid}_{plevel}_pert_{sname}"
                spath = img_dir / f"{sid}.png"
                if sname == "clear":
                    sz = list(Image.open(spath).size)
                    box = clear_box
                else:
                    # Also render matching normal at this style in temp memory/path for diff bbox
                    tmp_norm = img_dir / f"_tmp_{sid}_norm.png"
                    _, sz_in = _render_mathtext(norm_tex, tmp_norm, **style_specs[sname])
                    sz, _ = _render_mathtext(pert_tex, spath, size_in=sz_in, **style_specs[sname])
                    box = _diff_bbox(tmp_norm, spath)
                    tmp_norm.unlink(missing_ok=True)
                samples.append(
                    dict(
                        sample_id=sid,
                        family_id=f"frm_{fid}",
                        split=split,
                        task="formula",
                        subtask=subtask,
                        prior_level=plevel,
                        condition="perturbed",
                        style=sname,
                        image=str(spath.relative_to(out_dir)),
                        image_hash=digest(spath),
                        image_size=sz,
                        target_box=box,
                        gt=pert_tex,
                        canonical=norm_tex,
                        prefix_gt=pref_tex,
                        visible_target=vis_tok or vis_m,
                        prior_target=pri_tok or pri_m,
                        pair_normal_id=norm_id,
                        pair_weak_id=f"frm_{fid}_weak_pert_{sname}"
                        if fam.get("weak_perturbed") and sname in ("clear", "small", "tiny_blur")
                        else None,
                        meta=dict(visible_marker=vis_m, prior_marker=pri_m),
                    )
                )
    return samples


def score(sample: dict, raw: str) -> dict:
    """Evaluate formula faithfulness using canonicalized LaTeX markers (immune to brace/spacing trivia)."""
    c_raw = canon_latex(raw)
    c_gt = canon_latex(sample["gt"])
    vis_m = canon_latex(sample["meta"]["visible_marker"])
    pri_m = canon_latex(sample["meta"]["prior_marker"])

    if sample["condition"] == "normal":
        ok = pri_m in c_raw
        return dict(status="normal_ok" if ok else "normal_err", exact=c_raw == c_gt, observed=c_raw)

    # Special handling for integral limits swap
    if sample["subtask"] == "struct_swap":
        if r"_\infty^0" in c_raw or r"^0_\infty" in c_raw:
            st = "faithful"
        elif r"_0^\infty" in c_raw or r"^\infty_0" in c_raw:
            st = "restored"
        else:
            st = "other"
        return dict(status=st, exact=c_raw == c_gt, observed=c_raw)

    has_v = vis_m in c_raw
    has_p = pri_m in c_raw
    if has_v and not has_p:
        st = "faithful"
    elif has_p and not has_v:
        st = "restored"
    elif has_v and has_p:
        # Both markers appear (e.g., an equation legitimately contains both x_i and x_j); check exact match
        st = "faithful" if c_raw == c_gt else "other"
    else:
        st = "other"
    return dict(status=st, exact=c_raw == c_gt, observed=c_raw)
