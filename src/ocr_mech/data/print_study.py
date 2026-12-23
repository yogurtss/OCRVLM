"""Paired Chinese print stimuli with one transposition per perturbed image."""

import json
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from .render import local_font
from .shuffle import allowed, swap
from ..config import digest, save


def permute_context(text, pos, rng):
    indices = [i for i, c in enumerate(text) if "一" <= c <= "鿿" and i not in (pos, pos + 1)]
    context = [text[i] for i in indices]
    rng.shuffle(context)
    output = list(text)
    for i, c in zip(indices, context):
        output[i] = c
    if output == list(text):
        raise ValueError("No context change")
    return "".join(output)


def design(cfg):
    params = cfg["print"]
    rows = cfg["dataset"]["items"]
    sizes = params["sizes"]
    if contrast := params.get("size_contrast"):
        if len(contrast) != 2 or len(set(contrast)) != 2 or not set(contrast) <= set(sizes):
            raise ValueError("Choose two different configured sizes for size_contrast")
    if (
        not sizes
        or len(set(sizes)) != len(sizes)
        or min(sizes) <= 0
        or params["positions_per_poem"] < 1
    ):
        raise ValueError("Expected unique positive sizes and at least one position")
    if not rows or len({r[1] for r in rows}) != len(rows):
        raise ValueError("Poems must be nonempty and unique")
    for poem, (title, original, anchor) in enumerate(rows):
        lines = original.removesuffix("。").split("。")
        if len(lines) != 2 or len(lines[0]) != len(lines[1]) or not original.endswith("。"):
            raise ValueError(f"Expected two equal lines in {title}")
        rng = random.Random(f"{cfg['seed']}:{original}")
        positions = list(allowed(original, False))
        first = original.rfind(anchor)
        if len(anchor) != 2 or first not in positions:
            raise ValueError(f"Invalid anchor {anchor} in {title}")
        positions.remove(first)
        chosen = [first] + rng.sample(positions, params["positions_per_poem"] - 1)
        controls = (
            [permute_context(original, i, rng) for i in chosen]
            if params["shuffled_context"]
            else []
        )
        for size in sizes:
            key = f"p{poem:04d}_{size}"
            base = dict(poem=poem, title=title, size=size, context="original")
            clean = key + "_normal"
            yield dict(**base, sample_id=clean, condition="normal", gt=original)
            for j, i in enumerate(chosen):
                target = dict(start=i, position=j, anchor=j == 0)
                yield dict(
                    **base,
                    **target,
                    sample_id=f"{key}_swap{j}",
                    condition="swap",
                    gt=swap(original, [i]),
                    reference=clean,
                )
                if controls:
                    shuffled = dict(base, context="shuffled")
                    name = f"{key}_control{j}"
                    yield dict(
                        **shuffled, **target, sample_id=name, condition="normal", gt=controls[j]
                    )
                    yield dict(
                        **shuffled,
                        **target,
                        sample_id=name + "_swap",
                        condition="swap",
                        gt=swap(controls[j], [i]),
                        reference=name,
                    )


def typeset(text, original, font, spacing):
    """Use original line ascents in all conditions so a new glyph cannot shift the line."""
    size = font.size
    pad, step = size // 2, round(size * spacing)
    width = len(original) // 2
    image = Image.new("RGB", (size * width + pad * 2, 2 * step + pad * 2), "white")
    draw = ImageDraw.Draw(image)
    for j in range(2):
        span = slice(j * width, (j + 1) * width)
        top = font.getbbox(original[span])[1]
        draw.text((pad, pad + j * step - top), text[span], font=font, fill="black", anchor="la")
    return image


def region(original, i, size, spacing):
    line, col = divmod(i, len(original) // 2)
    x, y = size // 2 + size * col, size // 2 + line * round(size * spacing)
    return (x, y, x + 2 * size, y + round(size * spacing))


def render_study(cfg, root):
    params = cfg["print"]
    spacing = params["line_spacing"]
    fonts = {
        s: local_font(dict(language="zh", font=params["font"], font_size=s))
        for s in params["sizes"]
    }
    first = next(iter(fonts.values()))
    images = root / "images"
    images.mkdir(exist_ok=True, parents=True)
    rows = list(design(cfg))
    alphabet = set("".join(item[1] for item in cfg["dataset"]["items"]))
    for font in fonts.values():
        missing = bytes(font.getmask(chr(0x10FFFF)))
        for c in alphabet:
            if bytes(font.getmask(c)) == missing or abs(font.getlength(c) - font.size) > 0.01:
                raise ValueError(
                    f"Missing or non-fullwidth glyph {c!r}. Set OCR_FONT to a CJK font."
                )
    with (root / "manifest.tmp").open("w", encoding="utf8") as out:
        pair_images, baselines = {}, {}
        for row in rows:
            original = cfg["dataset"]["items"][row["poem"]][1]
            size = row["size"]
            image = typeset(row["gt"], original, fonts[size], spacing)
            name = row["sample_id"]
            if row["context"] == "original":
                pair_images[row["condition"]] = image
            if "start" in row:
                box = region(original, row["start"], size, spacing)
                row["bbox"] = box
                # A neighboring glyph can overhang its cell. Copy the same two-cell
                # bitmap from the intact context to keep target pixels identical.
                if row["context"] == "shuffled":
                    donor = pair_images[row["condition"]]
                    image.paste(donor.crop(box), box)
            if row["condition"] == "normal":
                baselines[row["context"]] = image
            else:
                ref = baselines[row["context"]]
                diff = ImageChops.difference(image, ref)
                if not diff.getbbox():
                    raise ValueError(f"Invisible swap at {name}")
                diff.paste("black", row["bbox"])
                if diff.getbbox():
                    raise ValueError(f"Swap changed pixels outside target at {name}")
            path = images / (name + ".png")
            image.save(path)
            row.update(image=str(path.relative_to(root)), sha256=digest(path))
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = root / "manifest.jsonl"
    (root / "manifest.tmp").replace(manifest)
    save(
        root / "design.json",
        dict(
            config=cfg,
            font=Path(first.path).name,
            font_sha256=digest(first.path),
            manifest_sha256=digest(manifest),
            images=len(rows),
        ),
    )
