import json
import os
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

from ..config import digest
from .templates import groups


def local_font(ds):
    custom = os.environ.get("OCR_FONT") or ds.get("font")
    paths = (
        [custom]
        if custom
        else (
            [
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/mnt/c/Windows/Fonts/msyh.ttc",
            ]
            if ds["language"] == "zh"
            else ["DejaVuSansMono.ttf"]
        )
    )
    for path in paths:
        try:
            return ImageFont.truetype(path, ds["font_size"])
        except OSError:
            continue
    raise FileNotFoundError("Set OCR_FONT to a local font covering the configured language")


def glyph(char, font, cell):
    tile = Image.new("L", (cell, cell), 255)
    draw = ImageDraw.Draw(tile)
    x, y, r, b = draw.textbbox((0, 0), char, font=font)
    if max(r - x, b - y) > cell:
        raise ValueError("Glyph exceeds cell size")
    draw.text(((cell - r - x) // 2, (cell - b - y) // 2), char, fill=0, font=font)
    return tile


def validate(images, box):
    for a, b in ((0, 1), (2, 3)):
        if images[a].crop(box).tobytes() != images[b].crop(box).tobytes():
            raise ValueError("Context changed the target bitmap")
    for a, b in ((0, 2), (1, 3)):
        diff = ImageChops.difference(images[a], images[b])
        if not diff.getbbox():
            raise ValueError("Indistinguishable candidates, check font coverage")
        diff.paste(0, box)
        if diff.getbbox():
            raise ValueError("Visual intervention leaked outside target")


def render(cfg, root):
    ds = cfg["dataset"]
    font, cell = local_font(ds), ds["cell"]
    font_hash = digest(font.path)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    cache = {}
    missing = glyph(chr(0x10FFFF), font, cell).tobytes()
    with (root / "manifest.jsonl.tmp").open("w", encoding="utf8") as out:
        for group in groups(cfg):
            rendered = []
            for row in group:
                start, stop = row["target_span"]
                radius = ds["blur"][row["evidence_level"]]
                text = row["gt"]
                boxes = [[i * cell, 0, (i + 1) * cell, cell] for i in range(len(text))]
                box = [start * cell, 0, stop * cell, cell]
                image = Image.new("L", (len(text) * cell, cell), 255)
                for i, ch in enumerate(text):
                    if ch not in cache:
                        cache[ch] = glyph(ch, font, cell)
                        if not ch.isspace() and cache[ch].tobytes() == missing:
                            raise ValueError(f"Font missing {ch!r}")
                    tile = cache[ch]
                    if start <= i < stop and radius:
                        tile = tile.filter(ImageFilter.GaussianBlur(radius))
                    image.paste(tile, boxes[i])
                rendered.append(image)
                name = row["sample_id"] + ".png"
                image.save(images / name)
                mask = Image.new("L", image.size, 0)
                mask.paste(255, box)
                mask.save(images / ("mask_" + name))
                row.update(
                    image="images/" + name,
                    mask="images/mask_" + name,
                    target_bbox=box,
                    char_bboxes=boxes,
                    peers=[r["sample_id"] for r in group if r != row],
                    font_id=Path(font.path).name,
                    font_hash=font_hash,
                    render_version=1,
                    cell=cell,
                    font_size=ds["font_size"],
                    blur=radius,
                    image_hash=digest(images / name),
                    target_hash=sha256(image.crop(box).tobytes()).hexdigest(),
                )
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if len(group) == 4:
                validate(rendered, group[0]["target_bbox"])
    (root / "manifest.jsonl.tmp").replace(root / "manifest.jsonl")
