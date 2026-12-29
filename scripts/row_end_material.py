"""Create counterfactual lists without moving any pixel on the final line."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ocr_mech.config import digest, read
from ocr_mech.data.omnidoc16 import ANNOTATION_SHA256


LABELS = {
    "en": ("Bridge", "Garden", "Harbor", "Valley", "Spring", "Forest", "Village", "Market",
           "Hill", "Tower", "Park", "Lake", "Field", "Square", "Crossing", "Station"),
    "zh": tuple("东桥 北园 西港 南谷 清泉 松林 青村 石市 岭南 古塔 滨江 明湖 山田 广场 路口 车站".split()),
}
MODIFIERS = {
    "en": ("Upper", "East", "West", "New", "North", "Old"),
    "zh": ("北区", "东区", "西区", "新区", "南区", "旧区"),
}
VIEWS = ("none", "five", "seven", "mirror", "match", "conflict")
DIGITS = {"five": "5", "seven": "7"}
PAGE = 1366
CUTS = {7: [(161, 7, 31), (209, 31, 52)], 12: [(169, 6, 31), (139, 31, 53), (131, 53, 74)]}


def label(language, i, row):
    j = (i+5*row) % 16
    name = LABELS[language][j]
    qualifier = MODIFIERS[language][(i+2*row) % 6]
    separator = " " if language == "en" else ""
    return qualifier + separator + name + f" ({11 + (13*i+29*row) % 87})"


def synthetic(language, i, font_path):
    labels = [label(language, i, row) for row in range(3)]
    scale = (16, 21, 18, 24)[i % 4]
    font = ImageFont.truetype(str(font_path), scale)
    pitch = int(round(1.35*scale))
    width = int(round(13.5*scale))
    height = pitch*3 + 6
    color = (210, 221, 225) if i % 2 else (255, 255, 255)
    anchor = width - int(1.3*scale)
    plain = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(plain)
    spans = []
    for j, text in enumerate(labels):
        y = 2+j*pitch+scale
        left = round(scale*0.4)
        draw.text((left, y), text, font=font, anchor="ls", fill="black")
        start = left + font.getbbox(text, anchor="ls")[2]+2
        dots = int((anchor-start) / font.getlength("."))
        if (dots < 4 or font.getbbox(text, anchor="ls")[3] >= pitch-scale
                or y + font.getbbox(text, anchor="ls")[1] < 2+j*pitch):
            raise ValueError("Overlap or missing leader")
        spans.append((start, y, dots))
    views = {}
    for key in VIEWS:
        out = plain.copy()
        d = ImageDraw.Draw(out)
        for j, (start, y, dots) in enumerate(spans):
            if key == "none" or (j == 2 and key not in ("match", "conflict")):
                continue
            value = "7" if key == "seven" or (j == 2 and key == "conflict") else "5"
            d.text((start, y), "."*dots, font=font, anchor="ls", fill="black")
            d.text((anchor, y), value, font=font, anchor="ls", fill="black")
            if key == "mirror":
                box = (start, 2+j*pitch, width, 2+(j+1)*pitch)
                out.paste(ImageOps.mirror(out.crop(box)), box)
        views[key] = out
    return dict(labels=labels, top=2+2*pitch, language=language), views


def published(bench):
    root = Path(bench) / "raw/OmniDocBench"
    ann = root / "OmniDocBench.json"
    if digest(ann) != ANNOTATION_SHA256:
        raise ValueError("Different annotation version")
    page = read(ann)[PAGE]
    with Image.open(root / "images" / page["page_info"]["image_path"]) as page_view:
        for j in (7, 12, 5, 10):
            block = page["layout_dets"][j]
            x, y = block["poly"][::2], block["poly"][1::2]
            box = (int(min(x))-8, int(min(y))-8, int(max(x))+8, int(max(y))+8)
            src = page_view.crop(box).convert("RGB")
            variants = {"original": src}
            if j in CUTS:
                hidden, mirror = src.copy(), src.copy()
                for start, t, b in CUTS[j]:
                    patch = (start, t, src.width, b)
                    hidden.paste(src.getpixel((src.width-1, t)), patch)
                    mirror.paste(ImageOps.mirror(src.crop(patch)), patch)
                variants.update(hidden=hidden, mirror=mirror)
            if j == 7:
                file = "omnidoc_" + Path(page["page_info"]["image_path"]).stem + "_text1.png"
                with Image.open(Path(bench) / "mini_suite/crops" / file) as earlier:
                    if earlier.size != src.size or earlier.convert("RGB").tobytes() != src.tobytes():
                        raise ValueError("Different original mini crop")
            yield str(j), block["text"].strip(), variants
