"""Deterministic 2×2 images: earlier context c and independent final event x."""

from functools import lru_cache
from itertools import product
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

LETTERS = (
    "abcdefghijkl",
    "mnopqrstuvwx",
    "xyzabcdefghi",
    "pqrstuvwxyza",
    "dfghjkmnpqrs",
    "rstuvwxyzabc",
    "abcdefghxyzt",
    "jklmnpqrstuv",
)
WORDS = (
    ("环境保护", "环境保户"),
    ("经济发展", "经济发晨"),
    ("数据分析", "数据分折"),
    ("机器学习", "机器学刃"),
    ("信息安全", "信息安金"),
    ("科学技术", "科学技木"),
    ("健康管理", "健康管里"),
    ("文化交流", "文化交留"),
)
REGIONS = (
    "东南西北",
    "甲乙丙丁",
    "春夏秋冬",
    "一二三四",
    "梅兰竹菊",
    "金木水火",
    "红黄蓝绿",
    "天地日月",
)
FORMULAS = ("script", "radical", "fraction")
PARSER = MathTextParser("agg")


@lru_cache
def font(size):
    paths = [
        os.getenv("OCR_FONT"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/mnt/c/Windows/Fonts/msyh.ttc",
    ]
    for path in paths:
        if path and Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise FileNotFoundError("Set OCR_FONT to a local CJK font")


def term(kind, family, index, bit):
    a, b, d = LETTERS[family][index * 3 : index * 3 + 3]
    if kind == "script":
        return a + ("^" if bit else "_") + "{" + str(2 + family % 5) + "}"
    if kind == "radical":
        return rf"\sqrt{{{a}+{b}}}" if bit else rf"\sqrt{{{a}}}+{b}"
    if kind == "fraction":
        return rf"\frac{{{a}+{b}}}{{{d}}}" if bit else rf"{a}+\frac{{{b}}}{{{d}}}"
    raise ValueError(kind)


@lru_cache(maxsize=512)
def part(expr):
    t = PARSER.parse(f"${expr}$", dpi=110, prop=FontProperties(size=26, math_fontfamily="cm"))
    return Image.fromarray(255 - np.asarray(t.image)), round(t.height - t.depth)


def sequence(kind, family, repeat, c, x):
    bits = [c] * repeat + [x]
    if kind == "ocr":
        words = [WORDS[family][b] for b in bits]
        image = Image.new("L", (32 + 180 * len(bits), 80), 255)
        draw = ImageDraw.Draw(image)
        for i, word in enumerate(words):
            draw.text(
                (16 + i * 180, 14), word + ("，" if i < repeat else ""), fill=0, font=font(35)
            )
        return image, "，".join(words)
    terms = [term(kind, family, i, bit) for i, bit in enumerate(bits)]
    cells = []
    for i, expr in enumerate(terms):
        if i:
            cells.append(("+", part("+")[0].width + 10))
        width = max(part(term(kind, family, i, b))[0].width for b in (0, 1))
        cells.append((expr, width + 6))
    image = Image.new("L", (32 + sum(w for _, w in cells), 112), 255)
    cursor = 16
    for expr, width in cells:
        patch, ascent = part(expr)
        image.paste(patch, (cursor + (width - patch.width) // 2, 64 - ascent))
        cursor += width
    return image, r"\[" + "+".join(terms) + r"\]"


def table(kind, family, gap, c, x, weak):
    # First and second decisions are separated by a full row in half the families.
    labels = REGIONS[family]
    col = family % 2
    rows = [["单位", "项目", "数量", "年份"]]
    holes = set()
    tags = {}
    for i, bit in enumerate((c, x)):
        if i and gap:
            rows.append(["合计", "小计", "88", "2020"])
        rows.append([labels[i * 2] + "组", "计划", str(20 + family + i), "2021"])
        if kind == "rowspan":
            rows.append([labels[i * 2 + 1] + "组", "完成", str(16 + family + i), "2022"])
            rows[-1][col] = ""
            if bit:
                holes.add((len(rows) - 1, col))
                tags[len(rows) - 1, col] = "<ucel>"
        else:
            rows[-1][col + 1] = ""
            if bit:
                holes.add((len(rows) - 1, col + 1))
                tags[len(rows) - 1, col + 1] = "<lcel>"
    w, h = 92 + family * 2, 34 + family
    image = Image.new("L", (32 + 4 * w, 32 + len(rows) * h), 255)
    draw = ImageDraw.Draw(image)
    ink = 165 if weak else 24
    gt = ""
    for r, row in enumerate(rows):
        for j, text in enumerate(row):
            u, v = 16 + j * w, 16 + r * h
            if kind != "rowspan" or (r, j) not in holes:
                draw.line((u, v, u + w, v), ink)
            if kind != "colspan" or (r, j) not in holes:
                draw.line((u, v, u, v + h), ink)
            draw.text((u + 10, v + 4), text, fill=0, font=font(18))
            gt += tags.get((r, j), "<fcel>" + text if text else "<ecel>")
        gt += "<nl>"
    draw.rectangle((16, 16, image.width - 16, image.height - 16), outline=24)
    return image, gt


def verify_quartet(images):
    a, b, c, d = [np.asarray(image, dtype=np.int16) for image in images]
    if not np.array_equal(a - b, c - d) or not (a != b).any() or not (a != c).any():
        raise ValueError("Missing or interacting edits")
    if np.any((a != b) & (a != c)):
        raise ValueError("Edits overlap")


def quartets():
    for kind in (*FORMULAS, "ocr", "rowspan", "colspan"):
        is_table = kind.endswith("span")
        task = "table" if is_table else "text" if kind == "ocr" else "formula"
        for family in range(8):
            for repeat in [family // 2 % 2] if is_table else [1, 3]:
                for style in ("clear", "weak"):
                    records, images = [], []
                    for c, x in product(range(2), repeat=2):
                        if is_table:
                            img, gt = table(kind, family, repeat, c, x, style == "weak")
                        else:
                            img, gt = sequence(kind, family, repeat, c, x)
                            if style == "weak":
                                img = img.resize(
                                    (img.width // 3, img.height // 3), Image.Resampling.LANCZOS
                                )
                                img = img.filter(ImageFilter.GaussianBlur(0.65))
                        key = f"{kind}_{family}_{repeat}_{style}"
                        images.append(img.convert("RGB"))
                        records.append(
                            dict(
                                id=f"{key}_{c}{x}",
                                group=key,
                                kind=kind,
                                task=task,
                                family=family,
                                repeat=repeat,
                                style=style,
                                c=c,
                                x=x,
                                gt=gt,
                                split="dev" if family < 4 else "transfer",
                            )
                        )
                    verify_quartet(images)
                    yield records, images


def matrix(family, repeat, c, x):
    """First and penultimate rows fix the 4-column grid; blank slot moves by one."""
    cols = 4
    ww, hh = 46 + 3 * (family % 4), 43
    length = repeat + 3
    w, h = cols * ww + 54, length * hh + 24
    image = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(image)
    for u, dx in ((12, 10), (w - 12, -10)):
        draw.line([(u + dx, 10), (u, 10), (u, h - 10), (u + dx, h - 10)], fill=0, width=2)
    body = []
    for i, b in enumerate([None] + [c] * repeat + [None, x]):
        values = [str(1 + (family * 5 + i * 4 + j * 2) % 9) for j in range(cols)]
        if b is not None:
            values.pop()
            values.insert(1 + b, "")
        for j, v in enumerate(values):
            if v:
                glyph, asc = part(v)
                image.paste(glyph, (27 + j * ww + (ww - glyph.width) // 2, 12 + i * hh + 35 - asc))
        body.append("&".join(values))
    return image, r"\[\begin{bmatrix}" + r"\\".join(body) + r"\end{bmatrix}\]"


def formula_stress():
    for kind in ("matrix", "powers", "nested"):
        styles = ("clear", "weak", "small", "blur") if kind == "nested" else ("clear", "weak")
        for family, repeat, style in product(range(8), (1, 3), styles):
            rows, images = [], []
            for c, x in product(range(2), repeat=2):
                if kind == "matrix":
                    image, gt = matrix(family, repeat, c, x)
                else:
                    a = "xyzuvwab"[family]
                    terms = []
                    for i, b in enumerate([c] * repeat + [x]):
                        lo, hi = (3 + i, 2) if b else (2, 3 + i)
                        if kind == "nested":
                            sub = "i_{" + str(i + 1) + "}" if b else "i" + str(i + 1)
                            terms.append(a + "_{" + sub + "}")
                        else:
                            terms.append(f"{a}_{{{lo}}}^{{{hi}}}")
                    gt = r"\[" + "+".join(terms) + r"\]"
                    image = Image.new("L", (36 + 100 * len(terms), 104), 255)
                    for i, t in enumerate(terms):
                        glyph, asc = part(t)
                        image.paste(glyph, (22 + i * 100, 62 - asc))
                        if i:
                            plus, depth = part("+")
                            image.paste(plus, (22 + i * 100 - 48, 62 - depth))
                if style in ("weak", "small"):
                    image = image.resize(
                        (image.width // 4, image.height // 4), Image.Resampling.LANCZOS
                    )
                if style in ("weak", "blur"):
                    image = image.filter(ImageFilter.GaussianBlur(0.85 if style == "weak" else 3.4))
                key = f"{kind}_{family}_{repeat}_{style}"
                rows.append(
                    dict(
                        id=f"{key}_{c}{x}",
                        group=key,
                        kind=kind,
                        task="formula",
                        family=family,
                        repeat=repeat,
                        style=style,
                        c=c,
                        x=x,
                        gt=gt,
                        split="dev" if family < 4 else "transfer",
                    )
                )
                images.append(image.convert("RGB"))
            verify_quartet(images)
            yield rows, images
