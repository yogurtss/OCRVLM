"""Adjacent transpositions with explicit punctuation, boundary and overlap constraints."""

import random
import re

from PIL import Image, ImageOps

from .render import local_font, glyph


def allowed(text, preserve_ends):
    for match in re.finditer(r"[一-鿿]+", text):
        lo, hi = match.span()
        if preserve_ends:
            lo, hi = lo + 1, hi - 1
        for index in range(lo, hi - 1):
            if text[index] != text[index + 1]:
                yield index


def swap(text, indices):
    chars = list(text)
    used = set()
    for i in indices:
        if i not in set(allowed(text, False)) or used.intersection((i, i + 1)):
            raise ValueError(f"Invalid or overlapping swap at {i}")
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
        used.update((i, i + 1))
    return "".join(chars)


def draw_indices(text, count, rng, preserve_ends):
    # Dynamic programming counts valid matchings, so every legal size-k set is equiprobable.
    eligible = set(allowed(text, preserve_ends))
    n = len(text)
    ways = [[1] + [0] * count for _ in range(n + 2)]
    for i in reversed(range(n)):
        for k in range(1, count + 1):
            ways[i][k] = ways[i + 1][k] + (ways[i + 2][k - 1] if i in eligible else 0)
    if ways[0][count] == 0:
        raise ValueError(f"Cannot choose {count} disjoint transpositions for this text")
    i, k = 0, count
    chosen = []
    while k:
        if rng.randrange(ways[i][k]) < ways[i + 1][k]:
            i += 1
        else:
            chosen.append(i)
            k -= 1
            i += 2
    rng.shuffle(chosen)
    return chosen


def variants(cfg):
    rng = random.Random(cfg["seed"])
    for item in rng.sample(cfg["texts"], cfg["sample_count"]):
        text = item["canonical"]
        yield item, "normal", []
        if "swaps" in item:
            yield item, "reference", item["swaps"]
        if cfg["random_counts"]:
            for j in range(cfg["replicates"]):
                positions = draw_indices(
                    text, max(cfg["random_counts"]), rng, cfg["preserve_clause_ends"]
                )
                for count in cfg["random_counts"]:
                    yield item, f"random_{j}_{count}", sorted(positions[:count])


def typeset(text, cfg):
    font = local_font(cfg)
    cell, width = cfg["cell"], cfg["columns"]
    rows = (len(text) + width - 1) // width
    canvas = Image.new("L", (width * cell, rows * cell), 255)
    boxes = []
    for i, ch in enumerate(text):
        line, col = divmod(i, width)
        x, y = col * cell, line * cell
        canvas.paste(glyph(ch, font, cell), (x, y))
        boxes.append([x, y, x + cell, y + cell])
    image = ImageOps.colorize(canvas, cfg["foreground"], cfg["background"])
    return image, boxes
