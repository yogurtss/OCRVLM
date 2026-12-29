"""Replace one registered page margin, leaving the rest of the input bit-exact."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
from PIL import Image

from ..interventions.border_ink import border_ratio
from ..interventions.center_strip import center_band
from ..interventions.line_prefilter import prepare_line
from .single_reader import pixel_hash


@dataclass(frozen=True)
class Margin:
    key: str
    block: str
    index: int
    neighbor: int
    side: str
    slope: float
    depth: float
    width: int
    height: int

    def state(self):
        return asdict(self)

    def mask(self):
        """Per-column boundary depth from the physical edge, following the detected slope."""
        y = (np.arange(self.height)[:, None] + 0.5) / self.height
        if self.side == "below":
            y = 1 - y
        elif self.side != "above":
            raise ValueError("Unknown margin")
        u = (np.arange(self.width) + 0.5) / self.width - 0.5
        return y < self.depth + self.slope * u


def eligible(rows, links, bench):
    """Keep one deep, clipped region per target file block without using text or outputs."""
    selected = {}
    for r in rows:
        i = r["meta"]["row_index"]
        if not links[i]:
            continue
        with Image.open(bench / r["image"]) as im:
            if pixel_hash(im) != r["pixel_sha256"]:
                raise ValueError("Image differs from locked target")
            band, _ = center_band(im)
            if band is None:
                continue
            ratio, side = border_ratio(im, band)
            if side not in links[i] or ratio < 0.25:
                continue
            depth = band.top if side == "above" else 1 - band.bottom
            slope = band.slope if side == "above" else -band.slope
            if depth <= 0.15:
                continue
            entry = Margin(
                r["sample_id"], r["group_id"], i, links[i][side]["donor"],
                side, slope, depth, im.width, im.height,
            )
            old = selected.get(entry.block)
            if old is None or (depth, entry.key) > (old.depth, old.key):
                selected[entry.block] = entry
    return list(selected.values())


def match(items):
    """Greedy nearest geometry, no replacement within a batch and always the same side."""
    def cost(pair):
        a, b = pair
        ratio = abs(np.log(a.width * b.height / (a.height * b.width)))
        return ratio + abs(a.slope - b.slope) + 2 * abs(a.depth - b.depth), a.key, b.key

    edges = [
        (a, b) for a, b in combinations(sorted(items, key=lambda v: v.key), 2)
        if a.side == b.side and a.block != b.block
        and len({a.neighbor, b.neighbor, a.index, b.index}) == 4
    ]
    claimed = set()
    pairs = []
    for a, b in sorted(edges, key=cost):
        ids = {a.index, b.index, a.neighbor, b.neighbor}
        if not ids & claimed:
            pairs.append((a, b))
            claimed.update(ids)
    return pairs


def reversed_rows(pixels, mask):
    """Reverse only exchanged pixels. Every horizontal row retains its exact RGB histogram."""
    image = pixels.copy()
    for y in np.flatnonzero(mask.any(axis=1)):
        image[y, mask[y]] = pixels[y, mask[y]][::-1]
    return image


def transfer(pixels, source, region, target):
    """Nearest-neighbor sampling maps normalized horizontal position and fractional depth."""
    if source.side != target.side:
        raise ValueError("Margins must be on the same side")
    out = region.copy()
    mask = target.mask()
    eligible = source.mask()
    y, x = np.nonzero(mask)
    col = np.floor((x + 0.5) * source.width / target.width).astype(int)
    pos = y if target.side == "above" else target.height - 1 - y
    depth = eligible.sum(axis=0)[col]
    rank = np.floor((pos + 0.5) * depth / mask.sum(axis=0)[x]).astype(int)
    row = rank if source.side == "above" else source.height - 1 - rank
    ok = depth > 0
    if not eligible[row[ok], col[ok]].all():
        raise ValueError("Sampling reached the donor's central line")
    out[y[ok], x[ok]] = pixels[row[ok], col[ok]]
    support = float(ok.mean())
    return out, support


def conditions(host, target, donor, source):
    if host.size != (target.width, target.height) or donor.size != (source.width, source.height):
        raise ValueError("Image and geometry disagree")
    image, old = np.asarray(host.convert("RGB")), np.asarray(donor.convert("RGB"))
    mask = target.mask()
    if not mask.any() or mask.all():
        raise ValueError("No usable boundary")
    blank = image.copy()
    blank[mask] = np.median(image.reshape(-1, 3), axis=0).astype(np.uint8)
    swapped, support = transfer(old, source, blank, target)
    raw = dict(
        original=image, duplicate=image, blank=blank, reflected=reversed_rows(image, mask),
        swapped=swapped, swapped_reflected=reversed_rows(swapped, mask),
    )
    if any(not np.array_equal(v[~mask], image[~mask]) for v in raw.values()):
        raise ValueError("The host outside the specified margin was modified")
    views = {k: Image.fromarray(v) for k, v in raw.items()}
    debug = dict(support=support, area=float(mask.mean()))
    for k in ("original", "swapped"):
        views[k + "_filtered"], info = prepare_line(views[k])
        debug[k + "_masked"] = info["masked_input"]
    return views, debug
