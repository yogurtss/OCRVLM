"""Cross the side of a line crop with which fragment of a neighboring line is visible."""

from hashlib import sha256

from PIL import Image

from ..config import digest
from ..interventions.edge_replay import two_rows
from .edge_pairs import LINE, WIDTH, line_strip
from .server import read_rows

NAMES = ("clean", "above_head", "below_head", "above_tail", "below_tail")
HEIGHT = 176
VISIBLE = 3 * LINE // 4


def cross_position(target, other):
    """Identical center, identical gap, identical added pixels within each comparison."""
    clean = Image.new("RGB", (WIDTH, HEIGHT), "white")
    clean.paste(line_strip(target), (0, (HEIGHT - LINE) // 2))
    strip = line_strip(other)
    views = [clean]
    for start in (0, LINE - VISIBLE):
        piece = strip.crop((0, start, WIDTH, start + VISIBLE))
        for y in (0, HEIGHT - VISIBLE):
            view = clean.copy()
            view.paste(piece, (0, y))
            views.append(view)
    return views


def transfer_pairs(bench, lock, n=32):
    """Rank fresh images as in the earlier validation experiment, using no transcriptions."""
    path = bench / "evidence_lines/hwdb_test8.jsonl"
    if digest(path) != lock["manifests"]["hwdb_test8"]:
        raise ValueError("Changed image roster")
    rows = read_rows(path)

    def rank(r):
        return sha256(f"replication/20261227/{r['sample_id']}".encode()).digest()

    selected, used = [], set()
    for r in sorted(rows, key=rank):
        if r["group_id"] in used:
            continue
        with Image.open(bench / r["image"]) as im:
            if not 10 <= im.width / im.height <= 30 or two_rows(im):
                continue
            if sha256(im.convert("RGB").tobytes()).hexdigest() != r["pixel_sha256"]:
                raise ValueError("Image changed")
        selected.append(r)
        used.add(r["group_id"])
        if len(used) == 2 * n:
            return list(zip(selected[:n], selected[n:], strict=True))
    raise ValueError("Insufficient distinct eligible blocks")
