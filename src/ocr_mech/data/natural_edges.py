"""Natural upper/lower interventions conditional on two independently registered neighbors."""

from dataclasses import replace
from hashlib import sha256

from PIL import Image

from ..config import digest, read
from ..interventions.center_strip import center_band
from . import line_overlap
from .server import read_rows

SPLITS = {
    "hwdb_followup": ("validation", "evidence_lines", "validation_sha256"),
    "hwdb_test8": ("test", "line_transfer", "test_sha256"),
    "hwdb_passage": ("test", "line_transfer", "test_sha256"),
}
CONDITIONS = ("original", "hide_top", "hide_bottom", "hide_both")


def eligible(suite, bench, folder, locks):
    """Choose interventions from verified images and registrations only."""
    split, spec, hash_name = SPLITS[suite]
    lock_path = locks / f"{spec}.lock.json"
    lock = read(lock_path)
    alignment = folder / split
    index = read(alignment / "run.json")
    manifest = bench / "evidence_lines" / (suite + ".jsonl")
    if (
        index["split"] != split
        or index["method"] != digest(line_overlap.__file__)
        or index["source"] != lock[hash_name]
        or index["lock"] != digest(lock_path)
        or digest(manifest) != lock["manifests"][suite]
    ):
        raise ValueError("Wrong images or registration protocol")
    rows = read_rows(manifest)
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated source")
    matched, selected = 0, []
    for row in rows:
        i = row["meta"]["row_index"]
        record = alignment / f"{i:05d}.json"
        match = read(record)
        if i != match["index"]:
            raise ValueError("Registration index mismatch")
        if set(match["links"]) != {"above", "below"}:
            continue
        matched += 1
        with Image.open(bench / row["image"]) as im:
            if sha256(im.convert("RGB").tobytes()).hexdigest() != row["pixel_sha256"]:
                raise ValueError("Image changed")
            band, _ = center_band(im)
        if band and band.top > -1 and band.bottom < 2:
            selected.append((row, band, digest(record)))
    if not selected:
        raise ValueError("No verified upper and lower edge pairs")
    return dict(rows=len(rows), matched=matched, both_edges=len(selected)), selected


def conditions(image, band):
    """Retain exactly the same slanted middle band in all four conditions."""
    return [
        image.convert("RGB"),
        replace(band, bottom=2).isolate(image),
        replace(band, top=-1).isolate(image),
        band.isolate(image),
    ]
