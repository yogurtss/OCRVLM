"""Keep references and text predictions local. Read the original crop without resampling."""

from collections import Counter
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from ..metrics.dataset_scores import line_counts
from .evidence_tables import MODELS


METHODS = (
    "original", "first", "stop", "first_stop", "isolated", "three_stop", "top_bottom", "bottom_top"
)


def pack(bench, output, row, mask, predictions):
    path = (bench / row["image"]).resolve(strict=True)
    if not path.is_relative_to(bench.resolve()) or path.suffix.lower() != ".png":
        raise ValueError("Expected a local benchmark PNG")
    index = {}
    options = {}
    for model in MODELS:
        items = predictions[model]
        options[model] = []
        for method in METHODS:
            record = items[method]
            text = record["pred"]
            i = index.setdefault(text, len(index))
            cost = line_counts(row["gt"], text)[2]
            options[model].append((i, cost, int(record["truncated"])))
    return dict(
        id=row["sample_id"], image=quote(Path(os.path.relpath(path, output.parent)).as_posix()),
        band=[mask.top, mask.bottom, mask.slope], gt=row["gt"], texts=list(index), outputs=options,
    )


def verify(cases, table, suite):
    if not cases or len(cases) != len({v["id"] for v in cases}):
        raise ValueError("Duplicate or empty suite")
    for model in MODELS:
        for i, key in enumerate(METHODS):
            candidates = [
                r for r in table if r["model"] == model and r["suite"] == suite
                and r["method"] == key and r["reference"] == "original"
            ]
            if len(candidates) != 1:
                raise ValueError("Missing or repeated comparison")
            expected = candidates[0]
            sums = Counter(n=len(cases))
            for case in cases:
                base = case["outputs"][model][0][1]
                _, cost, capped = case["outputs"][model][i]
                sums.update(dict(edits=cost, truncated=capped, exact=int(cost == 0),
                                 wins=int(cost < base), losses=int(cost > base)))
            if any(int(expected[k]) != v for k, v in sums.items()):
                raise ValueError("Cases do not reproduce scores")


def publish(suites, template, dest):
    source = template.read_text(encoding="utf8")
    marker = "__LOCAL_DATA__"
    if source.count(marker) != 1 or dest.suffix != ".html":
        raise ValueError("Invalid template or destination")
    data = json.dumps(
        dict(suites=suites, methods=METHODS, models=MODELS), ensure_ascii=False, allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=dest.parent, delete=False) as file:
        file.write(source.replace(marker, data))
    os.replace(file.name, dest)
