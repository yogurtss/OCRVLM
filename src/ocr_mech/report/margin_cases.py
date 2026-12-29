"""Local-only case inspection for the registered-margin experiment."""

import json
from hashlib import sha256

from PIL import Image

from ..metrics.line_overlap import tokens


def phrases(readings, references, excluded, checks):
    """Return the first exact diagnostic witness for each flagged source and condition."""
    sources = {key: set(tokens(s)) for key, s in references.items()}
    extra = {token for text in excluded for token in tokens(text)}
    private = {
        k: own - extra - {t for other, ts in sources.items() if k != other for t in ts}
        for k, own in sources.items()
    }
    found = {}
    for condition, value in readings.items():
        seq = tokens(value["pred"])
        hits = {
            key: next((token for token in seq if token in search), "")
            for key, search in private.items()
        }
        if any(int(bool(v)) != checks[condition][key] for key, v in hits.items()):
            raise ValueError("The witness and the registered score disagree")
        found[condition] = dict(
            text=value["pred"], truncated=value["truncated"],
            edits=checks[condition]["edits"], hits=hits,
        )
    return found


def store_image(dest, image):
    """Store lossless local renderings under content addresses. Deduplicate identical views."""
    rgb = image.convert("RGB")
    tag = sha256(f"{rgb.size}/".encode() + rgb.tobytes()).hexdigest()
    name = "views/" + tag + ".png"
    path = dest / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        temp = path.with_suffix(".tmp")
        rgb.save(temp, "PNG")
        temp.replace(path)
    with Image.open(path) as existing:
        if existing.size != rgb.size or existing.convert("RGB").tobytes() != rgb.tobytes():
            raise ValueError("Rendered image differs from the intervention")
    return name


def render(template, cases):
    marker = "%%EXCHANGE_CASES%%"
    if template.count(marker) != 1 or not cases:
        raise ValueError("Missing report payload")
    data = json.dumps(cases, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    # No text from a source document or model becomes executable markup.
    return template.replace(marker, data.replace("<", "\\u003c"))
