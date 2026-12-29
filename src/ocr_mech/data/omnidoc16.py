"""OmniDocBench v1.6 ground-truth regions for the frozen OCR matrix."""

import math
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

from ..config import digest, read
from ..progress import progress

REVISION = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
ANNOTATION_SHA256 = "a45cd84b04ad8b793e775089640e6b681209abea33ead54c1828ddca35fae496"
FIELDS = {
    "text_block": ("text", "text", "OCR:"),
    "equation_isolated": ("formula", "latex", "Formula Recognition:"),
    "table": ("table", "html", "Table Recognition:"),
}


def document_id(name):
    """Keep sibling pages together, including legacy OmniDocBench group names."""
    stem = re.sub(r"\.(?:jpg|png|jpeg)$", "", name.removeprefix("omnidoc_"), flags=re.I)
    stem = re.sub(r"(?:_page_|_p)\d+$", "", stem)
    stem = re.sub(r"(\.pdf|[a-f0-9]{16,}|^book_.*)_\d+$", r"\1", stem)
    return "omnidoc_" + stem


def regions(pages, padding, crops):
    if not isinstance(padding, int) or padding < 0:
        raise ValueError("OmniDocBench padding must be a nonnegative integer")
    rows = []
    for index, page in enumerate(pages):
        info = page["page_info"]
        attr = info["page_attribute"]
        kind = attr["subset"]
        name = info["image_path"]
        if Path(name).name != name or name in ("", ".."):
            raise ValueError(f"Unexpected image name: {name}")
        width, height = info["width"], info["height"]
        for j, block in enumerate(page["layout_dets"]):
            fields = FIELDS.get(block["category_type"])
            if block.get("ignore") or not fields:
                continue
            task, field, prompt = fields
            gt = block[field].strip()
            x, y = block["poly"][::2], block["poly"][1::2]
            bbox = [
                max(0, math.floor(min(x)) - padding),
                max(0, math.floor(min(y)) - padding),
                min(width, math.ceil(max(x)) + padding),
                min(height, math.ceil(max(y)) + padding),
            ]
            sid = f"omni16_{index:04d}_{j:03d}"
            if not gt or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise ValueError(f"Invalid annotation for {sid}")
            rows.append(
                dict(
                    sample_id=sid,
                    group_id=document_id(name),
                    image=str(crops / f"{sid}.png"),
                    prompt=prompt,
                    task=task,
                    gt=gt,
                    source=f"omnidoc16_{kind}",
                    quadrant="Q2_normal_clear",
                    lang="zh" if attr["language"].endswith("chinese") else "en",
                    meta=dict(
                        parent_page=name,
                        page_index=index,
                        block_index=j,
                        bbox=bbox,
                        size=[width, height],
                        subset=kind,
                        language=attr["language"],
                        data_source=attr["data_source"],
                    ),
                )
            )
    if not rows:
        raise ValueError("No OmniDocBench regions")
    return rows


def obtain(path, relative):
    """Download only explicitly requested files from the pinned dataset revision."""
    from huggingface_hub import hf_hub_download

    # Require the official layout for downloads. Custom mounts can always be read offline.
    folder = path.parent if relative == "OmniDocBench.json" else path.parent.parent
    if folder / relative != path:
        raise ValueError(f"Use the official directory layout to download {relative}")
    hf_hub_download(
        repo_id="opendatalab/OmniDocBench",
        repo_type="dataset",
        revision=REVISION,
        filename=relative,
        local_dir=folder,
    )


def fresh_regions(pages, rows, lock):
    """Drop historical and local sources by document *before* any server sampling."""
    if lock["revision"] != REVISION or lock["annotation_sha256"] != ANNOTATION_SHA256:
        raise ValueError("The exclusion lock belongs to a different revision")
    pages_used = set(lock["excluded_pages"])
    for sid in lock["sample_ids"]:
        match = re.fullmatch(r"odb_(\d+)_(\d+)", sid)
        if not match:
            raise ValueError(f"Unexpected sample ID in the exclusion lock: {sid}")
        pages_used.add(int(match[1]))
    if any(i < 0 or i >= len(pages) for i in pages_used):
        raise ValueError("Page index outside the pinned annotation")
    known = {document_id(pages[i]["page_info"]["image_path"]) for i in pages_used}
    from .public_mini import stratum

    retained = []
    for row in rows:
        if row["group_id"] in known:
            continue
        meta = row["meta"]
        block = pages[meta["page_index"]]["layout_dets"][meta["block_index"]]
        kind = stratum(block, meta["data_source"])
        label = kind[1] if kind else "other"
        tier = "other" if not kind else ("simple" if label == "simple" else "target")
        retained.append(dict(row, stratum=label, tier=tier))
    if not retained:
        raise ValueError("No documents remain after public exclusions")
    return retained


def load_regions(manifest, spec, dest, download=False):
    if download and not manifest.exists():
        obtain(manifest, "OmniDocBench.json")
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing {manifest}. Mount OmniDocBench v1.6 or use --download-omnidoc16"
        )
    if digest(manifest) != ANNOTATION_SHA256:
        raise ValueError(
            f"Expected OmniDocBench v1.6 annotation at {manifest}, revision {REVISION}"
        )
    pages = read(manifest)
    rows = regions(pages, spec["padding"], dest / "crops")
    if spec.get("omit_lock"):
        lock = Path(spec["omit_lock"])
        if spec.get("omit_sha256") and digest(lock) != spec["omit_sha256"]:
            raise ValueError("Public exclusion lock changed")
        return fresh_regions(pages, rows, read(lock))
    return rows


def materialize(rows, image_root, download=False):
    """Crop after sampling. Decode each page only once and bind crops to input bytes."""
    by_page = defaultdict(list)
    for row in rows:
        by_page[row["meta"]["parent_page"]].append(row)
    for name, blocks in progress(by_page.items(), "OmniDocBench 1.6 crops", unit="page"):
        path = image_root / name
        if download and not path.exists():
            obtain(path, "images/" + name)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Mount the v1.6 images or use --download-omnidoc16"
            )
        page_hash = digest(path)
        if any(row["meta"].get("page_sha256", page_hash) != page_hash for row in blocks):
            raise ValueError(f"OmniDocBench page changed: {path}. Choose another --output-root")
        if all("page_sha256" in row["meta"] and Path(row["image"]).is_file() for row in blocks):
            continue
        with Image.open(path) as image:
            if list(image.size) != blocks[0]["meta"]["size"]:
                raise ValueError(f"Image dimensions differ from annotation: {path}")
            for row in blocks:
                output = Path(row["image"])
                row["meta"]["page_sha256"] = page_hash
                output.parent.mkdir(parents=True, exist_ok=True)
                tmp = output.with_suffix(".tmp")
                image.crop(row["meta"]["bbox"]).convert("RGB").save(tmp, format="PNG")
                tmp.replace(output)
