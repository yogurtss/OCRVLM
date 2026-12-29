"""Optional upstream preprocessing and TEDS for paired, typed document crops.

Only use the four pinned upstream Python files. No page matcher or TeX renderer.
"""

import sys
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from ..config import digest
from .dataset_scores import OMNI, REAL
from .public_mini import paddle_rectangles
from .table_teds import otsl_to_html

REVISIONS = {
    "v16": "66489b1cba746369d3312e8238248143e086d130",
    "v15": "59b103c4b47d3a01fada83491585d6512a40c0bc",
}
PRE16 = "v16/src/core/preprocess/data_preprocess.py"
POST16 = "v16/src/core/preprocess/text_postprocess.py"
PRE15 = "v15/utils/data_preprocess.py"
TEDS = "v16/src/metrics/table_metric.py"  # Identical file in v1_5.
HASHES = {
    PRE16: "d108d0726f0cc36eaf1fed2786a0405531549b3b32879e64fd4690ff88ba9dbd",
    POST16: "2b995619c2013bbffefee50795940a2271a74fcbdd667b8a41ff2d83f33dda29",
    PRE15: "501a3010ce052f979460b3a5691f1f16e5dd66d41c402345ce17dcb960bc95a2",
    TEDS: "5694f070d87ffb0a919b326ec293abb70fd9eae00b3a1dc00983dd4e8b20216e",
}


def prepare(root: Path):
    """Explicit opt-in to download the pinned sources. Never overwrite a different file."""
    from hashlib import sha256
    from urllib.request import urlopen

    for name, expected in HASHES.items():
        target = root / name
        if target.exists():
            if digest(target) != expected:
                raise ValueError(f"Unexpected file at {target}")
            continue
        version, path = name.split("/", 1)
        url = "https://raw.githubusercontent.com/opendatalab/OmniDocBench/"
        with urlopen(f"{url}{REVISIONS[version]}/{path}", timeout=30) as response:
            data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream contents for {name}")
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("xb") as stream:
            stream.write(data)


def _module(root, name):
    path = root / name
    if digest(path) != HASHES[name]:
        raise ValueError(f"Expected pinned source for {path}")
    spec = spec_from_file_location("_omni_" + path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream_pairs(root: Path):
    """Return a cached scorer keyed by dataset, task and unmodified strings."""
    import Levenshtein

    # Resolve the one absolute import in the upstream preprocessor, without
    # adding a checkout or its package initializers to the Python search path.
    key = "src.core.preprocess.text_postprocess"
    previous = sys.modules.get(key)
    sys.modules[key] = _module(root, POST16)
    try:
        converters = {OMNI: _module(root, PRE16), REAL: _module(root, PRE15)}
    finally:
        if previous is None:
            sys.modules.pop(key)
        else:
            sys.modules[key] = previous
    teds = _module(root, TEDS).TEDS

    @lru_cache(maxsize=8192)
    def normalize(dataset, task, text):
        module = converters[dataset]
        if task == "text":
            return module.clean_string(module.textblock2unicode(text)) or text
        if task == "formula":
            return module.normalized_formula(text) or text
        if task != "table":
            raise ValueError(task)
        html = otsl_to_html(paddle_rectangles(text))
        return module.normalized_html_table(html) or html

    @lru_cache(maxsize=4096)
    def table_scores(a, b):
        return teds().evaluate(b, a), teds(structure_only=True).evaluate(b, a)

    @lru_cache(maxsize=8192)
    def pair(dataset, task, gt, pred):
        a, b = normalize(dataset, task, gt), normalize(dataset, task, pred)
        edits = Levenshtein.distance(a, b), max(len(a), len(b))
        if task == "table":
            if not a:
                raise ValueError("Missing HTML table reference")
            return (*table_scores(a, b), *edits)
        return edits

    return pair
