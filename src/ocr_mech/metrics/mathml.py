"""Optional second opinion on LaTeX using the presentation tree emitted by KaTeX.

This does not implement CDM or establish mathematical equivalence. No TeX shell
or browser is run. KaTeX is invoked once, with trust disabled and no macros shared.
"""

from __future__ import annotations

import json
import subprocess
from xml.etree import ElementTree as ET

from .behavior import distance

_RENDER = r"""
const katex = require("katex");
const sources = JSON.parse(require("fs").readFileSync(0,"utf8"));
const results = sources.map(tex => {
  try {
    return katex.renderToString(tex, {
      displayMode: true, output: "mathml", strict: "ignore", throwOnError: true,
      trust: false, maxExpand: 500, maxSize: 100
    });
  } catch { return null; }
});
process.stdout.write(JSON.stringify([katex.version, results]));
"""


def strip_display(s):
    s = s.strip()
    for left, right in [(r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")]:
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            return s[len(left) : -len(right)].strip()
    return s


def mathml_tokens(html):
    """Flatten redundant mrow groups while preserving ordered child slots of operators."""

    def tag(node):
        return node.tag.rsplit("}", 1)[-1]

    def visit(node):
        name = tag(node)
        if name in ("annotation", "mspace"):
            return []
        if name in ("span", "math", "semantics", "mrow"):
            return [item for c in node for item in visit(c)]
        attrs = tuple(sorted(node.attrib.items()))
        if not len(node):
            return [(name, attrs, node.text or "")]
        items = [("begin", name, attrs)]
        for child in node:
            if tag(child) in ("mspace", "annotation"):
                continue
            # Do not conflate a subscript on the last letter with one on a whole group.
            items.append(("slot", name))
            items.extend(visit(child))
        items.append(("end", name))
        return items

    try:
        return visit(ET.fromstring(html)) or None
    except (ET.ParseError, RecursionError):
        return None


def render_all(sources):
    unique = list(dict.fromkeys(sources))
    proc = subprocess.run(
        ["node", "-e", _RENDER],
        input=json.dumps([strip_display(s) for s in unique]),
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    version, results = json.loads(proc.stdout)
    return version, {
        s: mathml_tokens(html) if html else None for s, html in zip(unique, results, strict=True)
    }


def paired_mathml(rows, base, methods):
    """Use the same GT-parseable rows for all systems. Charge failed predictions one."""
    rows = [r for r in rows if r["task"] == "formula"]
    all_systems = {"baseline": base, **methods}
    ids = [r["sample_id"] for r in rows]
    version, trees = render_all(
        [r["gt"] for r in rows] + [sys[k]["pred"] for sys in all_systems.values() for k in ids]
    )
    results = {
        "katex": version,
        "total": len(rows),
        "gt_failed": [r["sample_id"] for r in rows if not trees[r["gt"]]],
        "methods": {},
    }
    for name, system in all_systems.items():
        results["methods"][name] = {}
        for tier in ("all", "target", "simple"):
            paired = []
            failed = 0
            for r in rows:
                k = r["sample_id"]
                if tier != "all" and r["tier"] != tier:
                    continue
                gt = trees[r["gt"]]
                x, y = [trees[s[k]["pred"]] for s in (base, system)]
                failed += y is None
                if gt is None:
                    continue

                def loss(t, gt=gt):
                    return min(1.0, distance(gt, t) / len(gt)) if t else 1.0

                paired.append(
                    (
                        loss(x),
                        loss(y),
                        x is not None and y == x and base[k]["pred"] != system[k]["pred"],
                    )
                )
            n = len(paired)
            results["methods"][name][tier] = dict(
                n=n,
                pred_failed=failed,
                error=sum(b for _, b, _ in paired) / n if n else None,
                exact=sum(b == 0 for _, b, _ in paired),
                wins=sum(a > b for a, b, _ in paired),
                losses=sum(a < b for a, b, _ in paired),
                harm=sum(a == 0 < b for a, b, _ in paired),
                same_tree_edits=sum(c for _, _, c in paired),
            )
    return results
