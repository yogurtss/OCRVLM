"""One optional policy for heterogeneous, typed document regions.

A valid short line is handled once by the monotone reader. Use resampling
where this reader does not apply. Never chain a second edit on a changed
hypothesis: all branches use the same original greedy reading.
"""

from .partition import eligible


def needs_view(image, task, baseline, primary):
    if task not in {"text", "table", "formula"}:
        return False
    text = baseline["pred"]
    if not text or baseline["at_limit"] or primary != text:
        return False
    # Keep even a refusal from the short-line reader. In particular, a veto on
    # line count must never be reinterpreted as permission to replace the line.
    if task == "text":
        return len(text) >= 8 and not eligible(image, text)
    return True


def review(adapter, decode, image, task, baseline, limit, primary, options):
    if not needs_view(image, task, baseline, primary[0]):
        return primary
    from .view_fusion import two_views

    pred, n, trace = two_views(adapter, decode, image, task, baseline, limit, **options)
    return (
        pred,
        n,
        dict(
            trace, route="resampled" if pred != baseline["pred"] else "unchanged", second_view=True
        ),
    )


def from_components(root, rows, base, cover, views, cover_options, view_options, policy):
    """Quality-only replay with the same route. Do not infer runtime from these records."""
    from PIL import Image

    expected = dict(
        cover_options, second_view={k: v for k, v in view_options.items() if k != "engine"}
    )
    if view_options["engine"] != "view_fusion" or expected != policy:
        raise ValueError("The policies did not use the specified component settings")
    result = {}
    for row in rows:
        k = row["sample_id"]
        with Image.open(root / row["image"]) as image:
            use = needs_view(image, row["task"], base[k], cover[k]["pred"])
        result[k] = views[k] if use else cover[k]
    return result
