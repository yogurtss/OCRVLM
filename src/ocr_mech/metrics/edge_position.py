"""Paired direction contrasts, averaging the two fragment choices inside each pair."""

from statistics import fmean

from ..data.edge_position import NAMES
from .stop_probe import extra_match, _estimate


def direction(trials, key):
    """Positive for stronger onset interference from above or stop interference from below."""
    sign = 1 if key == "start" else -1
    return sign * fmean(
        trials["below_" + half][key] - trials["above_" + half][key] for half in ("head", "tail")
    )


def summarize(records, pairs, model):
    if not records or len(records) != len(pairs):
        raise ValueError("Missing directional cases")
    for r, (a, b) in zip(records, pairs, strict=True):
        if (r["target"], r["donor"]) != (a["sample_id"], b["sample_id"]):
            raise ValueError("Wrong pair")
    for history in ("trials", "annotated"):
        for key in ("start", "end"):
            eligible = [
                r[history] for r in records if r[history]["clean"][key] is not None
            ]
            if not eligible:
                raise ValueError(f"No measurable {key} in {history}")
            meta = dict(
                model=model, history=history, test=key, attempted=len(records), n=len(eligible)
            )
            for name in NAMES:
                group = [r[name] for r in eligible]
                generated = [r["trials"][name] for r in records]
                observed = [
                    r["trials"][name] for r in records if r[history]["clean"][key] is not None
                ]
                flags = ("argmax_start", "onset_matches") if key == "start" else (
                    "argmax_stop", "prefix_matches"
                )
                yield dict(
                    **meta,
                    condition=name,
                    **_estimate([t[key] for t in group]),
                    argmax=sum(t[flags[0]] for t in group),
                    matches=sum(t[flags[1]] for t in observed) if history == "trials" else None,
                    truncated_all=sum(t["truncated"] for t in generated),
                    empty_all=sum(not t["ids"] for t in generated),
                    donor_hits_all=sum(
                        extra_match(t["pred"], a["gt"], b["gt"])
                        for t, (a, b) in zip(generated, pairs, strict=True)
                    ),
                )
            yield dict(
                **meta,
                condition="contrast",
                **_estimate([direction(v, key) for v in eligible]),
            )
