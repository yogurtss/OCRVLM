"""Free separator continuation and native character errors on natural manuscript lines."""

from collections import defaultdict
import re

from .dataset_scores import matrix_pair
from .evidence import measure
from .stop_probe import _estimate


def count(text):
    n = len(re.findall("[|｜]", text))
    serial = n >= 4 and len(re.findall("[一-鿿]", text)) >= 6
    return dict(serial=int(serial), any_mark=int(n > 0), marks=n)


def continuation(trials):
    """Each trial is one document. First assigned ID excluded by the decoder."""
    if not trials:
        return
    summaries = [dict((k, count(row["pred"])) for k, row in t["reads"].items()) for t in trials]
    for measure_name in ("serial", "marks", "any_mark"):
        scores = defaultdict(list)
        for summary in summaries:
            for view in ("original", "masked"):
                for mode in ("replay", "bar", "dot"):
                    key = view + "_" + mode
                    scores[key].append(summary[key][measure_name])
                scores[view + "_contrast"].append(
                    scores[view + "_bar"][-1] - scores[view + "_dot"][-1]
                )
            scores["interaction"].append(
                scores["masked_contrast"][-1] - scores["original_contrast"][-1]
            )
        for name, values in scores.items():
            yield dict(panel="continuation", outcome=measure_name, method=name, n=len(values),
                       total=sum(values), **_estimate(values))


def summarize(rows, raw, filtered, observations, protected):
    keys = {r["sample_id"] for r in rows}
    if len(keys) != len(rows) or not keys or keys != raw.keys() or keys != filtered.keys():
        raise ValueError("Missing or repeated rows")
    exposed = {k for k in keys if filtered[k]["masked_input"]}
    if exposed != observations.keys() or not protected <= exposed:
        raise ValueError("Missing masked line or selecting by outcome")
    if len({r["group_id"] for r in rows if r["sample_id"] in exposed}) != len(exposed):
        raise ValueError("Continuation intervals require one image per document")
    pool = dict(baseline=raw, line_prefilter=filtered)
    for method in ("grid_line", "native_replay", "strip", "once", "always"):
        pool[method] = dict(filtered)
    original_drift = masked_drift = calls = 0
    trials = []
    for row in rows:
        key = row["sample_id"]
        if key not in exposed:
            continue
        trials.append(observations[key])
        v = trials[-1]["reads"]
        original_drift += v["original_replay"]["ids"] != raw[key]["token_ids"]
        replay = v["masked_replay"]
        masked_drift += replay["ids"] != filtered[key]["token_ids"]
        calls += bool(v["once"]["edited"])
        pool["native_replay"][key] = replay
        pool["strip"][key] = dict(pred=re.sub("[|｜]", "", replay["pred"]))
        for method in ("once", "always"):
            pool[method][key] = v[method]
        if key in protected:
            pool["grid_line"][key] = raw[key]

    counts = dict(exposed=len(exposed), intercepted=calls, protected=len(protected),
                  original_drift=original_drift, masked_drift=masked_drift)
    for effect in continuation(trials):
        yield dict(**counts, **effect)
    pairs = [("baseline", method, True) for method in pool]
    pairs += [(ref, method, True) for ref in ("native_replay", "line_prefilter")
              for method in ("grid_line", "strip", "once", "always")]
    for score in measure(rows, pool, matrix_pair, pairs):
        seen = pool[score["method"]]
        stats = [count(seen[r["sample_id"]]["pred"]) for r in rows]
        yield dict(panel="reading", outcome="cer", **counts, **score,
                   **{k: sum(x[k] for x in stats) for k in stats[0]})
