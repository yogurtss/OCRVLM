from collections import Counter
import numpy as np
from scipy.stats import spearmanr


def matched(selected, specs, rng):
    result = []
    for i, n in Counter(layer for layer, head in selected).items():
        pool = list(range(specs[i].count))
        result.extend((i, h) for h in rng.sample(pool, n))
    return result


def correlation(a, b):
    if a.nunique() < 2 or b.nunique() < 2:
        return None
    return float(spearmanr(a, b).statistic)


def select(df, ctx, rng):
    table = df.groupby(["split", "factor", "layer", "head"]).aligned_effect.mean()
    discovery = table.loc["discovery"]
    selection = table.loc["selection"]
    result = dict(
        criterion="discovery signed ranking, k maximizing selection sum / sqrt(k)",
        stability={},
        negative={},
        validation={},
    )
    for factor in ("visual", "prior"):
        scores = discovery.loc[factor].sort_values(ascending=False)
        rank = scores.index.tolist()
        valid = selection.loc[factor].reindex(scores.index)
        trials = {
            k: float(valid.iloc[:k].sum() / np.sqrt(k))
            for k in ctx.limits["head_k"]
            if k <= len(rank)
        }
        k = max(trials, key=trials.get)
        result[factor] = rank[:k]
        result["negative"][factor] = scores[scores < 0].index.tolist()
        result["validation"][factor] = trials
        result["stability"][factor] = correlation(scores, valid)
    v, p = (set(result[f]) for f in ("visual", "prior"))
    result["overlap"] = sorted(v & p)
    result["jaccard"] = len(v & p) / len(v | p)
    result["spearman"] = correlation(discovery.loc["visual"], discovery.loc["prior"])
    null = [
        len(v & set(matched(result["prior"], ctx.adapter.specs, rng)))
        for _ in range(ctx.limits["bootstrap"])
    ]
    result["layer_matched_overlap_mean"] = float(np.mean(null))
    result["overlap_p"] = (1 + sum(x >= len(v & p) for x in null)) / (1 + len(null))
    return result
