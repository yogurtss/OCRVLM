import numpy as np
from scipy.stats import false_discovery_control


def interval(values, count, seed):
    x = np.array(values, dtype=float)
    if not len(x):
        return dict(n=0, mean=None, ci=None, p=None)
    result = dict(n=len(x), mean=float(x.mean()), ci=None, p=None)
    if len(x) > 1:
        rng = np.random.default_rng(seed)
        means = rng.choice(x, size=(count, len(x))).mean(1)
        result["ci"] = np.quantile(means, [0.025, 0.975]).tolist()
        random = (rng.choice([-1, 1], size=(count, len(x))) * x).mean(1)
        result["p"] = float((1 + sum(abs(random) >= abs(x.mean()))) / (1 + count))
    return result


def compare(frame, keys, metric, cfg):
    table = []
    for key, part in frame.groupby(keys):
        means = part.groupby("template_id")[metric].mean()
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        table.append({**row, **interval(means, cfg["limits"]["bootstrap"], cfg["seed"])})
    valid = [r for r in table if r["p"] is not None]
    if valid:
        for row, q in zip(valid, false_discovery_control([r["p"] for r in valid])):
            row["q"] = float(q)
    return table
