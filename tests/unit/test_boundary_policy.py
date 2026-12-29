from copy import deepcopy

import pytest

from ocr_mech.metrics import boundary_policy as metrics
from ocr_mech.tracing import boundary_policy as policy


class Decode:
    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens and 0 not in ids and 8 not in ids
        return "".join(" abcdefgh"[i] for i in ids)


def pretend():
    keys = list(policy.TRAJECTORIES)
    choices = [[1, 2, 3, 4, 5, 6, 0] for k in keys]
    seen = [[0, 0, 0, 1, 8, 1, 1] for k in keys]
    choices[keys.index("isolated")] = [1, 2, 3, 4, 8, 8, 0]
    choices[keys.index("bottom")] = [1, 2, 3, 4, 5, 6, 7]
    out = policy.replay(Decode(), {0, 8}, choices, seen, 7)
    out.pop("repeat")
    return out


def test_histories_only_shared_within_one_policy():
    source, owner, first, later, n, veto = policy.layout()
    for i, (a, b, k, c) in enumerate(policy.TRAJECTORIES.values()):
        assert source[first[i]] == a and source[later[i]] == b and k == n[i]
        assert source[veto[i]] == (c if c is not None else b)
        assert owner[first[i]] == owner[later[i]] == owner[veto[i]] == i
    assert owner[first[0]] != owner[first[1]] and source[first[0]] == source[first[1]]


def test_replay_can_only_preempt_after_the_specified_prefix():
    out = pretend()
    assert out["original"]["pred"] == "abcdef"
    assert out["stop"]["pred"] == ""
    assert out["first_stop"]["pred"] == "a"
    assert out["three_stop"]["pred"] == "abcd"
    assert out["bottom"]["truncated"]
    assert not out["bottom_top"]["truncated"]
    assert out["isolated"] == out["three_stop"]


def test_replay_respects_own_eos_and_validates_budget():
    n = len(policy.TRAJECTORIES)
    seq = [[8, 1] for _ in range(n)]
    out = policy.replay(Decode(), {0, 8}, seq, seq, 2)
    assert all(not r["pred"] and not r["truncated"] for r in out.values())
    with pytest.raises(ValueError):
        policy.replay(Decode(), {0}, [[1]] * n, [[0]] * n, 3)
    with pytest.raises(ValueError):
        policy.replay(Decode(), {0}, seq, seq[:-1], 2)


def test_early_stop_cannot_replace_lexical_ids():
    out = pretend()
    out["first_stop"]["ids"] = [2]
    with pytest.raises(ValueError, match="nonterminal"):
        metrics.check(out)
    out = pretend()
    out["stop"]["truncated"] = True
    with pytest.raises(ValueError, match="censored"):
        metrics.check(out)


def test_score_keeps_all_rows_and_has_consistent_delta():
    readings = pretend()
    traces = {k: dict(identity=0, duplicate=0, repeated=True, readings=deepcopy(readings))
              for k in ("x", "y")}
    rows = [dict(sample_id=k, group_id=i, gt="abcd", meta=dict(row_index=i))
            for i, k in enumerate(traces)]
    links = {j: dict(above=dict(donor=2, control=4), below=dict(donor=3, control=5))
             for j in range(2)}
    labels = {0: "abcd", 1: "abcd", 2: "ijkl", 3: "jklm", 4: "momo", 5: "oppo"}
    results = {(r["method"], r["reference"]): r
               for r in metrics.summarize(rows, traces, links, labels)}
    x = results["three_stop", "original"]
    assert x["n"] == x["target"] == x["groups"] == x["same_ids"] == 2
    assert x["rescued"] == 2 and x["delta"] == x["ci_low"] == x["ci_high"] == 0.5
    assert results["bottom", "original"]["truncated"] == 2
    assert results["top_bottom", "bottom_top"]["delta"] == 0
    labels[0] = "z"
    with pytest.raises(ValueError, match="label"):
        list(metrics.summarize(rows, traces, links, labels))
