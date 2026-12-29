from copy import deepcopy

import pytest

from ocr_mech.metrics.local_agreement import summarize


def example():
    cases = [
        dict(sample_id=str(i), group_id=str(i), gt="来往", source="viscgec", task="text")
        for i in range(3)
    ]
    base = {str(i): dict(pred=p) for i, p in enumerate(("来往", "未往", "来往"))}
    empty = dict(skipped=True, proposals=[])
    item = dict(gaps=[6, -1, -2, -1, 0, -5, 4], box=[0, 40], after=-4.5)
    other = dict(gaps=[-2, -1, -2, -1, 0, -5, 4], box=[10, 50], after=-17)
    q = dict(pred="来往", margin=-0.7, full=-1, cover=0,
             locations=dict(cursor=dict(x=0.25)), required=1, adjacent={"right": [2, -2]},
             local=dict(cursor=item, uniform=other, fixed=other))
    s = dict(skipped=False, proposals=[q], drift=1, searched=2)
    z = deepcopy(s)
    z["proposals"][0].update(pred="来住", adjacent={}, required=1)
    return cases, base, {"0": empty, "1": s, "2": z}


def test_paired_comparisons_keep_skips_and_separate_reference_ceilings():
    rows = list(summarize(*example(), legacy=True))

    def find(ref, name):
        result, = [r for r in rows if r["reference"] == ref and r["method"] == name]
        return result

    strict = find("uniform_strict", "strict")
    assert strict["n"] == 3 and strict["changed"] == 2
    assert strict["rescued"] == strict["harmed"] == 1
    assert strict["skipped"] == 1 and strict["drift"] == 2
    assert strict["possible_savings"] == strict["possible_rescues"] == 1
    assert strict["better_sites"] == strict["worse_sites"] == 1
    assert strict["cursor_moves"] == strict["proposals"] == 2
    assert find("fixed_strict", "strict")["changed"] == 2
    assert find("baseline", "one_side")["cer"] == 0
    assert find("baseline", "absolute")["changed"] == 0


def test_no_fixed_heads_or_proposals_are_required_for_other_architectures():
    cases, base, raw = example()
    for data in raw.values():
        data["proposals"].clear()
    items = list(summarize(cases, base, raw, legacy=False))
    assert items and not any(r["changed"] or r["available"] for r in items)
    assert not any(r["method"].startswith("fixed_") for r in items)


def test_duplicate_or_missing_traces_fail():
    cases, base, raw = example()
    raw["2"]["proposals"] *= 2
    with pytest.raises(ValueError, match="Repeated proposal"):
        list(summarize(cases, base, raw, legacy=False))
    del raw["2"]
    with pytest.raises(ValueError, match="Missing"):
        list(summarize(cases, base, raw, legacy=False))
