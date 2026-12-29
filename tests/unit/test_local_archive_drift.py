from pathlib import Path

import pytest


def test_comparison_separates_old_head_replay_from_the_new_cursor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from audit_localization import compare

    scores = dict(d_near=6, d_far=0, d_blank=0, shift_drop=4, d_rend_a=-6, d_rend_b=6,
                  p_rend=0, disc_rend=6, blank_cal=6, far_cal=6, cal_diff=6)
    q = dict(pred="由", cx=0.25, span=[0, 1, 0, 1], step=1, step_margin=-1,
             full_vlm=-1, cover_vlm=0, dual_ab=scores)
    row = dict(base="甲", gt="由", suite="dev", sample_id="one", n_cands=1, cands=[q])
    original = dict(gaps=[6, 0, 2, 2, 0, -6, 6], after=-1)
    other = dict(gaps=[0] * 7, after=-9)
    p = dict(pred="由", locations=dict(fixed=dict(x=0.2500001), cursor=dict(x=0.75)),
             required=0, adjacent={}, margin=-1, full=-1, cover=0,
             local=dict(fixed=original, cursor=other, uniform=other), span=q["span"], step=1)
    obs = dict(protocol=dict(id="one", suite="dev", base="甲"), result=dict(proposals=[p]))
    out = compare(row, obs)
    assert out["shared"] == out["moved_cursor"] == 1
    assert out["moved_fixed"] == out["strict_different"] == 0
    p["local"]["fixed"] = other
    changed = compare(row, obs)
    assert changed["strict_different_same_pool"] == changed["strict_latest_edits"] == 1
    obs["result"]["proposals"].clear()
    removed = compare(row, obs)
    assert removed["changed_pool"] == removed["strict_different"] == 1
    assert removed["strict_different_same_pool"] == 0
    obs["protocol"]["base"] = "田"
    with pytest.raises(ValueError, match="baseline"):
        compare(row, obs)
