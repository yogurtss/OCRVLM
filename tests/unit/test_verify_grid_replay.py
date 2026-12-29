from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import verify_grid_replay
    return verify_grid_replay


def test_counts_different_tokenization_even_when_text_matches(replay):
    rows = [dict(sample_id="a")]
    saved = dict(a=dict(pred="ab", token_ids=[3]))
    direct = dict(a=dict(pred="ab", token_ids=[1, 2], masked_input=True))
    result = replay.masks_and_changes(rows, {"grid_line": direct}, {"grid_line": saved}, "grid_line")
    assert result == dict(masked=1, mask_drift=1, text_drift=0, id_drift=1)
    direct["a"]["pred"] = "ac"
    result = replay.masks_and_changes(
        rows, {"grid_fields": direct}, {"grid_fields": saved}, "grid_fields"
    )
    assert result["text_drift"] == 1 and result["id_drift"] == ""


def test_fresh_run_requires_same_model_weights_and_original_options(replay):
    names = ["baseline", "line_prefilter", "filtered_fields", "grid_line", "grid_fields"]
    opts = {n: dict(engine=n) for n in names}
    cfg = dict(models=dict(x="modelA"), seed=1, runtime="native", methods=opts, optional_methods={})
    original = dict(model="modelA", seed=1, runtime="native", methods=opts, local_weights="one",
             manifest_sha256="stable")
    replay.check_protocol(cfg, "x", original, original, "stable")
    for k in ("local_weights", "runtime", "model", "seed", "manifest_sha256"):
        with pytest.raises(ValueError, match=k):
            replay.check_protocol(cfg, "x", original, dict(original, **{k: "changed"}), "stable")
    with pytest.raises(ValueError, match="grid_fields"):
        replay.check_protocol(cfg, "x", original, dict(original, methods=dict(opts, grid_fields={})), "stable")
