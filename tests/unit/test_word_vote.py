from ocr_mech.interventions.word_vote import decide
from ocr_mech.metrics.word_vote import summarize


def record(**kw):
    words = dict(
        raw="work",
        padded="work",
        gap="wor k",
        spaced="word",
        reverse="rd wo",
        left="wo",
        right="rk",
    )
    return {k: dict(pred=v, truncated=False) for k, v in (words | kw).items()}


def test_no_fallback_votes_and_ties():
    assert decide(record())["separated"] == "work"
    observed = record(gap="wor d", reverse="")
    assert decide(observed)["separated"] == "word"
    assert decide(observed)["majority"] == "work"
    observed["gap"]["truncated"] = True
    assert decide(observed)["separated"] == "work"
    assert decide(record(gap="word", right="rd"))["double"] == "word"


def test_vote_on_pairs_is_joint():
    records = [record(gap="word"), record(spaced="work", reverse="")]
    rows = [
        dict(gt=a, alternative=b, group_id="1", kind=k, meta={"pair": "p"})
        for a, b, k in (("word", "work", "changed"), ("work", "word", "regular"))
    ]
    results = {(r["method"], r["kind"]): r["exact"] for r in summarize(rows, records)}
    assert results["raw", "pair"] == 0
    assert results["separated", "pair"] == 1
