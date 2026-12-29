from pathlib import Path
import sys

import pytest
import torch

from ocr_mech.metrics import repeated_words as rw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_repeated_words as audit
import read_repeated_words as reader


class Stub:
    all_special_ids = []
    extra = [" house", " brown", "house", "brown"]

    def encode(self, s, **kwargs):
        ids = []
        while s:
            tok = next((x for x in self.extra if s.startswith(x)), None)
            ids.append(256 + self.extra.index(tok) if tok else ord(s[0]))
            s = s[len(tok) if tok else 1:]
        return ids

    def decode(self, seq, **kwargs):
        return "".join(chr(i) if i < 256 else self.extra[i-256] for i in seq)


def test_identical_history_with_local_and_remote_exclusions():
    t = Stub()
    p = rw.plan(t, "My house is brown and their house is old.")
    q, = p["queries"]
    a, b = q["mask"]
    i, j = q["remote"]
    assert b-a == j-i and a < b <= i < j < len(q["variants"]["retry"])
    assert q["left"] == "My house is brown and their"
    assert t.decode(q["variants"]["retry"][a:b]) == " house"
    assert {t.decode(z) for z in q["variants"].values()} == {q["left"]}
    assert len(q["variants"]["split"]) == len(q["variants"]["elsewhere"])
    assert q["variants"]["split"] != q["variants"]["elsewhere"]
    assert len(q["variants"]["split"]) == len(q["variants"]["retry"])+5


def test_rules_exclude_substrings_unauditable_prefixes_and_first_mentions():
    t = Stub()
    assert rw.plan(t, "horse horseman _horse stone")["repeated"] == 0
    assert rw.plan(t, "house house")["aligned"] == 0
    assert rw.plan(t, "house is haunted house", 5)["status"] == "unsupported"
    many = rw.plan(t, "one house and the house "*20)
    assert many["repeated"] > rw.MAX_QUERIES == len(many["queries"])
    assert many["queries"][1]["previous"] == many["queries"][0]["start"]


def test_reject_conflicting_nonlocal_and_retry_changes():
    before = "house"
    cases = dict(retry=before, mask="hause", remote=before, split="houze", elsewhere=before)
    decision = rw.choose(before, cases)
    assert decision["local_mask"] == "hause" and decision["local_split"] == "houze"
    assert decision["either"] == before
    assert rw.choose(before, dict(cases, remote=None))["local_mask"] == before
    assert rw.choose(before, dict(cases, remote="hause"))["local_mask"] == before
    assert rw.choose(before, dict(cases, retry="houze"))["local_mask"] == before
    for new in ["House", "HOUSE", "h0use", "", None, "houses", "haute"]:
        assert not rw.one_letter(before, new)


def test_apply_simultaneously_only_to_a_verified_repeat():
    tok = Stub()
    raw = "The house is brown and their house is old."
    plan = rw.plan(tok, raw)
    readings = {k: dict(word="hause" if k == "mask" else "house", tokens=[1])
                for k in ("mask", "retry", "remote", "split", "elsewhere")}
    answer = rw.revise(tok, raw, plan, [readings])
    assert answer["results"]["local_mask"]["pred"] == "The house is brown and their hause is old."
    assert answer["results"]["baseline"]["pred"] == raw
    assert rw.revise(tok, raw, plan, [readings], 4)["results"]["local_mask"]["refused"]
    with pytest.raises(ValueError):
        rw.revise(tok, raw.replace("brown", "black"), plan, [readings])
    with pytest.raises(ValueError):
        rw.revise(tok, raw, plan, [])


def test_attention_exclusion_leaves_prompt_and_current_query_intact():
    record = dict(position_ids=torch.arange(12), attention_mask=torch.ones(1, 12))
    updated = reader.exclude(record, [2, 5], 5)
    assert record["attention_mask"].all()
    assert updated["position_ids"] is record["position_ids"]
    assert updated["attention_mask"].tolist() == [[1]*7 + [0]*3 + [1]*2]
    for bad in ([-1, 1], [1, 1], [2, 7]):
        with pytest.raises(ValueError):
            reader.exclude(record, bad, 5)


def test_paired_templates_score_the_last_mention_without_dropping_misses():
    rec = dict(normal="house", altered="hause", line="My {} is new.", last="Their {} was sold.",
               middle="We moved.")
    texts = {code: audit.printed.study.transcript(rec, code[0], "repeat_"+code[1]) for code in audit.CASES}
    valid = audit.positioned("type", {"record": rec}, texts)
    assert valid["last_OX"] == 1 and valid["all_four"] and valid["edits"] == 0
    wrong = audit.positioned("type", {"record": rec}, dict(texts, OX=texts["OO"], XX=""))
    assert not wrong["last_OX"] and not wrong["mixed"] and wrong["missing_XX"]
    assert wrong["pages"] == 1 and valid["chars"] == wrong["chars"] and wrong["edits"] > 0
