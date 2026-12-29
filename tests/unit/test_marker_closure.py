from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_marker_closure as markers


LABELS = ["[3]", "[8]"]


def item(pred, cap=False):
    return dict(pred=pred, truncated=cap)


def test_forced_tag_and_native_tag_have_different_prefixes():
    text = item("正文区域[8]尾部内容[8]", True)
    forced = markers.decode(text, "原文", LABELS, "forced")
    assert forced[:3] == ("正文区域", "正文区域", "尾部内容[8]")
    assert forced[-1]["capped_closed"] == 1
    native = markers.decode(text, "原文", LABELS, "native")
    assert native[:3] == ("原文", None, "")
    assert native[-1]["read_end"] and not native[-1]["closed"]
    ordered = item("前文[8][3]正文区域[8]尾部内容")
    assert markers.decode(ordered, "原文", LABELS, "native")[2] == "尾部内容"
    assert markers.decode(None, "原文", LABELS, "forced")[:3] == ("原文", None, "")


def test_neighbor_in_discarded_text_is_separate_from_final_output():
    links = {1: dict(below=dict(donor=2, control=3))}
    texts = {1: "正文目标", 2: "尾部邻行", 3: "控制片段"}
    stats = markers.link_counts(texts[1], "正文目标尾部邻行", texts[1], texts[1], texts[2],
                                1, links, texts)
    assert stats["target"] == stats["lost_neighbor"] == stats["neighbor_tail_only"] == 1
    assert stats["neighbor"] == stats["neighbor_inside"] == stats["lost_target"] == 0
    old = "正文目标尾部邻行"
    fallback = markers.link_counts(texts[1], old, old, None, "", 1, links, texts)
    assert fallback["neighbor"] == 1 and fallback["neighbor_inside"] == 0


def test_count_false_end_and_include_lines_without_probes():
    rows = [dict(sample_id=k, gt="clean", group_id=k) for k in ("a", "b")]
    baseline = {k: dict(pred="clean", at_limit=False) for k in ("a", "b")}
    readings = dict(a=dict(forced=dict(start=item("clean[8]"))))
    stats = markers.summarize(rows, baseline, readings, LABELS, None, "forced", "start")
    assert stats["eligible"] == stats["closed"] == stats["false_closures"] == 1
    assert stats["n"] == 2 and stats["changed"] == 0

def test_retain():
    assert markers.retain("原文，旁边", "原文,旁边") == "原文，旁边"
    assert markers.retain("原文", "内容[10]反复") == "原文"
    assert markers.retain("这一行文字下一行", "这一行文字") == "这一行文字"
