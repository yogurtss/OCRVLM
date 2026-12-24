"""Paired document designs. Indices are Unicode offsets before typesetting."""

from functools import lru_cache
from pathlib import Path
import random
import re

from PIL import Image, ImageFilter, ImageFont

from ..config import read, digest
from .render import glyph, local_font
from .shuffle import allowed, swap


def articles(dataset):
    for g, (genre, spec) in enumerate(dataset["genres"].items()):
        for j, fields in enumerate(spec["items"]):
            text = spec["template"].format(*fields)
            # Locate placeholders, even if the same word also appears elsewhere.
            indices = [
                len(spec["template"].split("{" + str(k) + "}")[0].format(*fields))
                for k in (0, 3, 4)
            ]
            yield (
                f"{genre}{j}",
                text,
                indices,
                ("discovery", "selection", "heldout")[min(g // 2, 2)],
            )


def mark(start, normal, changed, tag="target"):
    return dict(start=start, normal=normal, changed=changed, tag=tag)


def minimal(start, normal, changed):
    # Retain a neighbouring anchor for insertion/deletion to keep both readings nonempty.
    while min(len(normal), len(changed)) > 1 and normal[0] == changed[0]:
        start += 1
        normal, changed = normal[1:], changed[1:]
    while min(len(normal), len(changed)) > 1 and normal[-1] == changed[-1]:
        normal, changed = normal[:-1], changed[:-1]
    return mark(start, normal, changed)


def pair(text, pos, tag="target"):
    word = text[pos : pos + 2]
    return mark(pos, word, word[::-1], tag)


def passage(n, seed):
    """Exact-length sentence filler for position controls, with no cut words."""
    sentences = [
        "天气很好。",
        "大家都来了。",
        "现场很热闹。",
        "参观的人很多。",
        "记录整理完毕。",
        "主持人宣布开场。",
        "我们提前到了会场。",
        "我们一起商量了行程。",
        "清晨，大家准时到达。",
        "展厅内摆放着各式样品。",
        "大家沿着标记依次参观。",
        "工作人员发放了参观手册。",
        "志愿者在入口处提醒大家排队。",
        "几位老师带着学生在门前合影留念。",
        "这次展览吸引了许多外地的参观者。",
        "下午，志愿者带大家参观了新开放的展馆。",
        "展厅西侧设有一个小型放映室，里面正在播放本次活动的介绍短片。",
        "负责接待的老师告诉我们，展品来自不同的城市，有些是第一次对外展出。",
        "为了让更多人了解活动的安排，主办方还在入口附近设置了两块电子屏幕。",
        "参观结束以后，每位同学都可以在留言簿上写下自己最感兴趣的内容。",
        "走廊尽头的墙上挂着一幅地图，上面标出了各个展区的名称和参观路线。",
    ]
    rng = random.Random(seed)
    result = ""
    while n:
        choices = [s for s in sentences if len(s) == n or len(s) <= n - 5]
        if not choices:
            raise ValueError(f"Cannot construct {n} characters")
        pick = rng.choice(choices)
        result += pick
        n -= len(pick)
        if any(len(s) == len(pick) and s != pick for s in sentences) or len(pick) > 12:
            sentences.remove(pick)
    return result


def designs(cfg):
    ds, opt = cfg["dataset"], cfg["study"]
    for doc, text, (early, mid, late), split in list(articles(ds))[: opt["articles"]]:
        for kind in opt["experiments"]:

            def make(group, canonical, marks, states, doc=doc, split=split, kind=kind, **extra):
                return dict(
                    doc=doc,
                    split=split,
                    experiment=kind,
                    group=f"{doc}_{kind}_{group}",
                    canonical=canonical,
                    marks=marks,
                    states=states,
                    **extra,
                )

            if kind in ("main", "density"):
                counts = [3, 5, 10] if kind == "main" else [2, 5, 10, 20]
                order = [mid]
                candidates = list(allowed(text, True))
                random.Random(f"{cfg['seed']}-{doc}").shuffle(candidates)
                for pos in candidates:
                    if all(abs(pos - i) > 1 for i in [early, late, *order]):
                        order.append(pos)
                    if len(order) == max(counts):
                        break
                if len(order) != max(counts):
                    raise ValueError("Too few disjoint positions")
                states = {"normal": [], "middle": [0]}
                if kind == "main":
                    states.update(early=[len(order)], late=[len(order) + 1])
                    order.extend([early, late])
                states.update({f"n{n}": list(range(n)) for n in counts})
                yield make(
                    "base",
                    text,
                    [pair(text, p) for p in order],
                    states,
                    mask_indices=[0, 10, 11] if kind == "main" else [0],
                )
            elif kind == "remote":
                guard = opt["guard"]
                if guard < 0:
                    raise ValueError("Invalid guard")
                rng = random.Random(f"{cfg['seed']}-{doc}-remote")
                before, after = [], []
                positions = list(allowed(text, True))
                rng.shuffle(positions)
                for pos in positions:
                    side = (
                        before
                        if pos + 2 <= mid - guard
                        else after
                        if pos >= mid + 2 + guard
                        else None
                    )
                    if side is not None and len(side) < 9 and all(abs(pos - i) > 1 for i in side):
                        side.append(pos)
                if min(len(before), len(after)) < 9:
                    raise ValueError("Not enough remote swaps")
                targets = [pair(text, p) for p in [mid, *before, *after]]
                yield make(
                    "base",
                    text,
                    targets,
                    dict(
                        normal=[],
                        middle=[0],
                        before=list(range(10)),
                        after=[0, *range(10, 19)],
                        both=[0, *range(1, 6), *range(10, 14)],
                    ),
                    mask_indices=[0],
                )
            elif kind in ("length", "layout", "position"):
                phrase = "需要一周左右才能完成"

                sizes = opt["lengths"] if kind == "length" else [200]
                for n in sizes:
                    for frac in opt["positions"] if kind == "position" else [0.5]:
                        k = round((n - len(phrase)) * frac)
                        if not 0 <= k <= n - len(phrase):
                            raise ValueError("Invalid length or target fraction")
                        tail = n - k - len(phrase)
                        s = passage(k, doc + "left") + phrase
                        if tail:
                            s += "。" + passage(tail - 1, doc + "right")
                        p = k + 4
                        cols = opt["columns"]
                        placements = (
                            dict(
                                start=0, middle=cols // 2, end=cols - 2, wrap=cols - 1, paragraph=0
                            )
                            if kind == "layout"
                            else {"fixed": p % cols}
                        )
                        for label, col in placements.items():
                            yield make(
                                f"{n}_{frac}_{label}",
                                s,
                                [pair(s, p)],
                                {"normal": [], "swap": [0]},
                                pad=(col - p) % cols,
                                paragraph=p if label == "paragraph" else None,
                                slots=max(opt["lengths"]) if kind == "length" else n + cols * 2,
                                placement=label,
                            )
            elif kind == "history":
                for gap in opt["gaps"]:
                    intro = passage(25, doc) + "这次活动的主题是人工智能"
                    bridge = {5: "，历时一周", 10: "，整个过程需要花一周"}.get(gap)
                    if bridge is None:
                        bridge = "。" + passage(gap - 15, doc) + "主办方介绍，活动预计持续一周"
                    assert len(bridge) == gap
                    s = intro + bridge + "左右，感兴趣的市民可以提前在网上预约参观。"
                    a, b = len(intro) - 2, len(intro) + gap
                    yield make(
                        str(gap),
                        s,
                        [pair(s, a, "A"), pair(s, b, "B")],
                        {"none": [], "A": [0], "B": [1], "AB": [0, 1]},
                        gap=gap,
                    )
            elif kind == "types":
                for label, normal, changed in ds["edits"]:
                    prefix = passage(80, doc) + "其中一张卡片上印着「"
                    s = prefix + normal + "」。" + passage(80, doc + "right")
                    yield make(
                        label,
                        s,
                        [minimal(len(prefix), normal, changed)],
                        {"normal": [], "edit": [0]},
                        edit_type=label,
                    )
            elif kind not in ("context", "probe", "external"):
                raise ValueError(f"Unknown experiment {kind}")

    if "context" in opt["experiments"]:
        for i, (a, b, sa, wa, sb, wb) in enumerate(ds["contexts"][: opt.get("context_pairs")]):
            for label, cue in zip(
                ["A", "weakA", "neutral", "weakB", "B", "shuffle", "random"],
                [sa, wa, "下个字", wb, sb, sa[::-1], "甲乙丙"],
            ):
                prefix = cue + "："
                yield dict(
                    doc=f"c{i}",
                    group=f"c{i}_{label}",
                    experiment="context",
                    cue=label,
                    split="discovery",
                    pad=7 - len(prefix),
                    slots=8,
                    canonical=prefix + a,
                    marks=[mark(len(prefix), a, b)],
                    states={"A": [], "B": [0]},
                )
    if "probe" in opt["experiments"]:
        for i, (split, cue) in enumerate(ds["probe"]):
            for j, (a, b, *_) in enumerate(ds["contexts"][: opt.get("context_pairs")]):
                prefix = cue + "："
                yield dict(
                    doc=f"probe{i}",
                    group=f"probe{i}_{j}",
                    experiment="probe",
                    split=split,
                    canonical=prefix + a,
                    marks=[mark(len(prefix), a, b)],
                    states={"A": [], "B": [0]},
                )
    if "external" in opt["experiments"]:
        path = Path(opt["external"])
        for item in read(path):
            if item.get("source", "vis") != "vis":
                continue
            s, p = item["y"], item["k"]
            if swap(s, [p]) != item["x"]:
                raise ValueError("Expected one adjacent swap")
            yield dict(
                doc=str(item["id"]),
                group=f"real_{item['id']}",
                experiment="external",
                split=item["split"],
                canonical=s,
                marks=[pair(s, p)],
                states={"normal": [], "swap": [0]},
                images=item.get("images", {"hand": f"{item['id']}.png"}),
                boxes=item.get("boxes"),
                columns=item.get("columns", len(s)),
            )


def rows(cfg):
    seen = set()
    for design in designs(cfg):
        states = design.pop("states")
        masks = design.pop("mask_indices", list(range(len(design["marks"]))))
        marks = design.pop("marks")
        base = design["canonical"]
        for state, active in states.items():
            text = base
            for i in sorted(active, key=lambda i: marks[i]["start"], reverse=True):
                m = marks[i]
                p = m["start"]
                assert base[p : p + len(m["normal"])] == m["normal"]
                text = text[:p] + m["changed"] + text[p + len(m["normal"]) :]
            # In the density design read the same focal site even on the normal control.
            targets = []
            for i, m in enumerate(marks):
                on = i in active
                visible = m["changed"] if on else m["normal"]
                targets.append(
                    dict(
                        **m,
                        index=i,
                        changed_on=on,
                        visible=visible,
                        stop=m["start"] + len(visible),
                        mask=i in masks,
                    )
                )
            styles = list(cfg["study"]["styles"])
            if state == "swap":
                styles.extend(design.get("images", {}))
            # Optional real photographs or handwriting aligned to this exact page.
            supplied = cfg["study"].get("paired_pages", {}).get(design["group"] + "_" + state, {})
            styles.extend(supplied)
            for style in styles:
                if style not in {
                    *cfg["study"]["sizes"],
                    *cfg["study"]["blur"],
                    "global",
                    "mask",
                    *design.get("images", {}),
                    *supplied,
                }:
                    raise ValueError(f"Unconfigured image style {style}")
                name = f"{design['group']}_{state}_{style}"
                if name in seen or not re.fullmatch(r"[\w.\-]+", name):
                    raise ValueError(f"Invalid/duplicate id {name}")
                seen.add(name)
                page = {"page": supplied[style]} if style in supplied else {}
                yield dict(
                    **design,
                    **page,
                    state=state,
                    style=style,
                    gt=text,
                    targets=targets,
                    count=len(active),
                    sample_id=name,
                    image=f"images/{name}.png",
                )


@lru_cache(maxsize=4096)
def tile(path, size, char, cell):
    font = font_at(path, size)
    g = glyph(char, font, cell)
    if not char.isspace() and g.tobytes() == glyph(chr(0x10FFFF), font, cell).tobytes():
        raise ValueError(f"Missing glyph {char}")
    return g


@lru_cache(maxsize=16)
def font_at(path, size):
    return ImageFont.truetype(path, size)


def render(row, cfg, font):
    opt = cfg["study"]
    style = row["style"]
    cell = opt["cell"]
    cols = row.get("columns", opt["columns"])
    pad = row.get("pad", 0)
    slots = row.get("slots", len(row["gt"]) + pad)
    boxes = []
    if row.get("images") and cols != len(row["gt"]) and not row.get("boxes"):
        raise ValueError("Provide explicit boxes for multi-line external images")
    for i in range(len(row["gt"])):
        idx = i + pad + (cols if i >= (row.get("paragraph") or 10**9) else 0)
        x, y = idx % cols * cell, idx // cols * cell
        boxes.append([x, y, x + cell, y + cell])
    if row.get("boxes"):
        boxes = row["boxes"]
    if "page" in row:
        img = Image.open(row["page"]).convert("L")
        if img.size != (cols * cell, ((slots + cols - 1) // cols) * cell):
            raise ValueError("Registered page must match the synthetic canvas")
    elif style in row.get("images", {}):
        img = Image.open(Path(opt["external"]).parent / row["images"][style]).convert("L")
        if not row.get("boxes"):
            t = len(row["gt"])
            boxes = [
                [round(i * img.width / t), 0, round((i + 1) * img.width / t), img.height]
                for i in range(t)
            ]
    else:
        if row.get("images"):
            with Image.open(
                Path(opt["external"]).parent / next(iter(row["images"].values()))
            ) as im:
                width, height = im.size
            if not row.get("boxes"):
                boxes = [
                    [round(i * width / cols), 0, round((i + 1) * width / cols), height]
                    for i in range(cols)
                ]
        else:
            width, height = cols * cell, ((slots + cols - 1) // cols) * cell
        img = Image.new("L", (width, height), 255)
        masked = {p for m in row["targets"] if m["mask"] for p in range(m["start"], m["stop"])}
        for i, (ch, box) in enumerate(zip(row["gt"], boxes, strict=True)):
            x, y, r, b = box
            c = min(r - x, b - y)
            size = max(1, round(c * opt["sizes"].get(style, opt["sizes"]["clear"])))
            patch = tile(font, size, ch, c)
            if i in masked:
                if style == "mask":
                    continue
                if style in opt["blur"]:
                    patch = patch.filter(ImageFilter.GaussianBlur(opt["blur"][style]))
            img.paste(patch, (x + (r - x - c) // 2, y + (b - y - c) // 2))
        if style == "global":
            img = img.filter(ImageFilter.GaussianBlur(opt["global_blur"]))
    if len(boxes) != len(row["gt"]) or any(
        not (0 <= x < r <= img.width and 0 <= y < b <= img.height) for x, y, r, b in boxes
    ):
        raise ValueError("Invalid character boxes")
    row.update(boxes=boxes, size=list(img.size))
    return img


def prepare(root, cfg):
    opt = cfg["study"]
    font = local_font(dict(language="zh", font_size=opt["cell"], font=opt.get("font"))).path
    (root / "images").mkdir(parents=True, exist_ok=True)
    records = list(rows(cfg))
    if not records:
        raise ValueError("Empty design")
    for row in records:
        img = render(row, cfg, font)
        img.save(root / row["image"])
        row["sha256"] = digest(root / row["image"])
    return records, digest(font)
