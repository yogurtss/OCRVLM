"""Track reused content and registration exposure, separately from recognition."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..data.single_reader import content, grams


class EarlierLines:
    """Freeze previous observations until all suites from one wave have been audited."""

    def __init__(self):
        self.image = set()
        self.ids = set()
        self.files = set()
        self.groups = set()
        self.text = set()
        self.fragments = defaultdict(set)
        self.indices = set()
        self.neighbors = set()
        self.controls = set()

    @staticmethod
    def _source(row):
        if row["source"] == "viscgec":
            split = row["meta"]["orig_split"]
            if split not in ("train", "valid", "test"):
                raise ValueError("Unknown VisCGEC split")
            return split, None
        if row["source"] != "casia_hwdb2" or row["split"] not in ("validation", "test"):
            raise ValueError("Expected CASIA validation or test")
        split = row["split"]
        return split, (split, row["meta"]["row_index"])

    def scan(self, rows, links, *, check_links=True):
        """Return one dictionary per input image. No model output or candidate enters here."""
        seen = set()
        details = []
        for row in rows:
            key = row["sample_id"]
            signature = row["pixel_sha256"]
            if not signature or signature in self.image or row["image"] in self.files:
                raise ValueError(f"Repeated or missing input image {key}")
            if key in self.ids or key in seen:
                raise ValueError(f"Repeated target {key}")
            seen.add(key)
            src = row["source"]
            split, position = self._source(row)
            if position is not None and check_links and position not in links:
                raise ValueError(f"Missing registered target {key}")
            if position in self.indices:
                raise ValueError(f"Previous file index repeated {key}")
            connected = links.get(position, {})
            prior_donor = any(
                (split, v["donor"]) in self.indices for v in connected.values()
            )
            previously_shown = position in self.neighbors or position in self.controls
            key_text = content(row["gt"])
            known = (src, key_text) in self.text
            related = not grams(key_text).isdisjoint(self.fragments[src])
            fresh = len(key_text) >= 8 and not (known or related)
            details.append(dict(
                sample_id=key, split=split, seen_group=(src, row["group_id"]) in self.groups,
                same_reference=known, shared_phrase=related, short=len(key_text) < 8,
                earlier_neighbor=position in self.neighbors, earlier_control=position in self.controls,
                linked_to_prior=prior_donor, matched=bool(connected),
                novel_text=fresh, reduced=fresh and not (previously_shown or prior_donor),
            ))
        if not seen:
            raise ValueError("Missing targets")
        return details

    def include(self, rows, links):
        """Advance by one complete wave. Reject repeated physical targets, including in-wave."""
        for row in rows:
            src, key = row["source"], row["sample_id"]
            split, index = self._source(row)
            if key in self.ids or row["pixel_sha256"] in self.image or row["image"] in self.files:
                raise ValueError(f"Overlapping images within or across waves at {key}")
            self.ids.add(key)
            self.image.add(row["pixel_sha256"])
            self.files.add(row["image"])
            self.groups.add((src, row["group_id"]))
            text = content(row["gt"])
            self.text.add((src, text))
            self.fragments[src].update(grams(text))
            if index is not None:
                if index in self.indices:
                    raise ValueError("Overlapping CASIA indices")
                self.indices.add(index)
                for record in links.get(index, {}).values():
                    self.neighbors.add((split, record["donor"]))
                    self.controls.add((split, record["control"]))


def audit(rows, details):
    if not rows or [r["sample_id"] for r in rows] != [d["sample_id"] for d in details]:
        raise ValueError("Expected audit rows in input order")
    splits = Counter(d["split"] for d in details)
    return dict(
        n=len(rows), groups=len({r["group_id"] for r in rows}),
        train=splits["train"], valid=splits["valid"] + splits["validation"], test=splits["test"],
        **{
            name: sum(d[name] for d in details) for name in details[0]
            if name not in ("sample_id", "split")
        },
    )


def subsets(rows, details):
    audit(rows, details)
    yield "all", rows
    for group in ("test", "novel_text", "reduced"):
        part = [
            r for r, d in zip(rows, details, strict=True)
            if (d["split"] == "test" if group == "test" else d[group])
        ]
        if part:
            yield group, part
