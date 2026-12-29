"""Which one-letter insertions did the strict region policy reject?"""

from .word_repair import choices as strict_choices


def inserted_letter(short, long):
    """Return the added ASCII letter, or None when an edit changes anything else."""
    if not short or len(long) != len(short) + 1:
        return None
    i = next((i for i, (a, b) in enumerate(zip(short, long)) if a != b), len(short))
    ch = long[i]
    if ch.isascii() and ch.isalpha() and long[i + 1:] == short[i:]:
        return ch
    return None


def choices(readings):
    base = strict_choices(readings)
    raw, gap, vote = base["raw"], base["gap"], base["separated"]
    accepted = base["confirmed"]
    result = dict(confirmed_insert=accepted, confirmed_edit=accepted)
    if (
        gap == vote and gap != raw and not readings["raw"]["truncated"]
        and "�" not in raw and raw.isascii() and raw.isalpha()
    ):
        if inserted_letter(raw, vote) is not None:
            result["confirmed_insert"] = result["confirmed_edit"] = vote
        elif inserted_letter(vote, raw) is not None:
            result["confirmed_edit"] = vote
    return dict(base, **result)
