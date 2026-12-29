"""Render controlled pairs for mechanism checks only. Never score them as real OCR."""

import unicodedata

from PIL import Image, ImageDraw, ImageFilter


def glyph_views(pair, font):
    """The two labels share every pixel outside a fixed slot, including its neighbours."""
    i, j, source, alt = pair
    if (
        len(source) != len(alt)
        or source[:i] != alt[:i]
        or source[j:] != alt[j:]
        or not 0 <= i < j <= len(source)
    ):
        raise ValueError("A single fixed-width contrast is required")
    size = font.size
    height = round(size * 1.5)
    pad = round(size * 0.25)
    widths = [
        size if unicodedata.east_asian_width(c) in "WF" else round(0.6 * size) for c in source
    ]
    blank = Image.new("RGB", (sum(widths) + 2 * pad, height), "white")
    x = pad
    for n, (ch, w) in enumerate(zip(source, widths, strict=True)):
        if not i <= n < j:
            ImageDraw.Draw(blank).text(
                (x + w // 2, height // 2), ch, fill="black", font=font, anchor="mm"
            )
        x += w
    start = pad + sum(widths[:i])
    width = sum(widths[i:j])
    images = []
    for text in (source, alt):
        tile = Image.new("RGB", (width, height), "white")
        x = 0
        for ch, w in zip(text[i:j], widths[i:j], strict=True):
            ImageDraw.Draw(tile).text(
                (x + w // 2, height // 2), ch, fill="black", font=font, anchor="mm"
            )
            x += w
        for patch in (tile, tile.filter(ImageFilter.GaussianBlur(size * 0.07))):
            whole = blank.copy()
            whole.paste(patch, (start, 0))
            images.append(whole)
    if images[0].tobytes() == images[2].tobytes():
        raise ValueError("Font cannot distinguish the two source strings")
    return [*images, blank], (start, 0, start + width, height)


def merge_kind(context, pair):
    """Classify native encoding of two equal-length strings without any scores."""
    i, j, source, other = pair
    if j - i != 1 or i == 0 or j == len(source):
        return
    if not all("\u4e00" <= c <= "\u9fa5" for c in source[i - 1 : j + 1] + other[i:j]):
        return
    spans = []
    lengths = []
    for s in (source, other):
        mapping = context.tok(s, add_special_tokens=False, return_offsets_mapping=True)
        lengths.append(len(mapping["input_ids"]))
        covering = [
            (token, l, r)
            for token, (l, r) in zip(mapping["input_ids"], mapping["offset_mapping"], strict=True)
            if l <= i < r
        ]
        if len(covering) != 1:
            return
        token, left, right = covering[0]
        if context.tok.decode([token], skip_special_tokens=True) != s[left:right]:
            return
        spans.append(range(left, right))
    if all(len(q) == 1 for q in spans) and lengths[0] == lengths[1]:
        return "single"
    if lengths[0] == lengths[1]:
        return
    prefix = ""
    if lengths[0] < lengths[1]:
        spans.reverse()
        prefix = "reverse_"
    original, edit = spans
    if len(original) != 1:
        return
    for d in (-1, 1):
        if i + d in edit and i - d not in edit:
            return prefix + ("right" if d == 1 else "left")


def partner_side(context, pair):
    """Return the side merged only with the human edit, opposite a matched Han cell."""
    return {"right": 1, "left": -1}.get(merge_kind(context, pair))


def partner_views(pair, font, side):
    """Blur the same sized, untouched Han slot immediately to the left or right."""
    if side not in (-1, 1):
        raise ValueError("Expected a neighbour")
    inputs, (x, top, right, bottom) = glyph_views(pair, font)
    w = right - x
    images = []
    for image in inputs[:4]:
        images.append(image)
        for d in (side, -side):
            box = (x + d * w, top, right + d * w, bottom)
            if box[0] < 0 or box[2] > image.width:
                raise ValueError("Invalid partner coordinates")
            blurred = image.copy()
            blurred.paste(image.crop(box).filter(ImageFilter.GaussianBlur(font.size * 0.17)), box)
            images.append(blurred)
    return images


def crossed_pairs(first, second, seed=20261226):
    """Create opposing merges using tokenizer files alone, without model outputs.

    Both strings have the form ... Y X Y ... . X is the only changing cell.
    The first tokenization joins A+Y but leaves B and Y separate. The second
    joins B+Y but leaves A and Y separate. Keep one pair per distinct Y.
    """
    import re
    from collections import defaultdict
    from hashlib import sha256

    def han_vocab(tok):
        tokens = tok.decode_batch([[i] for i in range(tok.get_vocab_size())])
        chars = {v for v in tokens if re.fullmatch("[一-龥]", v)}
        words = {v for v in tokens if re.fullmatch("[一-龥]{2}", v)}
        return chars, words

    def order(word):
        return sha256(f"{seed}:{word}".encode()).digest(), word

    def encode(tok, word):
        return tok.encode(word, add_special_tokens=False).ids

    def eligible(tok, word, merge):
        before = encode(tok, "甲乙丙" + word[-1])
        after = encode(tok, "丁戊己")
        pieces = encode(tok, word)
        atomic = [encode(tok, c) for c in word]
        if any(len(s) != 1 for s in atomic):
            return False
        if merge and len(pieces) != 1 or not merge and pieces != atomic[0] + atomic[1]:
            return False
        line = "甲乙丙" + word[-1] + word + "丁戊己"
        path = before + pieces + after
        return (
            path == encode(tok, line)
            and tok.decode(path) == line
            and tok.decode(before) == line[:4]
            and tok.decode(pieces) == word
        )

    (c1, w1), (c2, w2) = map(han_vocab, (first, second))
    common = c1 & c2
    left, right = defaultdict(list), defaultdict(list)
    for vocab, out in [(w1 - w2, left), (w2 - w1, right)]:
        for word in vocab:
            if word[0] != word[1] and set(word) <= common:
                out[word[1]].append(word)
    for y in sorted(left.keys() & right.keys(), key=order):
        a = next(
            (
                w
                for w in sorted(left[y], key=order)
                if eligible(first, w, True) and eligible(second, w, False)
            ),
            None,
        )
        b = next(
            (
                w
                for w in sorted(right[y], key=order)
                if eligible(second, w, True) and eligible(first, w, False)
            ),
            None,
        )
        if a and b:
            yield 4, 5, "甲乙丙" + y + a + "丁戊己", "甲乙丙" + y + b + "丁戊己"


def crossed_views(pair, font):
    """Exactly the same pixels occupy the left and right comparison cells."""
    if any(s[3] != s[5] for s in pair[2:]):
        raise ValueError("The comparison glyph must be identical on both sides")
    views = partner_views(pair, font, 1)
    out = []
    for start in (0, 6):
        clean, moved_right, moved_left = views[start : start + 3]
        w = font.size
        x = round(0.25 * w) + 3 * w
        left = (x, 0, x + w, clean.height)
        right = (x + 2 * w, 0, x + 3 * w, clean.height)
        if (
            clean.crop(left).tobytes() != clean.crop(right).tobytes()
            or moved_left.crop(left).tobytes() != moved_right.crop(right).tobytes()
            or moved_left.tobytes() == moved_right.tobytes()
        ):
            raise ValueError("Unmatched rendered control")
        out.extend([clean, moved_left, moved_right])
    return out
