"""The two auxiliary readers have one vote each. The VLM breaks ties."""


def select(vlm, pp6, templates):
    if not len(vlm) == len(pp6) == len(templates):
        return vlm
    return "".join(c if c == b else a for a, b, c in zip(vlm, pp6, templates, strict=True))
