def contrasts(scores):
    aa, ab, ba, bb = (scores[key] for key in ("AA", "AB", "BA", "BB"))
    return dict(
        beta_V=(aa - ba + ab - bb) / 2, beta_P=(aa - ab + ba - bb) / 2, gamma=aa - ba - ab + bb
    )


def flip(margins, n):
    for i in range(1, len(margins) - n + 1):
        if margins[i - 1] > 0 and all(m < 0 for m in margins[i : i + n]):
            return i
    return None


def logits(tensor, ids):
    a, b = tensor.float()[list(ids)].tolist()
    return dict(z_a=a, z_b=b, L=a - b)


def sign(label):
    return 1 if label == "A" else -1
