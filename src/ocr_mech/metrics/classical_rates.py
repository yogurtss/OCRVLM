"""Full-reference OCR rates, with edit operations from reference to prediction."""

from collections import Counter
from statistics import fmean

from .classical_trial import errors
from .printed_pairs import normalize


def text_rates(pairs):
    """Micro CER and English WER, macro normalized edit distance. No inferred word breaks."""
    from rapidfuzz.distance import Levenshtein

    counts = Counter(
        n=0,
        chars=0,
        errors=0,
        exact=0,
        replace=0,
        delete=0,
        insert=0,
        english=0,
        words=0,
        word_errors=0,
    )
    distances = []
    for text, output, language in pairs:
        gt, pred = normalize(text), normalize(output)
        if not gt:
            raise ValueError("A complete nonempty transcript is required")
        edits = Levenshtein.editops(gt, pred)
        if len(edits) != errors(gt, pred):
            raise ValueError("Inconsistent Levenshtein scores")
        counts.update(n=1, chars=len(gt), errors=len(edits), exact=int(not edits))
        counts.update(e.tag for e in edits)
        distances.append(len(edits) / max(len(gt), len(pred)))
        if language == "en":
            words = gt.split()
            counts.update(
                english=1, words=len(words), word_errors=Levenshtein.distance(words, pred.split())
            )
    if not counts["n"]:
        raise ValueError("Empty OCR slice")
    cer = counts["errors"] / counts["chars"]
    return dict(
        counts,
        cer=cer,
        wer=counts["word_errors"] / counts["words"] if counts["words"] else None,
        ned=fmean(distances),
        char_acc=1 - cer,
        exact_rate=counts["exact"] / counts["n"],
    )
