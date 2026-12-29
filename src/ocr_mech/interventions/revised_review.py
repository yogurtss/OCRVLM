"""One second set of whole-scope choices, fixed independently of the dataset and model."""

from . import block_check, scope_review

METHODS = {**scope_review.METHODS, "line": "grid_fields", "paragraph": block_check.METHOD,
           "word": "gap_once"}


def resolve(scope, method):
    if method == "review":
        return scope_review.METHODS[scope]
    if method == "revised":
        return METHODS[scope]
    return method
