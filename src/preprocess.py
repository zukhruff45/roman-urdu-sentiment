"""Text normalisation for Roman Urdu.

Roman Urdu has no standard spelling: the same word appears as
"acha", "achha", "achaa", "achhaaa". Two normalisation levels are compared
in the experiments:

* ``basic``      - lowercase, strip URLs / mentions / digits / punctuation,
                   squeeze whitespace.
* ``normalized`` - ``basic`` plus collapsing any letter repeated 2+ times
                   into a single letter ("achhaaa" -> "acha", "bohttt" -> "boht").
                   This deliberately merges common spelling variants.
"""
from __future__ import annotations

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"[@#]\w+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")
_REPEAT = re.compile(r"([a-z])\1+")


def basic_clean(text: str) -> str:
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def normalize(text: str) -> str:
    return _REPEAT.sub(r"\1", basic_clean(text))


PREPROCESSORS = {"basic": basic_clean, "normalized": normalize}
