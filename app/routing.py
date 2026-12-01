"""Which confidence band a prompt falls in.

    high    asked before, word for word          -> the cached answer, no model call
    medium  similar to something asked before    -> cheap model, shown that answer;
                                                    it may reuse it as it stands
    low     nothing similar, or too long to tell -> main model

High is an exact match, not a similarity score. On the hand-labelled pairs in
data/calibration (`python -m app.calibrate`), questions that need different
answers score as high as honest rewordings -- "turn on dark mode in Chrome"
against "turn off dark mode in Chrome" is 0.970 -- so no cutoff can serve a
cached answer on similarity alone without serving wrong ones. Similarity only
decides which model answers. Whether a cached answer fits a reworded question
is the cheap model's call, made with both questions in front of it.

The guards withdraw that offer where a difference is cheap to prove. An
embedding behaves much like a bag of words with a sense of topic: it barely
registers which number a question is about, or which way round it goes
("convert a string to an int" against "convert an int to a string" scores
0.99). A guard never moves a prompt out of medium; it only stops the cheap
model from returning the cached answer unchanged.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum


class Band(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Guard(StrEnum):
    """A proven difference between two prompts: reason enough not to reuse."""

    NUMBERS = "the numbers differ"
    WORD_ORDER = "the same words appear in a different order"


@dataclass(frozen=True)
class BandDecision:
    band: Band
    reason: str
    similarity: float | None = None
    # In the medium band: the guard that withdrew the reuse offer, if any.
    guard: Guard | None = None


# A run of digits, with decimal points and thousands separators. Values are
# compared as written, not parsed: "3.10" and "3.1" are different Python
# versions, and a false "different" only costs the cheap model writing an
# answer instead of reusing one.
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")
_WORD = re.compile(r"\w+")


def numbers_in(text: str) -> Counter[str]:
    """Every number in the text, as written, with thousands separators dropped."""
    found: Counter[str] = Counter()
    for match in _NUMBER.finditer(text):
        token = match.group()
        start = match.start()
        # A minus sign belongs to the number only where a number can begin:
        # "-40", not the dash in "1-2" or "covid-19".
        if token.startswith("-") and start > 0 and text[start - 1].isalnum():
            token = token[1:]
        found[token.replace(",", "")] += 1
    return found


def same_words_reordered(a: str, b: str) -> bool:
    """True when both prompts use exactly the same words, in a different order.

    That is the signature of a swapped direction -- "from my phone to my
    laptop" against "from my laptop to my phone" -- which an embedding cannot
    see. It also catches harmless reorderings ("In Python, how do I...?"
    against "How do I... in Python?"); those are answered fresh by the cheap
    model, which is the safe way to be wrong.
    """
    words_a = _WORD.findall(a.casefold())
    words_b = _WORD.findall(b.casefold())
    return words_a != words_b and Counter(words_a) == Counter(words_b)


def blocking_guard(prompt: str, neighbour: str) -> Guard | None:
    """The first guard that forbids reusing neighbour's answer for prompt, if any."""
    if numbers_in(prompt) != numbers_in(neighbour):
        return Guard.NUMBERS
    if same_words_reordered(prompt, neighbour):
        return Guard.WORD_ORDER
    return None


def choose_band(
    similarity: float | None,
    prompt: str,
    neighbour: str | None,
    medium_cutoff: float,
) -> BandDecision:
    """Place a prompt that is not an exact repeat, given its most similar cached prompt."""
    if similarity is None or neighbour is None:
        return BandDecision(Band.LOW, "nothing similar is cached")
    if similarity >= medium_cutoff:
        guard = blocking_guard(prompt, neighbour)
        reason = f"similar to a cached prompt ({similarity:.3f} >= {medium_cutoff})"
        if guard is not None:
            reason += f"; reuse not offered: {guard.value}"
        return BandDecision(Band.MEDIUM, reason, similarity, guard)
    return BandDecision(
        Band.LOW,
        f"nothing cached is close enough ({similarity:.3f} < {medium_cutoff})",
        similarity,
    )
