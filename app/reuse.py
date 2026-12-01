"""The medium band's request to the cheap model.

The cheap model gets the new question together with the most similar question
this caller asked before and the answer it was given. If that answer already
answers the new question as asked, the model replies with one word, REUSE, and
the gateway returns the cached answer: the call costs little more than its
input tokens, and finishes in the time it takes to read them. Otherwise the
model writes its own answer, drawing on the cached one where it applies, and
labels how long that answer stays correct (app.freshness).

The cached question was found by similarity, which cannot tell a rewording
from a near-miss, and the system prompt says so plainly so the model checks
rather than assumes. Where a guard in app.routing has already proved a
difference -- other numbers, or the same words in another order -- reuse is
not offered at all: the cached answer is still shown, as reference, and the
model must write its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.freshness import instruction
from app.routing import Guard

REUSE_WORD = "REUSE"

_PREAMBLE = (
    "You are answering a question sent to an API. With it comes an earlier "
    "question and the answer it was given, picked because the two are worded "
    "alike. Similar wording does not make them the same question: a different "
    "name, number or direction, or a single word flipped (on/off, buy/sell, "
    "before/after), can call for a different answer."
)

_OFFER = (
    "\n\nIf the earlier answer is a complete and correct answer to the new "
    f"question exactly as asked, reply with only the word {REUSE_WORD}. The "
    "earlier answer is then returned unchanged."
    "\n\nOtherwise, write your own answer to the new question. Use whatever in "
    "the earlier answer genuinely applies, and do not mention the earlier "
    "question or its answer."
)

_REFERENCE_ONLY = (
    "\n\n{why}Write your own answer to the new question. Use whatever in the "
    "earlier answer genuinely applies, and do not mention the earlier question "
    "or its answer."
)

# The first line alone, so a model that adds a line of explanation after the
# word still counts as reusing; punctuation and case are forgiven.
_REUSE_LINE = re.compile(rf"\W*{REUSE_WORD}\W*", re.IGNORECASE)


@dataclass(frozen=True)
class MediumRequest:
    system: str
    prompt: str
    # Set when reuse is on offer: the reply that means "return the cached answer".
    reuse_word: str | None


def build_request(
    prompt: str,
    cached_prompt: str,
    cached_answer: str,
    *,
    offer_reuse: bool,
    guard: Guard | None = None,
) -> MediumRequest:
    if offer_reuse:
        system = _PREAMBLE + _OFFER + "\n\n" + instruction(own_answer_only=True)
    elif guard is not None:
        why = (
            f"These two are not the same question ({guard.value}), so the earlier "
            "answer cannot be returned as it is. "
        )
        system = _PREAMBLE + _REFERENCE_ONLY.format(why=why) + "\n\n" + instruction()
    else:
        # Withheld for a reason that is not about the questions -- the model
        # that wrote the earlier answer lacks a capability this request needs.
        why = "The earlier answer cannot be returned as it is. "
        system = _PREAMBLE + _REFERENCE_ONLY.format(why=why) + "\n\n" + instruction()
    user = (
        f"<earlier_question>\n{cached_prompt}\n</earlier_question>\n\n"
        f"<earlier_answer>\n{cached_answer}\n</earlier_answer>\n\n"
        f"<new_question>\n{prompt}\n</new_question>"
    )
    return MediumRequest(system=system, prompt=user, reuse_word=REUSE_WORD if offer_reuse else None)


def is_reuse(text: str) -> bool:
    """Whether a reply is the reuse word rather than an answer."""
    stripped = text.strip()
    if not stripped:
        return False
    return _REUSE_LINE.fullmatch(stripped.splitlines()[0]) is not None
