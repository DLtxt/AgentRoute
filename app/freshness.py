"""Freshness: how long an answer stays correct, labelled by the model that wrote it.

Every model that writes an answer is asked, in the same call, to end it with
one line -- "freshness: lasting", "dated", "live" or "personal". The gateway
removes that line before anyone sees the answer, and the label decides whether
the answer is cached, and for how long:

    lasting   will not change: facts, explanations, how-tos, code   cached 30 days
    dated     correct now, could change within months               cached 1 day
    live      depends on the moment: weather, prices, scores, news   never cached
    personal  depends on who is asking                               never cached

The durations are settings (CACHE_TTL_LASTING_SECONDS, CACHE_TTL_DATED_SECONDS).

None of these models can see live data: asked for a stock price, they say so,
or answer from what they were trained on. Not caching a live answer does not
change that. What it guarantees is that an answer about the present is never
served again later, when it would be older still. Personal answers are never
cached because one API key often serves many people -- an app's whole user
base -- and the cache is shared across everyone behind that key.

An answer with no label -- the model ignored the instruction, or was cut off
before reaching it -- is returned, but not cached: when it is unclear how long
an answer holds, it is not kept.
"""

from __future__ import annotations

import re
from enum import StrEnum


class Freshness(StrEnum):
    LASTING = "lasting"
    DATED = "dated"
    LIVE = "live"
    PERSONAL = "personal"


# The labels whose answers may be cached. The others are answered every time.
CACHEABLE: frozenset[Freshness] = frozenset({Freshness.LASTING, Freshness.DATED})

_RULES = (
    "- lasting: it will not change. Facts, definitions, explanations, how-tos, code.\n"
    "- dated: correct now, but it could change within months. Versions, prices, "
    "rankings, recommendations of current products, who holds a position.\n"
    "- live: it depends on the moment. Weather, scores, market prices, news, the "
    "date or time.\n"
    "- personal: it depends on who is asking, or it concerns one person's own "
    "situation or details.\n"
    "If two labels fit, use the one further down the list. The line is removed "
    "before the answer is shown, so do not refer to it."
)


def instruction(*, own_answer_only: bool = False) -> str:
    """The request for a label, for the end of a system prompt.

    `own_answer_only` is for a prompt where the model may instead reply with a
    single word (app.reuse); that reply needs no label.
    """
    lead = "When you write your own answer, end it" if own_answer_only else "End your answer"
    return (
        f'{lead} with one final line, exactly "freshness: LABEL", where LABEL is '
        "whichever of these words says how long the answer stays correct for anyone "
        "who asks the same question:\n" + _RULES
    )


def label_line(freshness: Freshness) -> str:
    return f"freshness: {freshness.value}"


# A line that is only the label, allowing for the decoration models add:
# "**Freshness:** dated", "`freshness: live`", "(freshness: lasting)".
_EDGE = r"""[ \t"'`*_>#()\[\]-]*"""
_LABEL_LINE = re.compile(
    rf"^{_EDGE}freshness[ \t\"'`*_]*[:=–—-][ \t\"'`*_]*"
    r"(lasting|dated|live|personal)\b"
    r"""[ \t"'`*_.()\[\]]*$""",
    re.IGNORECASE | re.MULTILINE,
)
# A horizontal rule a model may put between its answer and the label.
_TRAILING_RULE = re.compile(r"\n[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$")


def split_label(text: str) -> tuple[str, Freshness | None]:
    """The answer without its label line, and the label; None when there is none.

    Every label line is removed, wherever it is, so none reaches the caller;
    the last one is the label.
    """
    labels = _LABEL_LINE.findall(text)
    if not labels:
        return text, None
    answer = _LABEL_LINE.sub("", text).lstrip("\n").rstrip()
    answer = _TRAILING_RULE.sub("", answer).rstrip()
    return answer, Freshness(labels[-1].lower())


def describe_seconds(seconds: int) -> str:
    """A rough duration for log lines and reasons: '30 days', '5 hours'."""
    for unit, size in (("day", 86_400), ("hour", 3_600), ("minute", 60)):
        if seconds >= size:
            count = round(seconds / size)
            return f"{count} {unit}{'' if count == 1 else 's'}"
    return f"{seconds} second{'' if seconds == 1 else 's'}"
