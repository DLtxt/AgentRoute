"""The pair generator: what it asks for, and what it keeps from the reply."""

from __future__ import annotations

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from app.calibrate import KINDS, load_pairs
from app.pairgen import KIND_LABEL, PASTED, SCHEMA, generate, prompt_for, render, run


def message(reply: dict | str, stop_reason: str = "end_turn", output_tokens: int = 3000):
    text = reply if isinstance(reply, str) else json.dumps(reply)
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=700, output_tokens=output_tokens),
    )


class FakeClient:
    def __init__(self, replies: dict[str, object]) -> None:
        self.replies = replies  # by subject area, found in the prompt
        self.calls: list[dict] = []
        self.messages = self

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        reply = next(r for area, r in self.replies.items() if f"about {area}." in prompt)
        return _Stream(reply)


class _Stream:
    def __init__(self, reply) -> None:
        self.reply = reply

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get_final_message(self):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


COOKING = {
    "questions": [
        {
            "question": "How long do I boil an egg?",
            "variants": [
                {"kind": "paraphrase", "text": "Egg boiling time?", "note": "shorter"},
                {"kind": "entity_swap", "text": "How long do I boil a potato?", "note": "potato"},
                {"kind": "antonym", "text": "How long do I boil an egg? ", "note": "same text"},
                {"kind": "shared_context", "text": "x", "note": "wrong area"},
                {
                    "kind": "constraint_change",
                    "text": "How long do I boil an egg for a runny yolk?",
                    "note": "runny",
                },
            ],
        }
    ]
}


async def generated(replies, *, budget=5.0, seen=None, areas=("cooking",)):
    client = FakeClient(replies)
    out = await generate(
        client,
        list(areas),
        model="claude-opus-5-5",
        effort="medium",
        per_domain=1,
        max_tokens=16_000,
        budget=budget,
        seen=set() if seen is None else seen,
    )
    return client, out


async def test_the_kind_decides_the_label_and_bad_variants_are_dropped():
    client, out = await generated({"cooking": message(COOKING)})
    assert [(p["kind"], p["label"]) for p in out.pairs] == [
        ("paraphrase", "same"),
        ("entity_swap", "different"),
        ("constraint_change", "different"),
    ]
    assert out.dropped == {
        "the same prompt as its question": 1,
        "kind shared_context in this area": 1,
    }
    assert out.questions == 1 and out.calls == 1
    assert out.spent == pytest.approx((700 * 4 + 3000 * 20) / 1e6)
    sent = client.calls[0]
    assert sent["model"] == "claude-opus-5-5"
    assert sent["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }


async def test_pairs_already_in_the_set_are_not_added_again():
    seen = {frozenset({"how long do i boil an egg", "egg boiling time"})}
    _, out = await generated({"cooking": message(COOKING)}, seen=seen)
    assert "Egg boiling time?" not in [p["b"] for p in out.pairs]
    assert out.dropped["already in the set"] == 1


async def test_a_reply_cut_off_or_not_json_yields_nothing():
    _, out = await generated(
        {"cooking": message(COOKING, stop_reason="max_tokens"), "travel": message("not json")},
        areas=("cooking", "travel"),
    )
    assert out.pairs == [] and out.calls == 2
    assert sorted(out.failed) == [
        "cooking: stopped early (max_tokens)",
        "travel: the reply was not the JSON asked for",
    ]


async def test_a_failed_call_loses_only_its_own_area():
    down = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.invalid"))
    _, out = await generated(
        {"cooking": message(COOKING), "travel": down}, areas=("cooking", "travel")
    )
    assert len(out.pairs) == 3 and list(out.replies) == ["cooking"]
    assert out.failed == ["travel: APIConnectionError: Connection error."]


async def test_no_call_is_made_that_could_pass_the_budget():
    client, out = await generated({"cooking": message(COOKING)}, budget=0.01)
    assert client.calls == [] and out.spent == 0
    assert "could have passed the budget" in out.failed[0]


def test_pasted_text_areas_ask_for_their_own_kinds():
    pasted, plain = prompt_for(PASTED, 3), prompt_for("cooking", 3)
    assert '"shared_context"' in pasted and '"entity_swap"' not in pasted
    assert "word for word" in pasted and "word for word" not in plain
    assert '"constraint_change"' in plain


def test_every_kind_is_one_the_calibration_report_knows():
    assert set(KIND_LABEL) <= set(KINDS)


async def test_the_written_file_loads_as_pairs(tmp_path):
    _, out = await generated({"cooking": message(COOKING)})
    path = tmp_path / "generated.yaml"
    path.write_text(render(out, model="claude-opus-5-5", effort="medium", areas=1))
    pairs = load_pairs([path])
    assert [(p.a, p.b, p.label) for p in pairs] == [(x["a"], x["b"], x["label"]) for x in out.pairs]
    assert "(not reviewed yet)" in path.read_text()


async def test_without_a_budget_nothing_is_called(capsys):
    client = FakeClient({})
    assert await run(["--domains", "cooking"], client=client) == 0
    assert client.calls == []
    assert "nothing called" in capsys.readouterr().out


async def test_a_reviewed_file_is_not_overwritten(tmp_path, capsys):
    out = tmp_path / "generated.yaml"
    out.write_text("[]\n")
    assert await run(["--budget-usd", "1", "--out", str(out)], client=FakeClient({})) == 2
    assert "pass --force" in capsys.readouterr().err
