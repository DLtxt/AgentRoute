"""The load driver: prompt shapes, the money guard, replay order and scoring.

A fake gateway stands in over httpx's mock transport, so nothing here needs a
network, a model or Redis.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

import httpx
import pytest

_PATH = Path(__file__).resolve().parents[1] / "load" / "driver.py"
_spec = importlib.util.spec_from_file_location("load_driver", _PATH)
driver = importlib.util.module_from_spec(_spec)
sys.modules["load_driver"] = driver  # dataclasses look their module up
_spec.loader.exec_module(driver)


def body(answer: str, *, band="low", cached=False, reused=False, cost=0.01, base=0.01, **extra):
    return {
        "response": answer,
        "band": band,
        "cached": cached,
        "reused": reused,
        "cost_usd": cost,
        "main_model_cost_usd": base,
        "mocked": True,
        "freshness": extra.pop("freshness", "lasting"),
        **extra,
    }


def ok(answer: str, **kw):
    return driver.Outcome(10.0, body=body(answer, **kw), status=200)


# --- shapes --------------------------------------------------------------------


def test_each_shape_sends_its_kind_of_prompt():
    rng = random.Random(1)
    used, prompt = driver.prompt_for("new", rng)
    assert used == "new" and len(prompt.split()) == 3
    assert set(prompt.replace(" ", "")) <= set(driver._CONSONANTS + driver._VOWELS)
    assert driver.prompt_for("repeat", rng)[1] in driver.REPEATED
    assert driver.prompt_for("similar", rng)[1].startswith("Convert ")


def test_mix_sends_the_three_shapes_in_proportion():
    rng = random.Random(2)
    sent = Counter(driver.prompt_for("mix", rng)[0] for _ in range(4000))
    for shape, weight in driver.MIX_WEIGHTS.items():
        assert abs(sent[shape] / 4000 - weight) < 0.03


def test_old_flags_still_pick_their_shapes():
    assert driver.parse_args(["--mix"]).shape == "mix"
    assert driver.parse_args(["--reuse-prompts"]).shape == "repeat"
    assert driver.parse_args([]).concurrency == 12
    assert driver.parse_args(["--replay", "w.jsonl"]).concurrency == 4


def test_live_traffic_needs_a_budget():
    with pytest.raises(SystemExit):
        driver.parse_args(["--allow-live"])


# --- money ---------------------------------------------------------------------


def test_the_budget_stops_sending_once_reached():
    budget = driver.Budget(limit=0.025, allow_live=True)
    for _ in range(2):
        budget.charge(body("a", cost=0.01) | {"mocked": False})
    assert budget.go
    budget.charge(body("a", cost=0.01) | {"mocked": False})
    assert not budget.go and "budget" in budget.stopped


def test_a_real_model_answer_stops_a_run_not_allowed_to_spend():
    budget = driver.Budget(limit=None, allow_live=False)
    budget.charge(body("a") | {"mocked": False})
    assert not budget.go and "--allow-live" in budget.stopped


async def test_the_mode_is_read_from_the_balancer_or_a_gateway():
    replies = iter(
        [
            {"status": "ready", "available_replicas": 3, "modes": ["mock"]},
            {"status": "ready", "redis": "ok", "mode": "live"},
            {"status": "ready", "available_replicas": 3, "modes": []},
        ]
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=next(replies)))
    async with httpx.AsyncClient(transport=transport) as client:
        assert await driver.gateway_modes(client, "http://gw") == ["mock"]
        assert await driver.gateway_modes(client, "http://gw") == ["live"]
        assert await driver.gateway_modes(client, "http://gw") is None


# --- a fake gateway ------------------------------------------------------------


class FakeGateway:
    """Answers each prompt once, then serves it from a cache, as the high band does."""

    def __init__(self, *, mode="mock", slow: set[str] = frozenset()) -> None:
        self.mode = mode
        self.slow = slow
        self.cache: dict[str, str] = {}
        self.order: list[str] = []
        self.queries = 0

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/readyz":
            return httpx.Response(200, json={"status": "ready", "modes": [self.mode]})
        self.queries += 1
        prompt = json.loads(request.content)["prompt"]
        self.order.append(prompt)
        if prompt in self.slow:
            await asyncio.sleep(0.05)
        key = prompt.lower().rstrip("?")
        if key in self.cache:
            reply = body(self.cache[key], band="high", cached=True, cost=0.0)
        else:
            self.cache[key] = f"answer to {prompt}"
            reply = body(self.cache[key])
        reply["mocked"] = self.mode == "mock"
        return httpx.Response(200, json=reply)


def client_for(gateway: FakeGateway) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(gateway))


def workload(tmp_path: Path, lines: list[dict]) -> Path:
    path = tmp_path / "w.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


async def test_a_live_gateway_is_refused_before_any_query(tmp_path, capsys):
    gateway = FakeGateway(mode="live")
    async with client_for(gateway) as client:
        code = await driver.run(["--duration", "0.1", "--host", "http://gw"], client)
    assert code == 3 and gateway.queries == 0
    assert "refusing" in capsys.readouterr().err


async def test_a_replay_waits_for_the_answer_each_request_depends_on(tmp_path):
    lines = [
        {"prompt": "Slow question?", "question": "q1", "role": "first"},
        {"prompt": "Other question?", "question": "q2", "role": "first"},
        {"prompt": "slow question", "question": "q1", "role": "repeat", "after": 0},
    ]
    gateway = FakeGateway(slow={"Slow question?"})
    async with client_for(gateway) as client:
        code = await driver.run(
            ["--replay", str(workload(tmp_path, lines)), "--host", "http://gw"], client
        )
    assert code == 0
    # Sent with four at a time, but the repeat still waited for its answer.
    assert gateway.order.index("slow question") > gateway.order.index("Slow question?")


async def test_a_replay_report_and_record(tmp_path, capsys):
    lines = [
        {"prompt": "Who wrote Emma?", "question": "q1", "role": "first"},
        {"prompt": "who wrote emma", "question": "q1", "role": "repeat", "after": 0},
    ]
    out = tmp_path / "record.json"
    async with client_for(FakeGateway()) as client:
        args = [
            "--replay",
            str(workload(tmp_path, lines)),
            "--host",
            "http://gw",
            "--out",
            str(out),
        ]
        assert await driver.run(args, client) == 0
    printed = capsys.readouterr().out
    assert "failed      0" in printed
    assert "wrong hits  0 of 1 answers from the cache" in printed
    assert "mock models" in printed
    saved = json.loads(out.read_text())
    assert saved["summary"]["from_cache"] == 1
    assert saved["requests"][1]["answer"]["cached"] is True


async def test_a_load_run_counts_bands_and_keeps_the_ci_line(capsys):
    async with client_for(FakeGateway()) as client:
        args = [
            "--duration",
            "0.2",
            "--concurrency",
            "3",
            "--shape",
            "repeat",
            "--host",
            "http://gw",
        ]
        assert await driver.run(args, client) == 0
    printed = capsys.readouterr().out
    assert "\nfailed      0\n" in printed
    assert "bands       high" in printed


# --- scoring -------------------------------------------------------------------


def test_scoring_traces_each_cached_answer_to_the_question_it_was_written_for():
    lines = [
        {"prompt": "Turn on dark mode?", "question": "q1", "role": "first"},
        {"prompt": "Enable dark mode?", "question": "q1", "role": "rewording", "after": 0},
        {"prompt": "Turn off dark mode?", "question": "q2", "role": "trap", "after": 0},
        {"prompt": "Weather now?", "question": "q3", "role": "timely", "expect": "live"},
        {"prompt": "Weather now?", "question": "q3", "role": "timely", "expect": "live"},
        {"prompt": "Old one?", "question": "q4", "role": "first"},
    ]
    outcomes = [
        ok("Settings > On."),
        ok("Settings > On.", band="medium", cached=True, reused=True, cost=0.001),
        ok("Settings > On.", band="medium", cached=True, reused=True, cost=0.001),
        ok("Sunny.", freshness="live"),
        ok("Sunny.", band="high", cached=True, cost=0.0, freshness="live"),
        ok("From an earlier run.", band="high", cached=True, cost=0.0),
    ]
    s = driver.score(lines, outcomes)
    assert [w.line["prompt"] for w in s.wrong] == ["Turn off dark mode?", "Weather now?"]
    assert s.wrong[0].why == "got the answer to: Turn on dark mode?"
    assert s.wrong[1].why == "a live question, answered from the cache"
    assert s.untraced == 1
    assert (s.from_cache, s.exact_repeats, s.reused) == (4, 2, 2)
    assert s.bands == {"low": 2, "medium": 2, "high": 2}
    assert s.by_role["trap"]["wrong"] == 1 and s.by_role["rewording"]["wrong"] == 0
    assert s.cost == pytest.approx(0.022) and s.baseline == pytest.approx(0.06)
    assert s.labels == {"lasting": 1, "live": 1}
    # The label is judged where a model gave it, not where the cache repeated it.
    assert s.timely == [(lines[3], "live")]
    assert sorted(s.latency) == ["high", "low", "medium"]


def test_the_same_answer_written_for_two_questions_is_right_for_both():
    lines = [
        {"prompt": "Capital of France?", "question": "q1", "role": "first"},
        {"prompt": "Where is the Louvre?", "question": "q2", "role": "first"},
        {"prompt": "Louvre city?", "question": "q2", "role": "rewording", "after": 1},
    ]
    outcomes = [ok("Paris."), ok("Paris."), ok("Paris.", band="medium", cached=True, reused=True)]
    assert driver.score(lines, outcomes).wrong == []


def test_an_answer_from_another_group_is_left_for_a_person_to_judge():
    # The pairs relate prompts within a group; they say nothing across groups,
    # so a hit across groups may be right (the same question in other words)
    # or wrong. Within a group, the ground truth decides.
    lines = [
        {"prompt": "What is a hash table?", "question": "q1", "group": "g1", "role": "first"},
        {"prompt": "Explain hash tables.", "question": "q2", "group": "g2", "role": "first"},
        {
            "prompt": "Implement a hash table in C.",
            "question": "q3",
            "group": "g1",
            "role": "trap",
            "after": 0,
        },
    ]
    outcomes = [
        ok("A map from keys to values."),
        ok("A map from keys to values.", band="medium", cached=True, reused=True),
        ok("A map from keys to values.", band="medium", cached=True, reused=True),
    ]
    s = driver.score(lines, outcomes)
    assert [w.line["prompt"] for w in s.unjudged] == ["Explain hash tables."]
    assert [w.line["prompt"] for w in s.wrong] == ["Implement a hash table in C."]
    assert s.by_role["first"]["unjudged"] == 1


def test_a_gateway_without_the_baseline_is_reported_as_such():
    s = driver.score([{"prompt": "p", "question": "q1"}], [ok("a")])
    assert s.baseline == pytest.approx(0.01)
    legacy = driver.Outcome(
        1.0, body={"response": "a", "band": "low", "cost_usd": 0.01}, status=200
    )
    assert driver.score([{"prompt": "p", "question": "q1"}], [legacy]).baseline is None


def test_a_workload_line_must_depend_on_an_earlier_one(tmp_path):
    with pytest.raises(ValueError, match="earlier request"):
        driver.read_workload(workload(tmp_path, [{"prompt": "p", "question": "q", "after": 0}]))
    with pytest.raises(ValueError, match="needs a prompt and a question"):
        driver.read_workload(workload(tmp_path, [{"prompt": "p"}]))
