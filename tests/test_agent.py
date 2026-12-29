"""The agent loop, driven by a scripted stand-in client.

No API credentials and no network: the fake client returns responses written
here, so CI exercises the loop, the tool dispatch and the verification gate
on every push.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from chromlab.agent import RunSession, draft_report, report_without_model
from chromlab.simulate import PeakSpec, RunSpec, simulate_run


# --------------------------------------------------------------------------
# A stand-in for the Anthropic client
# --------------------------------------------------------------------------


@dataclass
class FakeText:
    text: str
    type: str = "text"


@dataclass
class FakeToolUse:
    name: str
    input: dict[str, Any]
    id: str = "toolu_1"
    type: str = "tool_use"


@dataclass
class FakeResponse:
    content: list[Any]
    stop_reason: str


@dataclass
class FakeMessages:
    script: list[FakeResponse]
    seen: list[dict[str, Any]] = field(default_factory=list)

    def create(self, **kwargs: Any) -> FakeResponse:
        # Copy the message list: the agent appends to the same list object
        # between turns, so storing the reference would make every recorded
        # request show the final conversation instead of its own.
        self.seen.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.script:
            raise AssertionError("the agent asked for more turns than the script has")
        return self.script.pop(0)


@dataclass
class FakeClient:
    messages: FakeMessages


def client_for(*responses: FakeResponse) -> FakeClient:
    return FakeClient(messages=FakeMessages(script=list(responses)))


def a_run():
    return simulate_run(RunSpec(true_mass_mg=10.0))


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


def test_analyze_run_tool_returns_the_measured_quantities():
    session = RunSession(run=a_run(), load_mg=12.5)
    out = session.analyze_run(threshold_fraction=0.01, baseline_mode="flat", stop_at_valley=False)
    assert out["recovered_mass_mg"] == pytest.approx(9.968, abs=0.01)
    assert out["step_yield_pct"] == pytest.approx(79.7, abs=0.5)
    assert out["pool_end_reason"] == "threshold"


def test_describe_run_tool_reports_the_conditions():
    run = simulate_run(
        RunSpec(true_mass_mg=10.0, noise_mau=2.0, extra_peaks=[PeakSpec(3.0, 15.5)])
    )
    session = RunSession(run=run, load_mg=12.5)
    out = session.describe_run()
    assert out["second_component_present"] is True
    assert out["detector_noise_mau"] == 2.0


def test_facts_accumulate_across_two_analyses():
    """Numbers from an earlier analysis stay citable in the report."""
    session = RunSession(run=a_run(), load_mg=12.5)
    session.analyze_run(threshold_fraction=0.10, baseline_mode="flat", stop_at_valley=False)
    tight = session.facts["recovered_mass_mg"]
    session.analyze_run(threshold_fraction=0.01, baseline_mode="flat", stop_at_valley=False)
    assert session.facts["recovered_mass_mg"] != tight


def test_unknown_tool_is_rejected():
    session = RunSession(run=a_run(), load_mg=12.5)
    with pytest.raises(KeyError):
        session.dispatch("delete_everything", {})


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------


def test_agent_calls_the_tool_then_writes_the_report():
    client = client_for(
        FakeResponse(
            content=[
                FakeToolUse(
                    name="analyze_run",
                    input={
                        "threshold_fraction": 0.01,
                        "baseline_mode": "flat",
                        "stop_at_valley": False,
                    },
                )
            ],
            stop_reason="tool_use",
        ),
        FakeResponse(
            content=[FakeText("Recovered 9.97 mg, a step yield of 79.7%.")],
            stop_reason="end_turn",
        ),
    )
    report, session = draft_report(client, a_run(), load_mg=12.5)
    assert "9.97" in report
    assert session.calls == ["analyze_run"]


def test_tool_results_are_sent_back_as_json():
    client = client_for(
        FakeResponse(content=[FakeToolUse(name="describe_run", input={})], stop_reason="tool_use"),
        FakeResponse(content=[FakeText("The load was 12.5 mg.")], stop_reason="end_turn"),
    )
    draft_report(client, a_run(), load_mg=12.5)
    second_request = client.messages.seen[1]
    tool_result = second_request["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert json.loads(tool_result["content"])["load_mg"] == 12.5


def test_a_tool_error_goes_back_to_the_agent_not_the_caller():
    """A bad argument should be something the agent can recover from."""
    client = client_for(
        FakeResponse(
            content=[
                FakeToolUse(
                    name="analyze_run",
                    input={
                        "threshold_fraction": 5.0,  # invalid: must be 0-1
                        "baseline_mode": "flat",
                        "stop_at_valley": False,
                    },
                )
            ],
            stop_reason="tool_use",
        ),
        FakeResponse(
            content=[
                FakeToolUse(
                    name="analyze_run",
                    input={
                        "threshold_fraction": 0.01,
                        "baseline_mode": "flat",
                        "stop_at_valley": False,
                    },
                )
            ],
            stop_reason="tool_use",
        ),
        FakeResponse(content=[FakeText("Recovered 9.97 mg.")], stop_reason="end_turn"),
    )
    report, session = draft_report(client, a_run(), load_mg=12.5)
    sent_back = client.messages.seen[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] is True
    assert "threshold_fraction" in sent_back["content"]
    assert "9.97" in report


def test_an_invented_number_sends_the_agent_back_to_correct_it():
    client = client_for(
        FakeResponse(
            content=[
                FakeToolUse(
                    name="analyze_run",
                    input={
                        "threshold_fraction": 0.01,
                        "baseline_mode": "flat",
                        "stop_at_valley": False,
                    },
                )
            ],
            stop_reason="tool_use",
        ),
        FakeResponse(
            content=[FakeText("Recovered 9.97 mg with aggregate at 2.4%.")],
            stop_reason="end_turn",
        ),
        FakeResponse(content=[FakeText("Recovered 9.97 mg.")], stop_reason="end_turn"),
    )
    report, _ = draft_report(client, a_run(), load_mg=12.5)
    correction = client.messages.seen[2]["messages"][-1]["content"]
    assert "2.4" in correction
    assert "2.4" not in report


def test_an_agent_that_will_not_correct_itself_fails_loudly():
    """Better no report than a confident wrong one."""
    analyze = FakeResponse(
        content=[
            FakeToolUse(
                name="analyze_run",
                input={
                    "threshold_fraction": 0.01,
                    "baseline_mode": "flat",
                    "stop_at_valley": False,
                },
            )
        ],
        stop_reason="tool_use",
    )
    stubborn = FakeResponse(
        content=[FakeText("Recovered 9.97 mg with aggregate at 2.4%.")], stop_reason="end_turn"
    )
    client = client_for(analyze, stubborn, stubborn)
    with pytest.raises(ValueError, match="unsupported|did not produce"):
        draft_report(client, a_run(), load_mg=12.5)


def test_a_report_written_without_analysing_is_still_checked():
    """Skipping the tool means no facts, so any figure is unsupported."""
    refuses = FakeResponse(
        content=[FakeText("Yield was 95%, an excellent run.")], stop_reason="end_turn"
    )
    client = client_for(refuses, refuses)
    with pytest.raises(ValueError):
        draft_report(client, a_run(), load_mg=12.5)


def test_the_loop_gives_up_rather_than_spinning():
    tool_call = FakeResponse(
        content=[FakeToolUse(name="describe_run", input={})], stop_reason="tool_use"
    )
    client = client_for(*[tool_call] * 3)
    with pytest.raises(RuntimeError, match="no report"):
        draft_report(client, a_run(), load_mg=12.5, max_turns=3)


def test_the_request_carries_the_tools_and_system_prompt():
    client = client_for(FakeResponse(content=[FakeText("No numbers here.")], stop_reason="end_turn"))
    draft_report(client, a_run(), load_mg=12.5)
    request = client.messages.seen[0]
    assert {t["name"] for t in request["tools"]} == {"analyze_run", "describe_run"}
    assert all(t.get("strict") for t in request["tools"])
    assert "must come from a tool result" in request["system"]


# --------------------------------------------------------------------------
# The no-credentials path
# --------------------------------------------------------------------------


def test_report_without_model_needs_no_client():
    report = report_without_model(a_run(), load_mg=12.5, threshold_fraction=0.01)
    assert "Recovered mass: 9.968 mg" in report
    assert "Step yield: 79.7 %" in report
