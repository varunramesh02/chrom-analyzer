"""An agent that writes the run report by calling the analysis as tools.

The division of labour is the point of this module:

* The agent decides what to look at, which settings to try, and how to say
  what it found.
* :mod:`chromlab.analyze` computes every number.
* :mod:`chromlab.verify` checks the draft against those numbers before anyone
  reads it, and the agent gets one chance to correct itself.

The client is injected, so the loop is tested offline with a scripted stand-in
and no API credentials.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from .analyze import integrate_peak
from .report import build_context, build_facts, render_plain
from .simulate import Run
from .verify import find_unsupported_numbers

MODEL = "claude-opus-5-6"

SYSTEM_PROMPT = """\
You write short factual reports on protein A chromatography runs for process \
development scientists.

Rules, in order of importance:

1. Every number in your report must come from a tool result, copied or rounded, \
never estimated, recalled or inferred. If you want a figure you do not have, \
call a tool to get it. If no tool can give it, leave it out and say so in words.
2. Analyse before you write. Call analyze_run at least once.
3. Report what the data shows, including when it is unflattering. A pool that \
closed on a valley, a noisy baseline or a mass shortfall are findings, not \
failures to smooth over.
4. Be brief: a short Markdown report with a result, how the pool was chosen, \
and anything worth a second look. No preamble, no restating these rules.

The data is simulated, so the true mass is known and your recovered figure can \
be checked against it. Say what the comparison shows.
"""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "analyze_run",
        "description": (
            "Integrate the main UV peak of the current run and return every measured "
            "quantity: baseline, pool window, apex, peak area, recovered mass, step "
            "yield, and the error against the known true mass. Call it again with "
            "different settings to see how the choices change the answer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "threshold_fraction": {
                    "type": "number",
                    "description": (
                        "Pool start and end as a fraction of apex height, e.g. 0.01 "
                        "for a 1% cut. Lower collects more of the tail."
                    ),
                },
                "baseline_mode": {
                    "type": "string",
                    "enum": ["flat", "linear"],
                    "description": (
                        "'flat' takes the mean of one signal-free window; 'linear' "
                        "fits a line through windows either side of the peak, which "
                        "is needed when the baseline drifts."
                    ),
                },
                "stop_at_valley": {
                    "type": "boolean",
                    "description": (
                        "Close the pool at the dip before a neighbouring peak rather "
                        "than integrating through it."
                    ),
                },
            },
            "required": ["threshold_fraction", "baseline_mode", "stop_at_valley"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "describe_run",
        "description": (
            "Return the conditions this run was generated under: load mass, the true "
            "mass in the main peak, detector noise, baseline drift, and whether a "
            "second component is present."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class MessagesClient(Protocol):
    """The slice of the Anthropic client this module uses."""

    @property
    def messages(self) -> Any: ...


@dataclass
class RunSession:
    """One run, the tools that act on it, and the numbers they have produced.

    Facts accumulate across tool calls: if the agent analyses the run twice,
    numbers from both analyses are legitimate in the report.
    """

    run: Run
    load_mg: float
    facts: dict[str, float] = field(default_factory=dict)
    context: dict[str, str] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    def analyze_run(
        self,
        threshold_fraction: float = 0.01,
        baseline_mode: str = "flat",
        stop_at_valley: bool = False,
    ) -> dict[str, Any]:
        spec = self.run.spec
        windows = [(0.0, 5.0), (20.0, 25.0)] if baseline_mode == "linear" else (0.0, 5.0)
        peak = integrate_peak(
            self.run.volume_ml,
            self.run.uv_mau,
            extinction_coefficient=spec.extinction_coefficient,
            path_length_cm=spec.path_length_cm,
            baseline_window_ml=windows,
            threshold_fraction=threshold_fraction,
            baseline_mode=baseline_mode,
            stop_at_valley=stop_at_valley,
        )
        facts = build_facts(self.run, peak, self.load_mg)
        context = build_context(peak)
        self.facts.update(facts)
        self.facts["threshold_fraction"] = threshold_fraction
        self.context.update(context)
        return {**{k: round(v, 4) for k, v in facts.items()}, **context}

    def describe_run(self) -> dict[str, Any]:
        spec = self.run.spec
        described = {
            "load_mg": self.load_mg,
            "true_mass_mg": spec.true_mass_mg,
            "detector_noise_mau": spec.noise_mau,
            "baseline_drift_mau_per_ml": spec.baseline_drift_mau_per_ml,
            "second_component_present": bool(spec.extra_peaks),
        }
        self.facts.update(
            {k: float(v) for k, v in described.items() if isinstance(v, (int, float))}
        )
        return described

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(name)
        if name == "analyze_run":
            return self.analyze_run(**arguments)
        if name == "describe_run":
            return self.describe_run()
        raise KeyError(f"unknown tool: {name}")


def _text_of(content: list[Any]) -> str:
    parts = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


def draft_report(
    client: MessagesClient,
    run: Run,
    load_mg: float,
    model: str = MODEL,
    max_turns: int = 8,
    max_tokens: int = 4096,
) -> tuple[str, RunSession]:
    """Have the agent analyse the run and write the report.

    Returns the verified report and the session, so the caller can see which
    tools were used and which numbers were available.

    Raises :class:`ValueError` if the agent still cites an unsupported number
    after being told about it once.
    """
    session = RunSession(run=run, load_mg=load_mg)
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "Analyse this Protein A elution run and write the report. "
                "Decide the collection threshold and baseline mode yourself, and "
                "say why you chose them."
            ),
        }
    ]

    corrections_left = 1
    for _ in range(max_turns):
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":
            results = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                try:
                    payload = session.dispatch(block.name, dict(block.input))
                    result = {"type": "tool_result", "tool_use_id": block.id,
                              "content": json.dumps(payload)}
                except Exception as exc:  # a tool error is data for the agent
                    result = {"type": "tool_result", "tool_use_id": block.id,
                              "content": f"{type(exc).__name__}: {exc}", "is_error": True}
                results.append(result)
            messages.append({"role": "user", "content": results})
            continue

        draft = _text_of(response.content)
        problems = find_unsupported_numbers(draft, session.facts)
        if not problems:
            return draft, session

        if corrections_left <= 0:
            detail = "\n".join(f"  - {p}" for p in problems)
            raise ValueError(
                "agent kept citing numbers the analysis did not produce:\n" + detail
            )
        corrections_left -= 1
        listed = ", ".join(sorted({p.text for p in problems}))
        messages.append(
            {
                "role": "user",
                "content": (
                    f"These numbers in your report did not come from a tool result: "
                    f"{listed}. Replace each one with a figure from a tool result, "
                    "call a tool to obtain it, or remove the claim. Then give the "
                    "corrected report in full."
                ),
            }
        )

    raise RuntimeError(f"no report after {max_turns} turns")


def report_without_model(run: Run, load_mg: float, **analysis_kwargs: Any) -> str:
    """The no-credentials path: analyse and render the fixed template."""
    session = RunSession(run=run, load_mg=load_mg)
    session.analyze_run(**analysis_kwargs)
    return render_plain(session.facts, session.context)
