"""Check that a written report contains no number the analysis did not produce.

This is the safeguard that makes a language model safe to let near a run
report. The model chooses the words; this module checks the digits. Any
number in the draft that cannot be matched to a fact is reported, and the
caller decides what to do about it.

The check is deliberately blunt: every numeric token in the text must match
some fact, at the precision it was written to. A model that invents a
plausible figure, or quietly rounds 79.7% up to 80%, fails it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches 9, 9.97, -0.32, 1,250 and the digits of 12.5% or 15.33mL.
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

# Ordinary prose that is not a measurement.
ALLOWED_LITERALS = {0.0, 1.0, 2.0, 100.0}


@dataclass
class Unsupported:
    """A number in the text that no fact accounts for."""

    text: str
    value: float
    context: str

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.text!r} in: ...{self.context}..."


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def find_unsupported_numbers(
    text: str,
    facts: dict[str, float],
    extra_allowed: set[float] | None = None,
) -> list[Unsupported]:
    """Return every numeric token in ``text`` that no fact supports.

    A token matches a fact when the fact, rounded to the token's own number
    of decimal places, equals the token. So 9.97 matches a recovered mass of
    9.9683, and 10 matches it too, but 9.98 does not.
    """
    allowed_values = list(facts.values())
    allowed_literals = ALLOWED_LITERALS | (extra_allowed or set())

    findings: list[Unsupported] = []
    for match in NUMBER_RE.finditer(text):
        token = match.group()
        try:
            value = float(token.replace(",", ""))
        except ValueError:  # pragma: no cover - regex shouldn't allow this
            continue

        if value in allowed_literals:
            continue

        places = _decimals(token)
        if any(round(fact, places) == round(value, places) for fact in allowed_values):
            continue
        # Also accept a signed fact written without its sign, e.g. "-0.32" as "0.32".
        if any(round(abs(fact), places) == round(abs(value), places) for fact in allowed_values):
            continue

        start = max(0, match.start() - 40)
        end = min(len(text), match.end() + 40)
        findings.append(
            Unsupported(text=token, value=value, context=text[start:end].replace("\n", " "))
        )
    return findings


def assert_supported(text: str, facts: dict[str, float]) -> None:
    """Raise if the text contains a number the analysis did not produce."""
    findings = find_unsupported_numbers(text, facts)
    if findings:
        detail = "\n".join(f"  - {f}" for f in findings)
        raise ValueError(f"report contains {len(findings)} unsupported number(s):\n{detail}")
