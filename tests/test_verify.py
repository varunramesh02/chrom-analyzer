"""The safeguard: a report may not contain a number the analysis did not produce."""

from __future__ import annotations

import pytest

from chromlab.analyze import integrate_peak
from chromlab.report import build_context, build_facts, render_plain
from chromlab.simulate import RunSpec, simulate_run
from chromlab.verify import assert_supported, find_unsupported_numbers


@pytest.fixture
def analysis():
    spec = RunSpec(true_mass_mg=10.0)
    run = simulate_run(spec)
    peak = integrate_peak(
        run.volume_ml,
        run.uv_mau,
        extinction_coefficient=spec.extinction_coefficient,
        path_length_cm=spec.path_length_cm,
        baseline_window_ml=(0.0, 5.0),
        threshold_fraction=0.01,
    )
    return build_facts(run, peak, load_mg=12.5), build_context(peak)


def test_the_generated_report_passes_its_own_check(analysis):
    """The template report must contain only numbers the analysis produced."""
    facts, context = analysis
    assert_supported(render_plain(facts, context), facts)


def test_a_real_figure_is_accepted(analysis):
    facts, _ = analysis
    text = f"Recovered {facts['recovered_mass_mg']:.3f} mg."
    assert find_unsupported_numbers(text, facts) == []


def test_rounding_a_real_figure_is_accepted(analysis):
    """9.97 and 10 both round-match a recovered mass of 9.968."""
    facts, _ = analysis
    assert facts["recovered_mass_mg"] == pytest.approx(9.968, abs=0.001)
    assert find_unsupported_numbers("Recovered 9.97 mg.", facts) == []
    assert find_unsupported_numbers("Recovered about 10 mg.", facts) == []


def test_an_invented_figure_is_caught(analysis):
    """The failure this whole module exists for."""
    facts, _ = analysis
    text = "Recovered 9.968 mg, with host cell protein at 48 ppm."
    problems = find_unsupported_numbers(text, facts)
    assert [p.text for p in problems] == ["48"]


def test_a_quietly_wrong_figure_is_caught(analysis):
    """79.7% silently reported as 82% is exactly the kind of drift to catch."""
    facts, _ = analysis
    assert facts["step_yield_pct"] == pytest.approx(79.7, abs=0.1)
    problems = find_unsupported_numbers("Step yield was 82%.", facts)
    assert [p.text for p in problems] == ["82"]


def test_precision_beyond_the_fact_is_caught(analysis):
    """Inventing decimal places is inventing data."""
    facts, _ = analysis
    problems = find_unsupported_numbers("Recovered 9.9681234 mg.", facts)
    assert [p.text for p in problems] == ["9.9681234"]


def test_signed_figures_match_unsigned_text(analysis):
    """An error of -0.32% may be written as 'short by 0.32%'."""
    facts, _ = analysis
    assert facts["recovery_error_pct"] < 0
    assert find_unsupported_numbers("Short of the true mass by 0.32%.", facts) == []


def test_method_constants_are_supported(analysis):
    facts, _ = analysis
    text = "Absorbance at 280 nm through a 0.2 cm path, eluted at pH 3.5."
    assert find_unsupported_numbers(text, facts) == []


def test_assert_supported_raises_with_detail(analysis):
    facts, _ = analysis
    with pytest.raises(ValueError, match="unsupported number"):
        assert_supported("Aggregate was 3.1% by SEC.", facts)


def test_small_counting_numbers_are_allowed(analysis):
    """Prose like 'two windows' or '100%' is not a measurement claim."""
    facts, _ = analysis
    assert find_unsupported_numbers("Fitted across 2 baseline windows.", facts) == []
