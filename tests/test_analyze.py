"""First tests: does the analyzer recover a mass we already know?

Stage 2 adds the awkward cases (noise, drift, overlapping peaks, gaps).
"""

from __future__ import annotations

import numpy as np
import pytest

from chromlab.analyze import estimate_baseline, integrate_peak, step_yield
from chromlab.simulate import RunSpec, simulate_run


def analyse(spec: RunSpec, **kwargs):
    run = simulate_run(spec)
    peak = integrate_peak(
        run.volume_ml,
        run.uv_mau,
        extinction_coefficient=spec.extinction_coefficient,
        path_length_cm=spec.path_length_cm,
        **kwargs,
    )
    return run, peak


def test_hand_calculation():
    """The worked example: 2800 mAU*mL at eps 1.4, path 0.2 cm is 10 mg.

    mass = 2800 / 1000 / (1.4 * 0.2) = 10.0
    """
    volume = np.linspace(0.0, 10.0, 1001)
    # A 2.8 mAU*mL/unit rectangle 1 mL wide and 2800 mAU tall would be awkward
    # to integrate exactly, so use a flat-topped block of known area.
    uv = np.zeros_like(volume)
    block = (volume >= 4.0) & (volume <= 5.0)
    uv[block] = 2800.0  # 2800 mAU over 1.0 mL = 2800 mAU*mL
    peak = integrate_peak(
        volume,
        uv,
        extinction_coefficient=1.4,
        path_length_cm=0.2,
        baseline_window_ml=(0.0, 3.0),
        threshold_fraction=0.05,
    )
    assert peak.area_mau_ml == pytest.approx(2800.0, rel=1e-3)
    assert peak.mass_mg == pytest.approx(10.0, rel=1e-3)


def test_recovers_known_mass_clean_run():
    """A clean run, collected to 1% of apex height, lands within 0.5%.

    The threshold matters: see test_threshold_sets_how_much_tail_is_lost.
    """
    spec = RunSpec(true_mass_mg=10.0)
    run, peak = analyse(spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01)
    error_pct = 100.0 * abs(peak.mass_mg - run.true_mass_mg) / run.true_mass_mg
    assert error_pct < 0.5, f"recovered {peak.mass_mg:.3f} mg vs true {run.true_mass_mg} mg"


@pytest.mark.parametrize("true_mass", [1.0, 5.0, 10.0, 50.0, 250.0])
def test_mass_is_linear_over_the_range(true_mass):
    """Recovery should hold across two and a half orders of magnitude."""
    spec = RunSpec(true_mass_mg=true_mass)
    run, peak = analyse(spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01)
    assert peak.mass_mg == pytest.approx(true_mass, rel=0.01)


def test_baseline_offset_is_removed():
    """A 50 mAU detector offset must not change the recovered mass."""
    low = RunSpec(true_mass_mg=10.0, baseline_mau=0.0)
    high = RunSpec(true_mass_mg=10.0, baseline_mau=50.0)
    _, peak_low = analyse(low, baseline_window_ml=(0.0, 5.0))
    _, peak_high = analyse(high, baseline_window_ml=(0.0, 5.0))
    assert peak_high.mass_mg == pytest.approx(peak_low.mass_mg, rel=1e-6)
    assert peak_high.baseline_mau == pytest.approx(50.0, abs=0.1)


def test_peak_bounds_bracket_the_apex():
    spec = RunSpec(true_mass_mg=10.0, peak_centre_ml=12.0)
    _, peak = analyse(spec, baseline_window_ml=(0.0, 5.0))
    assert peak.start_ml < peak.apex_ml < peak.end_ml
    assert peak.apex_ml == pytest.approx(12.0, abs=0.6)  # tail shifts the apex slightly


def test_wider_threshold_captures_more_area():
    """A 1% cut collects more of the tail than a 10% cut."""
    spec = RunSpec(true_mass_mg=10.0)
    _, tight = analyse(spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.10)
    _, wide = analyse(spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01)
    assert wide.area_mau_ml > tight.area_mau_ml
    assert wide.width_ml > tight.width_ml


@pytest.mark.parametrize(
    "threshold_fraction, max_loss_pct",
    [(0.10, 4.0), (0.05, 2.0), (0.02, 0.8), (0.01, 0.4)],
)
def test_threshold_sets_how_much_tail_is_lost(threshold_fraction, max_loss_pct):
    """Cutting the pool higher up the peak loses tail, and so loses mass.

    This is physics, not a defect: a tailing peak keeps eluting below the cut.
    The numbers are recorded here so a change in the integration code that
    alters them fails loudly. For the default peak shape the losses are
    roughly 3.8% at a 10% cut, 1.8% at 5%, 0.7% at 2% and 0.3% at 1%.
    """
    spec = RunSpec(true_mass_mg=10.0)
    run, peak = analyse(
        spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=threshold_fraction
    )
    loss_pct = 100.0 * (run.true_mass_mg - peak.mass_mg) / run.true_mass_mg
    assert 0.0 < loss_pct < max_loss_pct


def test_step_yield():
    assert step_yield(10.0, 12.5) == pytest.approx(80.0)


def test_step_yield_rejects_zero_load():
    with pytest.raises(ValueError):
        step_yield(10.0, 0.0)


def test_baseline_window_must_contain_data():
    volume = np.linspace(0.0, 10.0, 101)
    uv = np.zeros_like(volume)
    with pytest.raises(ValueError):
        estimate_baseline(volume, uv, (50.0, 60.0))


def test_threshold_fraction_is_validated():
    spec = RunSpec()
    with pytest.raises(ValueError):
        analyse(spec, threshold_fraction=1.5)
