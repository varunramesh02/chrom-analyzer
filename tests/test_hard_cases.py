"""Stage 2: the cases a real trace throws at you.

Written before the code that handles them. Each one describes a thing that
actually goes wrong on an AKTA: a noisy detector, a baseline that walks during
a gradient, a shoulder of aggregate riding on the monomer peak, and gaps where
the acquisition dropped samples.
"""

from __future__ import annotations

import numpy as np
import pytest

from chromlab.analyze import integrate_peak, step_yield
from chromlab.simulate import PeakSpec, RunSpec, simulate_run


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


# --------------------------------------------------------------------------
# Detector noise
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_noise_does_not_bias_the_mass(seed):
    """2 mAU of noise should scatter the answer, not shift it.

    Ten seeds, each within 1%. Noise averages out across an integration
    window; a systematic error would not.
    """
    spec = RunSpec(true_mass_mg=10.0, noise_mau=2.0, seed=seed)
    run, peak = analyse(spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01)
    error_pct = 100.0 * abs(peak.mass_mg - run.true_mass_mg) / run.true_mass_mg
    assert error_pct < 1.0, f"seed {seed}: recovered {peak.mass_mg:.3f} mg"


def test_noise_scatter_is_small_and_centred():
    """Across 30 runs the mean error is near zero and the spread is tight."""
    errors = []
    for seed in range(30):
        spec = RunSpec(true_mass_mg=10.0, noise_mau=2.0, seed=seed)
        run, peak = analyse(spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01)
        errors.append(100.0 * (peak.mass_mg - run.true_mass_mg) / run.true_mass_mg)
    errors = np.array(errors)
    assert abs(errors.mean()) < 0.5, f"mean error {errors.mean():+.3f}% suggests a bias"
    assert errors.std() < 1.0, f"spread {errors.std():.3f}% is larger than expected"


def test_reported_noise_tracks_the_detector():
    """The noise figure in the result should reflect what was simulated."""
    spec = RunSpec(true_mass_mg=10.0, noise_mau=2.0, seed=1)
    _, peak = analyse(spec, baseline_window_ml=(0.0, 5.0))
    assert peak.baseline_noise_mau == pytest.approx(2.0, rel=0.25)


# --------------------------------------------------------------------------
# Drifting baseline
# --------------------------------------------------------------------------


def test_flat_baseline_fails_on_a_drifting_trace():
    """A flat baseline under a rising trace over-reads: this is the motivation.

    Documented as a test so the limitation is explicit rather than folklore.
    """
    spec = RunSpec(true_mass_mg=10.0, baseline_drift_mau_per_ml=2.0)
    run, peak = analyse(
        spec,
        baseline_window_ml=(0.0, 5.0),
        threshold_fraction=0.01,
        baseline_mode="flat",
    )
    error_pct = 100.0 * (peak.mass_mg - run.true_mass_mg) / run.true_mass_mg
    assert error_pct > 5.0, "expected a flat baseline to over-read on a drifting trace"


@pytest.mark.parametrize("drift", [0.0, 0.5, 2.0, 5.0])
def test_linear_baseline_handles_drift(drift):
    """Fitting a line through a window either side of the peak removes drift."""
    spec = RunSpec(true_mass_mg=10.0, baseline_drift_mau_per_ml=drift)
    run, peak = analyse(
        spec,
        baseline_window_ml=[(0.0, 5.0), (20.0, 25.0)],
        threshold_fraction=0.01,
        baseline_mode="linear",
    )
    assert peak.mass_mg == pytest.approx(run.true_mass_mg, rel=0.015)


def test_linear_mode_needs_two_windows():
    """One window cannot define a slope; say so rather than guess."""
    spec = RunSpec(true_mass_mg=10.0)
    with pytest.raises(ValueError, match="two"):
        analyse(spec, baseline_window_ml=(0.0, 5.0), baseline_mode="linear")


def test_drift_and_noise_together():
    spec = RunSpec(true_mass_mg=10.0, baseline_drift_mau_per_ml=2.0, noise_mau=2.0, seed=3)
    run, peak = analyse(
        spec,
        baseline_window_ml=[(0.0, 5.0), (20.0, 25.0)],
        threshold_fraction=0.01,
        baseline_mode="linear",
    )
    assert peak.mass_mg == pytest.approx(run.true_mass_mg, rel=0.02)


# --------------------------------------------------------------------------
# Overlapping peaks
# --------------------------------------------------------------------------


def test_shoulder_is_not_swallowed_into_the_main_peak():
    """An aggregate shoulder must be cut at the valley, not integrated in.

    Without a valley cut the walk outwards runs straight through the dip and
    counts both peaks as one, inflating the monomer mass.
    """
    spec = RunSpec(
        true_mass_mg=10.0,
        extra_peaks=[PeakSpec(mass_mg=3.0, centre_ml=15.5, width_ml=0.9, tail_ml=0.6)],
    )
    run, peak = analyse(
        spec,
        baseline_window_ml=(0.0, 5.0),
        threshold_fraction=0.01,
        stop_at_valley=True,
    )
    # The main peak is 10 mg; swallowing the shoulder would push it past 12.
    assert peak.mass_mg < 11.5, f"shoulder leaked in: {peak.mass_mg:.2f} mg"
    assert peak.mass_mg > 8.5, f"cut too tight: {peak.mass_mg:.2f} mg"
    assert peak.end_ml < 15.5, "pool should close before the second apex"


def test_valley_cut_is_recorded_in_the_result():
    """When a bound is set by a valley rather than the threshold, say so."""
    spec = RunSpec(
        true_mass_mg=10.0,
        extra_peaks=[PeakSpec(mass_mg=3.0, centre_ml=15.5, width_ml=0.9, tail_ml=0.6)],
    )
    _, peak = analyse(
        spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01, stop_at_valley=True
    )
    assert peak.end_reason == "valley"
    assert peak.start_reason == "threshold"


def test_well_separated_peaks_are_unaffected_by_the_valley_rule():
    """A clean single peak gives the same answer with the rule on or off."""
    spec = RunSpec(true_mass_mg=10.0)
    _, without = analyse(spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01)
    _, with_rule = analyse(
        spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01, stop_at_valley=True
    )
    assert with_rule.mass_mg == pytest.approx(without.mass_mg, rel=1e-6)


def test_valley_rule_survives_noise():
    """A noisy trace has many tiny local minima; they must not cut the pool."""
    spec = RunSpec(
        true_mass_mg=10.0,
        noise_mau=2.0,
        seed=7,
        extra_peaks=[PeakSpec(mass_mg=3.0, centre_ml=15.5, width_ml=0.9, tail_ml=0.6)],
    )
    run, peak = analyse(
        spec, baseline_window_ml=(0.0, 5.0), threshold_fraction=0.01, stop_at_valley=True
    )
    assert peak.mass_mg == pytest.approx(10.0, rel=0.15)
    assert peak.apex_ml == pytest.approx(12.5, abs=1.0)


# --------------------------------------------------------------------------
# Missing values
# --------------------------------------------------------------------------


def test_missing_values_raise_by_default():
    """Silently integrating around a gap is the dangerous option."""
    spec = RunSpec(true_mass_mg=10.0)
    run = simulate_run(spec)
    uv = run.uv_mau.copy()
    uv[1200:1210] = np.nan
    with pytest.raises(ValueError, match="missing"):
        integrate_peak(
            run.volume_ml,
            uv,
            extinction_coefficient=spec.extinction_coefficient,
            path_length_cm=spec.path_length_cm,
            baseline_window_ml=(0.0, 5.0),
        )


def test_missing_values_can_be_interpolated_on_request():
    """A short gap can be bridged, and the result stays close to the truth."""
    spec = RunSpec(true_mass_mg=10.0)
    run = simulate_run(spec)
    uv = run.uv_mau.copy()
    uv[1200:1210] = np.nan  # 0.1 mL gap on the peak
    peak = integrate_peak(
        run.volume_ml,
        uv,
        extinction_coefficient=spec.extinction_coefficient,
        path_length_cm=spec.path_length_cm,
        baseline_window_ml=(0.0, 5.0),
        threshold_fraction=0.01,
        on_missing="interpolate",
    )
    assert peak.mass_mg == pytest.approx(10.0, rel=0.01)
    assert peak.n_missing == 10


def test_large_gap_is_refused_even_when_interpolating():
    """Bridging a 2 mL hole through the peak is not interpolation, it is invention."""
    spec = RunSpec(true_mass_mg=10.0)
    run = simulate_run(spec)
    uv = run.uv_mau.copy()
    uv[1100:1300] = np.nan  # 2 mL gap
    with pytest.raises(ValueError, match="gap"):
        integrate_peak(
            run.volume_ml,
            uv,
            extinction_coefficient=spec.extinction_coefficient,
            path_length_cm=spec.path_length_cm,
            baseline_window_ml=(0.0, 5.0),
            on_missing="interpolate",
            max_gap_ml=0.5,
        )


def test_missing_values_in_the_baseline_window_are_handled():
    spec = RunSpec(true_mass_mg=10.0)
    run = simulate_run(spec)
    uv = run.uv_mau.copy()
    uv[100:110] = np.nan
    peak = integrate_peak(
        run.volume_ml,
        uv,
        extinction_coefficient=spec.extinction_coefficient,
        path_length_cm=spec.path_length_cm,
        baseline_window_ml=(0.0, 5.0),
        on_missing="interpolate",
    )
    assert np.isfinite(peak.baseline_mau)


# --------------------------------------------------------------------------
# Yield, end to end
# --------------------------------------------------------------------------


def test_yield_on_a_realistic_run():
    """Noise, drift and a shoulder at once: yield should still be sane."""
    spec = RunSpec(
        true_mass_mg=10.0,
        noise_mau=2.0,
        baseline_drift_mau_per_ml=1.0,
        seed=11,
        extra_peaks=[PeakSpec(mass_mg=3.0, centre_ml=15.5, width_ml=0.9, tail_ml=0.6)],
    )
    run, peak = analyse(
        spec,
        baseline_window_ml=[(0.0, 5.0), (20.0, 25.0)],
        threshold_fraction=0.01,
        baseline_mode="linear",
        stop_at_valley=True,
    )
    recovered_yield = step_yield(peak.mass_mg, load_mg=12.5)
    assert 70.0 < recovered_yield < 90.0, f"yield {recovered_yield:.1f}% is implausible"
