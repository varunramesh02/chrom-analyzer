"""Generate simulated Protein A chromatography elution data.

Simulated data is used on purpose: we choose the true peak mass, so every
analysis result can be checked against a known answer. No real process data
is used anywhere in this project.

The UV peak is modelled as an exponentially modified Gaussian (EMG), which is
the usual shape for a chromatographic peak: roughly Gaussian with a tail on
the trailing side.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PeakSpec:
    """One extra component riding on the main peak.

    An aggregate shoulder is the usual case: a smaller peak a short distance
    after the monomer, partly resolved from it.
    """

    mass_mg: float
    centre_ml: float
    width_ml: float = 0.9
    tail_ml: float = 0.6


@dataclass
class RunSpec:
    """Everything needed to generate one simulated elution run.

    Volumes are in mL, UV absorbance in mAU, conductivity in mS/cm.
    """

    # --- the known truth we will later try to recover ---
    true_mass_mg: float = 10.0
    """Protein mass in the elution peak. This is the answer the analyzer
    should find."""

    # --- peak shape ---
    peak_centre_ml: float = 12.0
    peak_width_ml: float = 0.9
    """Gaussian standard deviation before tailing is applied."""
    tail_ml: float = 0.6
    """Exponential tail constant. 0 gives a symmetric Gaussian."""

    # --- detector / column constants ---
    extinction_coefficient: float = 1.4
    """mL/(mg*cm). 1.4 is a typical value for an IgG at 280 nm."""
    path_length_cm: float = 0.2

    # --- acquisition ---
    volume_start_ml: float = 0.0
    volume_end_ml: float = 25.0
    step_ml: float = 0.01

    # --- imperfections (stage 2 raises these) ---
    baseline_mau: float = 4.0
    """Flat detector offset, present even with no protein."""
    baseline_drift_mau_per_ml: float = 0.0
    noise_mau: float = 0.0
    """Standard deviation of Gaussian detector noise."""

    # --- buffer traces, for plotting context ---
    elution_start_ml: float = 10.0
    """Where the low-pH elution buffer reaches the detector."""
    wash_conductivity: float = 15.0
    elution_conductivity: float = 4.0
    wash_ph: float = 7.4
    elution_ph: float = 3.5

    # --- extra components ---
    extra_peaks: list[PeakSpec] = field(default_factory=list)
    """Additional peaks, e.g. an aggregate shoulder. Their mass is NOT counted
    in ``true_mass_mg``, which stays the truth for the main peak alone."""

    seed: int = 0

    extras: dict = field(default_factory=dict)


@dataclass
class Run:
    """One simulated run: the traces plus the truth used to make them."""

    volume_ml: np.ndarray
    uv_mau: np.ndarray
    conductivity: np.ndarray
    ph: np.ndarray
    spec: RunSpec

    @property
    def true_mass_mg(self) -> float:
        return self.spec.true_mass_mg


def _emg(x: np.ndarray, centre: float, sigma: float, tau: float) -> np.ndarray:
    """Exponentially modified Gaussian, normalised to unit area.

    With tau = 0 this is a plain Gaussian. Larger tau adds a trailing tail.
    Computed by convolution rather than the closed form, which keeps the
    function readable and avoids the overflow the analytic erfc term hits for
    small tau.
    """
    gauss = np.exp(-0.5 * ((x - centre) / sigma) ** 2)
    if tau <= 0:
        shape = gauss
    else:
        # Decaying exponential kernel, sampled on the same spacing as x.
        dx = float(x[1] - x[0])
        kernel_x = np.arange(0.0, 8.0 * tau, dx)
        kernel = np.exp(-kernel_x / tau)
        # 'full' then truncate, NOT mode='same': 'same' centres the result on
        # the kernel, which drags the apex upstream by half the kernel length
        # (2.4 mL at the default settings). Tailing must only push material
        # later, never earlier.
        shape = np.convolve(gauss, kernel, mode="full")[: x.size]
    area = np.trapezoid(shape, x)
    return shape / area


def simulate_run(spec: RunSpec | None = None) -> Run:
    """Build one simulated elution run from a spec."""
    spec = spec or RunSpec()
    rng = np.random.default_rng(spec.seed)

    volume = np.arange(spec.volume_start_ml, spec.volume_end_ml, spec.step_ml)

    # Convert the known mass into the peak area it must produce, then scale
    # the unit-area peak shape to match. This is Beer-Lambert rearranged:
    #   mass_mg = area_mau_ml / 1000 / (eps * path)
    def area_for(mass_mg: float) -> float:
        return mass_mg * 1000.0 * spec.extinction_coefficient * spec.path_length_cm

    peak = area_for(spec.true_mass_mg) * _emg(
        volume, spec.peak_centre_ml, spec.peak_width_ml, spec.tail_ml
    )
    for extra in spec.extra_peaks:
        peak = peak + area_for(extra.mass_mg) * _emg(
            volume, extra.centre_ml, extra.width_ml, extra.tail_ml
        )

    baseline = spec.baseline_mau + spec.baseline_drift_mau_per_ml * volume
    noise = rng.normal(0.0, spec.noise_mau, size=volume.size) if spec.noise_mau else 0.0
    uv = peak + baseline + noise

    eluting = volume >= spec.elution_start_ml
    conductivity = np.where(eluting, spec.elution_conductivity, spec.wash_conductivity)
    ph = np.where(eluting, spec.elution_ph, spec.wash_ph)

    return Run(volume_ml=volume, uv_mau=uv, conductivity=conductivity, ph=ph, spec=spec)
