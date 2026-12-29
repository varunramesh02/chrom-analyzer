"""Find the elution peak, integrate it, and report mass and step yield.

Every number a report shows is produced here, in plain Python, from the
measured trace. No language model is involved in any calculation.

Three analysis choices are deliberately exposed as parameters rather than
buried in the code, because they decide what the answer is:

1. ``baseline_window_ml`` - which part of the trace counts as signal-free, and
   therefore sets the zero.
2. ``threshold_fraction`` - where the peak is judged to start and end, as a
   fraction of its height. 0.05 (5%) is a common collection criterion.
3. The load mass passed to :func:`step_yield` - yield is meaningless without
   knowing what went on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PeakResult:
    """The outcome of integrating one peak."""

    start_ml: float
    end_ml: float
    apex_ml: float
    apex_height_mau: float
    area_mau_ml: float
    mass_mg: float
    baseline_mau: float
    baseline_noise_mau: float

    @property
    def width_ml(self) -> float:
        return self.end_ml - self.start_ml


def estimate_baseline(
    volume_ml: np.ndarray,
    uv_mau: np.ndarray,
    window_ml: tuple[float, float],
) -> tuple[float, float]:
    """Return (baseline level, noise) from a stretch of trace with no protein.

    The window must be chosen from the method, not from the data: picking it
    after seeing the peak is how a baseline quietly becomes a free parameter.
    """
    lo, hi = window_ml
    if hi <= lo:
        raise ValueError(f"baseline window must be increasing, got {window_ml}")
    mask = (volume_ml >= lo) & (volume_ml <= hi)
    if mask.sum() < 2:
        raise ValueError(
            f"baseline window {window_ml} mL contains {int(mask.sum())} points; "
            "widen it or check the volume axis"
        )
    segment = uv_mau[mask]
    return float(segment.mean()), float(segment.std())


def find_peak_bounds(
    volume_ml: np.ndarray,
    uv_corrected: np.ndarray,
    threshold_fraction: float = 0.05,
    search_window_ml: tuple[float, float] | None = None,
) -> tuple[int, int, int]:
    """Locate the main peak as (start index, apex index, end index).

    The apex is the tallest point in the search window. The bounds are the
    nearest points either side where the signal last fell below
    ``threshold_fraction`` of the apex height, which mirrors how a collection
    window is set on a real system.
    """
    if not 0 < threshold_fraction < 1:
        raise ValueError("threshold_fraction must be between 0 and 1")

    if search_window_ml is None:
        search = np.ones(volume_ml.size, dtype=bool)
    else:
        lo, hi = search_window_ml
        search = (volume_ml >= lo) & (volume_ml <= hi)
        if not search.any():
            raise ValueError(f"search window {search_window_ml} mL contains no data")

    candidates = np.where(search, uv_corrected, -np.inf)
    apex = int(np.argmax(candidates))
    threshold = uv_corrected[apex] * threshold_fraction

    # Walk outwards from the apex until the trace drops below the threshold.
    start = apex
    while start > 0 and uv_corrected[start - 1] >= threshold:
        start -= 1
    end = apex
    last = uv_corrected.size - 1
    while end < last and uv_corrected[end + 1] >= threshold:
        end += 1

    return start, apex, end


def integrate_peak(
    volume_ml: np.ndarray,
    uv_mau: np.ndarray,
    extinction_coefficient: float,
    path_length_cm: float,
    baseline_window_ml: tuple[float, float] = (0.0, 5.0),
    threshold_fraction: float = 0.05,
    search_window_ml: tuple[float, float] | None = None,
) -> PeakResult:
    """Integrate the main UV peak and convert its area to protein mass.

    Mass follows Beer-Lambert:

        mass (mg) = area (mAU*mL) / 1000 / (extinction coefficient * path length)

    The 1000 converts mAU to AU. The extinction coefficient is in mL/(mg*cm)
    and the path length in cm, so the result is in mg.
    """
    if volume_ml.size != uv_mau.size:
        raise ValueError("volume and UV traces must be the same length")
    if extinction_coefficient <= 0 or path_length_cm <= 0:
        raise ValueError("extinction coefficient and path length must be positive")

    baseline, noise = estimate_baseline(volume_ml, uv_mau, baseline_window_ml)
    corrected = uv_mau - baseline

    start, apex, end = find_peak_bounds(
        volume_ml, corrected, threshold_fraction, search_window_ml
    )

    area = float(np.trapezoid(corrected[start : end + 1], volume_ml[start : end + 1]))
    mass = area / 1000.0 / (extinction_coefficient * path_length_cm)

    return PeakResult(
        start_ml=float(volume_ml[start]),
        end_ml=float(volume_ml[end]),
        apex_ml=float(volume_ml[apex]),
        apex_height_mau=float(corrected[apex]),
        area_mau_ml=area,
        mass_mg=mass,
        baseline_mau=baseline,
        baseline_noise_mau=noise,
    )


def step_yield(recovered_mg: float, load_mg: float) -> float:
    """Recovered mass as a percentage of the mass loaded onto the column."""
    if load_mg <= 0:
        raise ValueError("load mass must be positive")
    return 100.0 * recovered_mg / load_mg
