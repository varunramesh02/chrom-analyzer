"""Find the elution peak, integrate it, and report mass and step yield.

Every number a report shows is produced here, in plain Python, from the
measured trace. No language model is involved in any calculation.

Four analysis choices are deliberately exposed as parameters rather than
buried in the code, because they decide what the answer is:

1. ``baseline_window_ml`` - which part of the trace counts as signal-free, and
   therefore sets the zero. Two windows plus ``baseline_mode="linear"`` fits a
   sloping baseline, for a trace that drifts during a gradient.
2. ``threshold_fraction`` - where the peak is judged to start and end, as a
   fraction of its height. 0.05 (5%) is a common collection criterion.
3. ``stop_at_valley`` - whether the pool closes at the dip before a
   neighbouring peak, rather than running on through it.
4. The load mass passed to :func:`step_yield` - yield is meaningless without
   knowing what went on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Window = tuple[float, float]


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
    """Fitted baseline at the first sample of the trace."""
    baseline_slope_mau_per_ml: float
    """Slope of the fitted baseline; 0 in flat mode."""
    baseline_noise_mau: float
    start_reason: str = "threshold"
    """Why the pool opened here: 'threshold', 'valley' or 'edge'."""
    end_reason: str = "threshold"
    """Why the pool closed here: 'threshold', 'valley' or 'edge'."""
    n_missing: int = 0
    """Samples that were missing from the raw trace and had to be filled."""

    @property
    def width_ml(self) -> float:
        return self.end_ml - self.start_ml


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------


def _gap_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) index pairs for each run of True in ``mask``."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, mask.size - 1))
    return runs


def handle_missing(
    volume_ml: np.ndarray,
    uv_mau: np.ndarray,
    on_missing: str = "raise",
    max_gap_ml: float = 0.5,
) -> tuple[np.ndarray, int]:
    """Deal with NaNs in the trace. Returns (filled trace, count).

    Default is to refuse: integrating across a hole without saying so turns a
    data loss into a confident wrong number. ``on_missing="interpolate"``
    bridges short gaps linearly, but still refuses a gap longer than
    ``max_gap_ml``, where filling is invention rather than interpolation.
    """
    missing = ~np.isfinite(uv_mau)
    count = int(missing.sum())
    if count == 0:
        return uv_mau, 0

    if on_missing == "raise":
        first = int(np.argmax(missing))
        raise ValueError(
            f"{count} missing sample(s) in the UV trace, first at "
            f"{volume_ml[first]:.3f} mL. Pass on_missing='interpolate' to bridge "
            "short gaps, having decided that is acceptable for this run."
        )
    if on_missing != "interpolate":
        raise ValueError(f"on_missing must be 'raise' or 'interpolate', got {on_missing!r}")

    if missing.all():
        raise ValueError("the UV trace is entirely missing")

    for start, end in _gap_runs(missing):
        span = float(volume_ml[end] - volume_ml[start])
        if span > max_gap_ml:
            raise ValueError(
                f"gap of {span:.3f} mL at {volume_ml[start]:.3f} mL exceeds "
                f"max_gap_ml={max_gap_ml}; too wide to interpolate across"
            )

    filled = uv_mau.copy()
    good = ~missing
    filled[missing] = np.interp(volume_ml[missing], volume_ml[good], uv_mau[good])
    return filled, count


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------


def _as_windows(baseline_window_ml: Window | list[Window]) -> list[Window]:
    if isinstance(baseline_window_ml, (list, tuple)) and baseline_window_ml and isinstance(
        baseline_window_ml[0], (list, tuple)
    ):
        return [tuple(w) for w in baseline_window_ml]  # type: ignore[arg-type]
    return [tuple(baseline_window_ml)]  # type: ignore[arg-type]


def _window_mask(volume_ml: np.ndarray, windows: list[Window]) -> np.ndarray:
    mask = np.zeros(volume_ml.size, dtype=bool)
    for lo, hi in windows:
        if hi <= lo:
            raise ValueError(f"baseline window must be increasing, got {(lo, hi)}")
        mask |= (volume_ml >= lo) & (volume_ml <= hi)
    if mask.sum() < 2:
        raise ValueError(
            f"baseline window(s) {windows} contain {int(mask.sum())} points; "
            "widen them or check the volume axis"
        )
    return mask


def estimate_baseline(
    volume_ml: np.ndarray,
    uv_mau: np.ndarray,
    window_ml: Window | list[Window],
) -> tuple[float, float]:
    """Return (baseline level, noise) from stretches of trace with no protein.

    The window must be chosen from the method, not from the data: picking it
    after seeing the peak is how a baseline quietly becomes a free parameter.
    """
    windows = _as_windows(window_ml)
    mask = _window_mask(volume_ml, windows)
    segment = uv_mau[mask]
    return float(segment.mean()), float(segment.std())


def fit_baseline(
    volume_ml: np.ndarray,
    uv_mau: np.ndarray,
    window_ml: Window | list[Window],
    mode: str = "flat",
) -> tuple[np.ndarray, float, float, float]:
    """Return (baseline trace, level at first sample, slope, residual noise).

    ``flat`` takes the mean of the window(s). ``linear`` fits a straight line,
    which needs windows on both sides of the peak: a line through one window
    only extrapolates its own noise across the whole run.
    """
    windows = _as_windows(window_ml)
    mask = _window_mask(volume_ml, windows)

    if mode == "flat":
        level = float(uv_mau[mask].mean())
        baseline = np.full(volume_ml.size, level)
        slope = 0.0
    elif mode == "linear":
        if len(windows) < 2:
            raise ValueError(
                "baseline_mode='linear' needs two windows, one either side of "
                "the peak, e.g. [(0, 5), (20, 25)]"
            )
        slope, intercept = np.polyfit(volume_ml[mask], uv_mau[mask], 1)
        slope = float(slope)
        baseline = slope * volume_ml + intercept
    else:
        raise ValueError(f"baseline_mode must be 'flat' or 'linear', got {mode!r}")

    noise = float((uv_mau[mask] - baseline[mask]).std())
    return baseline, float(baseline[0]), slope, noise


# ---------------------------------------------------------------------------
# Peak bounds
# ---------------------------------------------------------------------------


def _walk(
    corrected: np.ndarray,
    apex: int,
    threshold: float,
    step: int,
    stop_at_valley: bool,
    valley_rise: float,
) -> tuple[int, str]:
    """Walk away from the apex until the peak ends. Returns (index, reason).

    Three ways to stop: the trace falls below ``threshold`` (the collection
    criterion), it turns and climbs ``valley_rise`` above a local minimum
    (a neighbouring peak), or the data runs out.
    """
    last = corrected.size - 1
    i = apex
    min_i, min_v = apex, corrected[apex]

    while 0 < i < last or (i == 0 and step > 0) or (i == last and step < 0):
        nxt = i + step
        if nxt < 0 or nxt > last:
            break
        i = nxt
        v = corrected[i]
        if v < min_v:
            min_v, min_i = v, i
        if v <= threshold:
            # Step back: the pool is the stretch that stayed above the cut,
            # not the first sample that fell below it. Including the crossing
            # sample adds half a sample width of area at each end.
            return i - step, "threshold"
        if stop_at_valley and min_i != apex and (v - min_v) > valley_rise:
            return min_i, "valley"
    return i, "edge"


def find_peak_bounds(
    volume_ml: np.ndarray,
    uv_corrected: np.ndarray,
    threshold_fraction: float = 0.05,
    search_window_ml: Window | None = None,
    stop_at_valley: bool = False,
    noise_mau: float = 0.0,
) -> tuple[int, int, int, str, str]:
    """Locate the main peak: (start, apex, end, start reason, end reason).

    The apex is the tallest point in the search window. The bounds are where
    the signal last fell below ``threshold_fraction`` of the apex height,
    which mirrors how a collection window is set on a real system, or where it
    turns upward into a neighbouring peak if ``stop_at_valley`` is on.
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
    apex_height = float(uv_corrected[apex])
    threshold = apex_height * threshold_fraction

    # A rise must clear the noise before it counts as a real neighbouring
    # peak, or every wobble in a noisy trace would close the pool.
    valley_rise = max(5.0 * noise_mau, 0.02 * apex_height)

    start, start_reason = _walk(uv_corrected, apex, threshold, -1, stop_at_valley, valley_rise)
    end, end_reason = _walk(uv_corrected, apex, threshold, +1, stop_at_valley, valley_rise)
    return start, apex, end, start_reason, end_reason


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def integrate_peak(
    volume_ml: np.ndarray,
    uv_mau: np.ndarray,
    extinction_coefficient: float,
    path_length_cm: float,
    baseline_window_ml: Window | list[Window] = (0.0, 5.0),
    threshold_fraction: float = 0.05,
    search_window_ml: Window | None = None,
    baseline_mode: str = "flat",
    stop_at_valley: bool = False,
    on_missing: str = "raise",
    max_gap_ml: float = 0.5,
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

    uv_filled, n_missing = handle_missing(volume_ml, uv_mau, on_missing, max_gap_ml)

    baseline, level, slope, noise = fit_baseline(
        volume_ml, uv_filled, baseline_window_ml, baseline_mode
    )
    corrected = uv_filled - baseline

    start, apex, end, start_reason, end_reason = find_peak_bounds(
        volume_ml,
        corrected,
        threshold_fraction,
        search_window_ml,
        stop_at_valley=stop_at_valley,
        noise_mau=noise,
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
        baseline_mau=level,
        baseline_slope_mau_per_ml=slope,
        baseline_noise_mau=noise,
        start_reason=start_reason,
        end_reason=end_reason,
        n_missing=n_missing,
    )


def step_yield(recovered_mg: float, load_mg: float) -> float:
    """Recovered mass as a percentage of the mass loaded onto the column."""
    if load_mg <= 0:
        raise ValueError("load mass must be positive")
    return 100.0 * recovered_mg / load_mg
