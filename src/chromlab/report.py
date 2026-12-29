"""Turn an analysis into a fixed set of facts, and into a plain report.

The facts dictionary is the contract between the analysis and anything that
writes prose about it. Every number a report is allowed to contain lives here,
computed by :mod:`chromlab.analyze`. A language model may choose words; it may
not choose numbers.

:func:`render_plain` writes a report with no model involved, so the package is
useful, and testable, without any API credentials.
"""

from __future__ import annotations

from .analyze import PeakResult, step_yield
from .simulate import Run


def build_facts(run: Run, peak: PeakResult, load_mg: float) -> dict[str, float]:
    """Every number that may appear in a report on this run.

    Keys are stable names; values are the computed quantities. Constants that
    describe the method (wavelength, path length, buffer pH) are included
    because a report may legitimately mention them, and anything not here is
    by definition unsupported.
    """
    spec = run.spec
    recovered_yield = step_yield(peak.mass_mg, load_mg)

    facts: dict[str, float] = {
        # method constants
        "uv_wavelength_nm": 280.0,
        "extinction_coefficient_ml_per_mg_cm": spec.extinction_coefficient,
        "path_length_cm": spec.path_length_cm,
        "elution_ph": spec.elution_ph,
        "wash_ph": spec.wash_ph,
        "elution_conductivity_ms_per_cm": spec.elution_conductivity,
        "wash_conductivity_ms_per_cm": spec.wash_conductivity,
        # inputs
        "load_mg": load_mg,
        "true_mass_mg": run.true_mass_mg,
        "run_start_ml": float(run.volume_ml[0]),
        "run_end_ml": float(run.volume_ml[-1]),
        # measurements
        "baseline_mau": peak.baseline_mau,
        "baseline_slope_mau_per_ml": peak.baseline_slope_mau_per_ml,
        "baseline_noise_mau": peak.baseline_noise_mau,
        "pool_start_ml": peak.start_ml,
        "pool_end_ml": peak.end_ml,
        "pool_width_ml": peak.width_ml,
        "apex_ml": peak.apex_ml,
        "apex_height_mau": peak.apex_height_mau,
        "peak_area_mau_ml": peak.area_mau_ml,
        "recovered_mass_mg": peak.mass_mg,
        "step_yield_pct": recovered_yield,
        "missing_samples": float(peak.n_missing),
        # derived comparison
        "recovery_error_pct": 100.0 * (peak.mass_mg - run.true_mass_mg) / run.true_mass_mg,
        "mass_shortfall_mg": run.true_mass_mg - peak.mass_mg,
    }
    return facts


def build_context(peak: PeakResult) -> dict[str, str]:
    """Non-numeric findings a report may refer to."""
    return {
        "pool_start_reason": peak.start_reason,
        "pool_end_reason": peak.end_reason,
    }


def render_plain(facts: dict[str, float], context: dict[str, str]) -> str:
    """A report with no model involved: the fallback, and the baseline to beat."""
    lines = [
        "# Protein A elution run report",
        "",
        "## Result",
        "",
        f"- Recovered mass: {facts['recovered_mass_mg']:.3f} mg",
        f"- Step yield: {facts['step_yield_pct']:.1f} % of the {facts['load_mg']:.2f} mg load",
        f"- Peak area: {facts['peak_area_mau_ml']:.1f} mAU*mL",
        "",
        "## Pool",
        "",
        f"- Window: {facts['pool_start_ml']:.2f} to {facts['pool_end_ml']:.2f} mL "
        f"({facts['pool_width_ml']:.2f} mL wide)",
        f"- Opened on {context['pool_start_reason']}, closed on {context['pool_end_reason']}",
        f"- Apex: {facts['apex_ml']:.2f} mL at {facts['apex_height_mau']:.1f} mAU",
        "",
        "## Baseline",
        "",
        f"- Level: {facts['baseline_mau']:.2f} mAU",
        f"- Slope: {facts['baseline_slope_mau_per_ml']:.3f} mAU/mL",
        f"- Noise: {facts['baseline_noise_mau']:.3f} mAU",
        "",
        "## Check against the simulated truth",
        "",
        f"- True mass in peak: {facts['true_mass_mg']:.2f} mg",
        f"- Error: {facts['recovery_error_pct']:+.2f} %",
    ]
    return "\n".join(lines)
