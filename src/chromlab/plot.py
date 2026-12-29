"""Plot a run with the integrated peak marked."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to file; no display needed
import matplotlib.pyplot as plt  # noqa: E402

from .analyze import PeakResult  # noqa: E402
from .simulate import Run  # noqa: E402


def plot_run(run: Run, peak: PeakResult, path: str | Path, dpi: int = 150) -> Path:
    """Write a chromatogram showing UV, conductivity, pH and the collected pool."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(run.volume_ml, run.uv_mau, color="#1f4e79", lw=1.4, label="UV 280 nm")
    baseline_trace = peak.baseline_mau + peak.baseline_slope_mau_per_ml * run.volume_ml
    ax.plot(run.volume_ml, baseline_trace, color="#999999", lw=0.9, ls=":", label="baseline")

    inside = (run.volume_ml >= peak.start_ml) & (run.volume_ml <= peak.end_ml)
    ax.fill_between(
        run.volume_ml[inside],
        baseline_trace[inside],
        run.uv_mau[inside],
        color="#1f4e79",
        alpha=0.18,
        label=f"pool {peak.start_ml:.2f}-{peak.end_ml:.2f} mL",
    )
    ax.axvline(peak.apex_ml, color="#b23a48", lw=0.9, ls="--", label=f"apex {peak.apex_ml:.2f} mL")

    ax.set_xlabel("Volume (mL)")
    ax.set_ylabel("UV 280 nm (mAU)")
    ax.set_title(
        f"Simulated Protein A elution - {peak.mass_mg:.2f} mg recovered "
        f"(true {run.true_mass_mg:.2f} mg)"
    )

    cond_ax = ax.twinx()
    cond_ax.plot(run.volume_ml, run.conductivity, color="#2e8b57", lw=1.0, alpha=0.7)
    cond_ax.plot(run.volume_ml, run.ph, color="#d98e04", lw=1.0, alpha=0.7)
    cond_ax.set_ylabel("Conductivity (mS/cm) / pH")

    handles, labels = ax.get_legend_handles_labels()
    handles += [
        plt.Line2D([], [], color="#2e8b57", lw=1.0),
        plt.Line2D([], [], color="#d98e04", lw=1.0),
    ]
    labels += ["conductivity", "pH"]
    ax.legend(handles, labels, loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
