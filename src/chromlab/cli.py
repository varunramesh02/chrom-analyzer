"""Command line entry point: simulate a run, analyze it, write outputs.

    python -m chromlab.cli --load-mg 12.5 --true-mass-mg 10.0
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .analyze import integrate_peak, step_yield
from .plot import plot_run
from .simulate import RunSpec, simulate_run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analyze a simulated Protein A elution run.")
    p.add_argument("--load-mg", type=float, default=12.5, help="protein mass loaded on the column")
    p.add_argument("--true-mass-mg", type=float, default=10.0, help="simulated mass in the peak")
    p.add_argument("--noise-mau", type=float, default=0.0, help="detector noise (std dev, mAU)")
    p.add_argument("--drift", type=float, default=0.0, help="baseline drift in mAU per mL")
    p.add_argument(
        "--threshold-fraction",
        type=float,
        default=0.05,
        help="peak start/end as a fraction of apex height",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=Path, default=Path("output"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    spec = RunSpec(
        true_mass_mg=args.true_mass_mg,
        noise_mau=args.noise_mau,
        baseline_drift_mau_per_ml=args.drift,
        seed=args.seed,
    )
    run = simulate_run(spec)

    peak = integrate_peak(
        run.volume_ml,
        run.uv_mau,
        extinction_coefficient=spec.extinction_coefficient,
        path_length_cm=spec.path_length_cm,
        baseline_window_ml=(0.0, 5.0),
        threshold_fraction=args.threshold_fraction,
    )
    yield_pct = step_yield(peak.mass_mg, args.load_mg)
    recovery_error = 100.0 * (peak.mass_mg - run.true_mass_mg) / run.true_mass_mg

    args.outdir.mkdir(parents=True, exist_ok=True)
    png = plot_run(run, peak, args.outdir / "chromatogram.png")

    csv_path = args.outdir / "run_trace.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["volume_ml", "uv_mau", "conductivity_ms_cm", "ph"])
        for row in zip(run.volume_ml, run.uv_mau, run.conductivity, run.ph):
            writer.writerow([f"{row[0]:.3f}", f"{row[1]:.4f}", f"{row[2]:.2f}", f"{row[3]:.2f}"])

    print("Simulated Protein A elution")
    print(f"  load on column        {args.load_mg:.2f} mg")
    print(f"  true mass in peak     {run.true_mass_mg:.2f} mg")
    print("  --- measured ---")
    print(f"  baseline              {peak.baseline_mau:.2f} mAU (noise {peak.baseline_noise_mau:.3f})")
    print(f"  pool window           {peak.start_ml:.2f} - {peak.end_ml:.2f} mL ({peak.width_ml:.2f} mL)")
    print(f"  apex                  {peak.apex_ml:.2f} mL at {peak.apex_height_mau:.1f} mAU")
    print(f"  peak area             {peak.area_mau_ml:.1f} mAU*mL")
    print(f"  recovered mass        {peak.mass_mg:.3f} mg")
    print(f"  step yield            {yield_pct:.1f} %")
    print(f"  error vs true mass    {recovery_error:+.2f} %")
    print(f"  wrote                 {png}")
    print(f"  wrote                 {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
