"""Command line entry point: simulate a run, analyze it, write outputs.

    python -m chromlab.cli --load-mg 12.5 --true-mass-mg 10.0
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .agent import draft_report, report_without_model
from .analyze import integrate_peak, step_yield
from .plot import plot_run
from .simulate import PeakSpec, RunSpec, simulate_run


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
    p.add_argument(
        "--baseline-mode",
        choices=("flat", "linear"),
        default="flat",
        help="linear fits a sloping baseline and needs windows either side of the peak",
    )
    p.add_argument(
        "--valley",
        action="store_true",
        help="close the pool at the dip before a neighbouring peak",
    )
    p.add_argument(
        "--shoulder-mg",
        type=float,
        default=0.0,
        help="simulate an aggregate shoulder of this mass after the main peak",
    )
    p.add_argument("--shoulder-centre-ml", type=float, default=15.5)
    p.add_argument(
        "--on-missing",
        choices=("raise", "interpolate"),
        default="raise",
        help="what to do about gaps in the UV trace",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--report",
        action="store_true",
        help="write a run report; uses the agent when credentials are available",
    )
    p.add_argument(
        "--no-agent",
        action="store_true",
        help="with --report, always use the fixed template instead of the agent",
    )
    p.add_argument("--outdir", type=Path, default=Path("output"))
    return p


def write_report(args, run) -> Path:
    """Write the run report, preferring the agent when it can be reached."""
    path = args.outdir / "report.md"
    analysis = {
        "threshold_fraction": args.threshold_fraction,
        "baseline_mode": args.baseline_mode,
        "stop_at_valley": args.valley,
    }

    if args.no_agent:
        path.write_text(report_without_model(run, args.load_mg, **analysis))
        print(f"  wrote                 {path} (template; agent not used)")
        return path

    try:
        import anthropic
    except ImportError:
        path.write_text(report_without_model(run, args.load_mg, **analysis))
        print(f"  wrote                 {path} (template; anthropic SDK not installed)")
        return path

    try:
        text, session = draft_report(anthropic.Anthropic(), run, args.load_mg)
    except Exception as exc:
        path.write_text(report_without_model(run, args.load_mg, **analysis))
        print(f"  wrote                 {path} (template; agent unavailable: "
              f"{type(exc).__name__}: {exc})")
        return path

    path.write_text(text)
    print(f"  wrote                 {path} (agent; tools used: {', '.join(session.calls)})")
    return path


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    extra_peaks = (
        [PeakSpec(mass_mg=args.shoulder_mg, centre_ml=args.shoulder_centre_ml)]
        if args.shoulder_mg > 0
        else []
    )
    spec = RunSpec(
        true_mass_mg=args.true_mass_mg,
        noise_mau=args.noise_mau,
        baseline_drift_mau_per_ml=args.drift,
        extra_peaks=extra_peaks,
        seed=args.seed,
    )
    run = simulate_run(spec)

    peak = integrate_peak(
        run.volume_ml,
        run.uv_mau,
        extinction_coefficient=spec.extinction_coefficient,
        path_length_cm=spec.path_length_cm,
        baseline_window_ml=(
            [(0.0, 5.0), (20.0, 25.0)] if args.baseline_mode == "linear" else (0.0, 5.0)
        ),
        threshold_fraction=args.threshold_fraction,
        baseline_mode=args.baseline_mode,
        stop_at_valley=args.valley,
        on_missing=args.on_missing,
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
    print(
        f"  pool window           {peak.start_ml:.2f} - {peak.end_ml:.2f} mL "
        f"({peak.width_ml:.2f} mL; opened on {peak.start_reason}, closed on {peak.end_reason})"
    )
    print(f"  apex                  {peak.apex_ml:.2f} mL at {peak.apex_height_mau:.1f} mAU")
    print(f"  peak area             {peak.area_mau_ml:.1f} mAU*mL")
    print(f"  recovered mass        {peak.mass_mg:.3f} mg")
    print(f"  step yield            {yield_pct:.1f} %")
    print(f"  error vs true mass    {recovery_error:+.2f} %")
    if peak.n_missing:
        print(f"  missing samples       {peak.n_missing} (filled by interpolation)")
    print(f"  wrote                 {png}")
    print(f"  wrote                 {csv_path}")
    if args.report:
        write_report(args, run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
