# chromlab — Protein A chromatography run analyzer

Finds the elution peak in a chromatography trace, integrates it, and reports
protein mass and step yield. Runs on simulated data, so every result can be
checked against a known answer.

Built with an AI coding agent (Claude Code). Every calculation is ordinary
Python; the agent wrote code, not numbers. See [VALIDATION.md](VALIDATION.md)
for what the agent got wrong and how it was caught.

## Quick start

```bash
pip install -e ".[dev]"
```

```bash
python -m chromlab.cli --load-mg 12.5 --true-mass-mg 10.0 --threshold-fraction 0.01
```

```bash
pytest
```

A run prints a summary and writes `output/chromatogram.png` and
`output/run_trace.csv`:

```
Simulated Protein A elution
  load on column        12.50 mg
  true mass in peak     10.00 mg
  --- measured ---
  baseline              4.00 mAU (noise 0.000)
  pool window           9.56 - 16.29 mL (6.73 mL)
  apex                  12.47 mL at 1078.0 mAU
  peak area             2791.0 mAU*mL
  recovered mass        9.968 mg
  step yield            79.7 %
  error vs true mass    -0.32 %
```

## How it works

| Step | Where | What happens |
|---|---|---|
| Simulate | `simulate.py` | UV peak as an exponentially modified Gaussian, scaled so its area matches a chosen true mass; plus baseline, optional drift and noise, and conductivity/pH traces |
| Baseline | `analyze.py` | Mean of a signal-free window, chosen from the method and not from the data |
| Peak bounds | `analyze.py` | Apex, then walk outwards to where the trace falls below a set fraction of apex height |
| Mass | `analyze.py` | Beer-Lambert: `mass_mg = area_mAU·mL / 1000 / (ε × path_cm)` |
| Yield | `analyze.py` | Recovered mass ÷ load mass |

## Why simulated data

The point of the tool is to show the analysis is correct, which needs a known
answer to compare against. Simulation provides one. No real process data from
any employer is used here.

## What the collection threshold costs you

A tailing peak keeps eluting below the collection cut, so a higher cut loses
mass. Measured on the default peak shape:

| Cut (% of apex height) | Pool width | Recovered | Loss |
|---|---|---|---|
| 10% | 4.50 mL | 9.617 mg | −3.8% |
| 5% | 5.22 mL | 9.820 mg | −1.8% |
| 2% | 6.10 mL | 9.932 mg | −0.7% |
| 1% | 6.73 mL | 9.968 mg | −0.3% |

This is physics, not a defect: collecting a wider pool recovers more mass but
dilutes it and risks carrying over impurities. The tests pin these numbers, so
a change in the integration code that alters them fails loudly.

## Tests

18 tests covering a hand-checkable integration (2800 mAU·mL → 10.00 mg),
linearity from 1 mg to 250 mg, baseline offset rejection, peak-bound sanity,
the threshold/recovery trade-off, and input validation.

## Status

Stage 1 of 4: core analysis. Next: hard cases (noise, drift, overlapping
peaks, missing values) and continuous integration, then an agent that drafts
the run report by calling these functions as tools.

Known limitations: single peak only; the plot puts conductivity and pH on one
axis, which is cramped; no real instrument file formats are read yet.
