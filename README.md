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

## Awkward traces

Real runs are not clean. Each of these is handled explicitly, and tested.

| Problem | How it is handled | Flag |
|---|---|---|
| Detector noise | Noise averages out over the window; measured as unbiased (mean error under 0.5% across 30 seeds) | — |
| Drifting baseline | Fit a line through windows either side of the peak instead of a flat mean | `--baseline-mode linear` |
| Aggregate shoulder | Close the pool at the valley before the next peak, not through it | `--valley` |
| Missing samples | Refuse by default; bridge short gaps on request; refuse gaps wider than `max_gap_ml` | `--on-missing interpolate` |

A flat baseline under a 2 mAU/mL drift over-reads by more than 5%, which is
why the linear mode exists; that failure is itself a test, so the limitation
cannot quietly disappear.

The hardest case — noise, drift and a shoulder at once:

```bash
python -m chromlab.cli --threshold-fraction 0.01 --noise-mau 2 --drift 2 \
  --baseline-mode linear --shoulder-mg 3 --valley --seed 11
```

```
  baseline              4.07 mAU (noise 2.015)
  pool window           9.61 - 14.89 mL (5.28 mL; opened on threshold, closed on valley)
  recovered mass        10.118 mg
  step yield            80.9 %
  error vs true mass    +1.18 %
```

Each bound records *why* it was placed there (`threshold`, `valley` or
`edge`), so a pool that closed early is visible in the result rather than
having to be inferred from the number.

## The report agent

An agent drafts the run report by calling the analysis as tools. It chooses
the collection threshold and baseline mode, may re-analyse to compare them,
and writes the prose — but it never produces a number.

```bash
python -m chromlab.cli --threshold-fraction 0.01 --report
```

**Every number in the draft is checked before anyone reads it.** `verify.py`
extracts each numeric token and matches it against the facts the analysis
produced, at the precision it was written to. An invented figure, or a 79.7%
step yield quietly reported as 82%, fails the check: the agent is told which
numbers were unsupported and given one chance to correct the report. If it
does not, nothing is returned — better no report than a confident wrong one.

Tool errors go back to the agent rather than to the caller, so a bad argument
is something it can recover from.

Credentials: `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`

Without credentials, or with `--no-agent`, the same report is rendered from a
fixed template by `report.py` — so the tool works, and is tested, with no API
access at all.

## Tests

69 tests, run on Python 3.11, 3.12 and 3.13 by GitHub Actions on every push.

Stage 1 (18): a hand-checkable integration (2800 mAU·mL → 10.00 mg),
linearity from 1 mg to 250 mg, baseline offset rejection, peak-bound sanity,
the threshold/recovery trade-off, input validation.

Stage 2 (28): noise across ten seeds and a bias check over thirty, drift at
four levels, the flat-baseline failure, valley cuts with and without noise,
the no-op case for a clean peak, missing values raised and interpolated, an
over-wide gap refused, and an end-to-end yield check on a run with all three
problems at once.

Stage 3 (23): the number check (real figures, rounded figures, an invented
one, a quietly wrong one, invented precision, method constants), and the agent
loop driven by a scripted stand-in client — tool dispatch, tool errors
returned to the agent, the correction turn, the refusal to return an
unverifiable report, and the turn limit. The agent tests need no credentials
and no network, so CI covers them on every push.

## Status

Stages 1-3 of 4 done: core analysis, the awkward cases and CI, then the
report agent and its verification gate. Next: a short write-up and demo.

Known limitations: one main peak is reported, not a full multi-peak table; the
plot puts conductivity and pH on one axis, which is cramped; no real
instrument file formats are read yet.
