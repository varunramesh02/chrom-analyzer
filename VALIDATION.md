# Validation log

What the AI coding agent produced, what was wrong with it, and how it was
caught. Kept because "the agent wrote it and it ran" is not evidence that
code is correct.

## 1. Peak apex shifted 2.4 mL upstream (simulator)

**Found by:** `test_peak_bounds_bracket_the_apex` — the peak was asked for at
12.0 mL and the analyzer found it at 10.08 mL. Five other tests failed with it.

**Cause:** the agent built the tailed peak with
`np.convolve(gauss, kernel, mode="same")`. `mode="same"` centres the output on
the kernel, so an 8τ-long exponential kernel dragged the whole peak upstream by
roughly half its length — 2.4 mL at the default settings.

**Why it mattered:** a tailing process must only push material *later*. Material
appearing before it was injected is physically impossible, and the error was
large enough to move the peak into the wash phase.

**Fix:** `np.convolve(..., mode="full")[: x.size]`, which is causal. Comment
added at the call site so the next person does not "simplify" it back.

**Lesson:** the bug was invisible in the printed mass, which was still roughly
right. It only surfaced because a test asserted *where* the peak was, not just
how big it was.

## 2. A wrong test expectation, not a wrong result

**Found by:** `test_mass_is_linear_over_the_range` failing at every mass, each
one about 1.8% low.

**Cause:** the test, also agent-written, asserted recovery within 1% while
collecting to 5% of apex height. Integrating a tailing peak from a 5% cut
genuinely misses about 1.8% of its area.

**Why it mattered:** the tempting fix is to loosen the tolerance until the test
passes, which deletes the information. The real finding is that the collection
threshold sets the recovery, and by how much.

**Fix:** measured the loss at four thresholds, recorded it in
`test_threshold_sets_how_much_tail_is_lost` and in the README table. The tests
now pin the trade-off rather than hiding it.

**Lesson:** when a test fails, decide which side is wrong before changing
either. An agent will happily adjust the assertion.

## Checks applied to all agent-written code here

- Every reported number traces to a function in `analyze.py`; no number is
  produced by a language model.
- One result is checkable by hand: 2800 mAU·mL at ε = 1.4 mL/(mg·cm) and a
  0.2 cm path is exactly 10 mg (`test_hand_calculation`).
- The analyzer is tested against simulated data whose true mass is known.
- Invalid inputs raise rather than return a plausible-looking number
  (zero load mass, empty baseline window, threshold outside 0–1).
