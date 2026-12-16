# Week 2 Conformal Fix: DrivAerML

Date: 2026-12-14. Status: measured on tabular data only. No CFD was run.
Protocol pre-registered in `week2_conformal.py` docstring before results:
same HGB surrogate per split, calibration train/val only, six arms, absurd
width = mean half-width > 0.025 Cd, Day-30 gate = low_drag AND
rear_separation coverage >= 80% at nominal 90% without absurd width.

## Headline: gate FAILS on every arm

Best arm F (normalized conformal x distance scaling) lifts low_drag
coverage 23.7% -> 49.5% at mean half-width 0.0142, and rear_separation
holds 83.5%. That is real progress and nowhere near the 80% gate.
No arm passes. This is reported as a fail, not redefined away.

## Coverage / mean half-width by arm

| Split | A baseline | B normalized | C localized | D distance | E Mahalanobis | F combined |
|---|---|---|---|---|---|---|
| full | 90.0% / .0124 | 98.0% / .0132 | 90.0% / .0124 | 90.0% / .0126 | 92.0% / .0127 | 98.0% / .0135 |
| geometry | 69.1% / .0097 | 71.1% / .0099 | 66.0% / .0089 | 77.3% / .0107 | 78.4% / .0113 | 75.3% / .0110 |
| high_drag | 20.6% / .0096 | 18.6% / .0094 | 20.6% / .0096 | 21.6% / .0105 | 21.6% / .0110 | 23.7% / .0102 |
| low_drag | 23.7% / .0094 | 41.2% / .0130 | 22.7% / .0094 | 28.9% / .0102 | 26.8% / .0104 | 49.5% / .0142 |
| rear_separation | 91.8% / .0099 | 81.4% / .0086 | 91.8% / .0095 | 92.8% / .0105 | 94.8% / .0108 | 83.5% / .0091 |

Veto (d5 > train LOO 95th pct, or half-width > 0.025) rejects 25.8% of
low_drag, 32.0% of high_drag, 22.7% of rear_separation, 2.0% of full.
Coverage on accepted subset barely moves (low_drag arm F: 46.5%):
the veto flags distance, but the failure is bias, not distance.

## Diagnosis: bias dominates, widening cannot fix centring

low_drag test bias is +0.0145 Cd (model overpredicts every low-drag car;
it never saw the regime), high_drag bias -0.0163. Symmetric intervals
centred on a biased prediction need half-width ~0.020 for 80% low_drag
coverage (post-hoc oracle diagnostic, not a method). Calibration data
sits on the training side of each split, so no val-only signal justifies
2.1x widening: distance factors average only ~1.09x on low_drag test.
Localized conformal (C) does nothing OOD because val neighbours carry
in-distribution residuals. Normalized conformal (B) helps most because
the residual model partially senses regime difficulty.

Exploratory only (post-hoc, not gate-eligible): model-zoo disagreement
as sigma gives low_drag 43.3%, high_drag 58.8%, geometry 83.5%,
rear_separation 97.9%. Better signal, still not 80% on drag extremes.
Hypothesis for Week 3 pre-registration, not a claim.

## Trust-region optimiser: second-order hacking observed

| Model | Mode | Claimed | U90 | Half-width | d5 | Veto | kNN proxy | Gap |
|---|---|---|---|---|---|---|---|---|
| HGB | naive | 0.2371 | 0.2562 | 0.0191 | 3.31 | no | 0.2589 | +0.0218 |
| HGB | trust U90 | 0.2386 | 0.2423 | 0.0036 | 3.32 | no | 0.2670 | +0.0284 |
| poly2 | naive | 0.2152 | 0.2274 | 0.0122 | 4.64 | YES | 0.2647 | +0.0495 |
| poly2 | trust U90 | 0.2197 | 0.2245 | 0.0048 | 3.73 | no | 0.2590 | +0.0393 |

Minimising U90 makes the optimiser hunt low-sigma blind spots: half-width
collapses to 0.0036-0.0048 at the optimum, veto is evaded, proxy gap
stays +0.028 to +0.039. Exactly the second-order reward hacking the
harsh analysis predicted. A learned sigma(x) inside the objective is
attackable; the trust region needs a non-learned floor: deterministic
distance penalty, minimum half-width floor, and solver verification of
boundary candidates. Novel-design truth UNVERIFIED, proxy only.

## What Week 3 must do (pre-register before running)

1. Half-width floor + deterministic distance term inside U90 that the
   optimiser cannot shrink by finding sigma blind spots.
2. Disagreement sigma (exploratory signal above) pre-registered as an arm.
3. One-sided upper-bound coverage reported separately: for optimisation,
   low_drag overprediction is conservative, high_drag underprediction is
   the dangerous direction. Symmetric gate stays as the honest headline.
4. Active verification: a handful of solver labels inside the shifted
   regime is the only principled cure for regime bias. Without labels,
   80% coverage on drag-extreme splits is not reachable at sane width
   with val-only calibration. That is a finding, not an excuse.

## Kill-gate read

Day-30 gate: FAIL at Week 2 checkpoint (low_drag best 49.5% vs 80%
required; rear_separation passes on arms A/C/D/E, 83.5% on F).
Gate deadline is Day 30, not today; but the mechanism that could pass
it is active labels plus disagreement/floor terms, not more widening
tricks. If Week 3-4 cannot move low_drag materially, the Day-30 kill
criteria from the harsh analysis apply.
