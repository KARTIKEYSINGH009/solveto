# Week 4 Simulated Active-Label Test: DrivAerML

Date: 2026-12-14. Status: SIMULATION, not CFD. Purchased labels are
existing held-out DrivAerML CFD labels used as solver stand-ins; no
new CFD was run. Protocol pre-registered in
`week4_active_labels.py` docstring before results.

## Headline: coverage gate PASSES with 15-20 active labels; optimiser still hallucinates

Primary arm (combined = retrain on train+purchased, recalibrate on
val+purchased), active selection, low_drag untouched eval (n=48):
budget 15 coverage **89.6%** at mean half-width 0.0113, budget 20
**93.8%** at 0.0109. Random control same arm/budget: 81.3% / 83.3%.
Active beats random by +8.3pp / +10.4pp, clearing the pre-declared
success rule (>=80%, sane width, beats random by >=5pp, <=20 labels).
Baseline arm C on the same eval subset: 64.6% / 0.0163. Active
labels do not merely widen intervals, they narrow them while fixing
coverage: regime information, not fiat widening.

But the optimiser verdict is still FAIL (below). Coverage of known
regime designs is fixed by labels; free inverse search still finds
in-manifold blind spots no purchased label covered.

## Leakage control

Each split test set deterministically halved before any selection
(seed 42 permutation of sorted run ids): pool/eval = full 25/25,
geometry 49/48, high_drag 49/48, low_drag 49/48,
rear_separation 49/48. Eval labels never used for selection,
calibration, bias correction, or retraining. Budgets nested
5/10/15/20. Active selection: top-k pool by frozen initial hw_C.
Random control: seed 123 nested permutation, same budgets.

## Primary arm coverage / half-width, active vs random

| Split | Sel | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| low_drag | active | 68.8/.0129 | 81.3/.0114 | **89.6/.0113** | **93.8/.0109** |
| low_drag | random | 77.1/.0130 | 83.3/.0123 | 81.3/.0115 | 83.3/.0116 |
| high_drag | active | 91.7/.0146 | 93.8/.0138 | 93.8/.0133 | 91.7/.0125 |
| high_drag | random | 68.8/.0144 | 87.5/.0141 | 89.6/.0136 | 83.3/.0128 |
| geometry | active | 97.9/.0153 | 97.9/.0145 | 97.9/.0129 | 97.9/.0132 |
| geometry | random | 95.8/.0160 | 95.8/.0162 | 93.8/.0142 | 93.8/.0142 |
| rear_separation | active | 100/.0135 | 100/.0134 | 100/.0134 | 97.9/.0137 |
| rear_separation | random | 97.9/.0139 | 100/.0138 | 97.9/.0141 | 97.9/.0147 |
| full | active | 96.0/.0139 | 92.0/.0123 | 92.0/.0124 | 92.0/.0127 |
| full | random | 92.0/.0125 | 96.0/.0132 | 88.0/.0118 | 88.0/.0127 |

Small budgets: active selection is WORSE than random at 5-10 labels
on low_drag (-8.3pp, -2.1pp). Uncertainty-selected labels are a
biased sample; they pay off only once retraining has enough of them
(>=15). Any label at all helps vs baseline 64.6%: even random 20
reaches 83.3%. The active premium over random is real at 15-20 but
modest; most of the gain is "labels in regime", not selection genius.

## Secondary arms, low_drag active (coverage / half-width)

| Budget | baseline | centre | recal | centre_recal | retrain | combined |
|---|---|---|---|---|---|---|
| 5 | 64.6/.0163 | 85.4/.0163 | 75.0/.0177 | 100/.0604 | 79.2/.0136 | 68.8/.0129 |
| 10 | 64.6/.0163 | 87.5/.0163 | 79.2/.0185 | 100/.0593 | 81.3/.0117 | 81.3/.0114 |
| 15 | 64.6/.0163 | 81.3/.0163 | 85.4/.0187 | 100/.0602 | 91.7/.0118 | 89.6/.0113 |
| 20 | 64.6/.0163 | 87.5/.0163 | 89.6/.0201 | 100/.0568 | 93.8/.0111 | 93.8/.0109 |

- Centre correction alone is strong on low_drag (85-88% from 5
  labels) because bias is the disease. But it is dangerous with
  active-selected labels elsewhere: geometry centre collapses to
  41.7-70.8%, high_drag 52.1-79.2%, because uncertainty-selected
  points give a biased bias estimate. Random-selected centre is far
  safer (geometry 89.6-95.8%, high_drag 83.3-95.8%, low_drag up to
  100% at 20). Lesson: bias correction wants representative labels,
  retraining wants boundary labels. Do not mix the two jobs.
- centre_recal is a broken arm as defined: shifting val residuals by
  regime bias inflates the pooled quantile, half-width 0.045-0.093,
  absurd. Reported, not hidden. Recalibration must use regime
  residuals only, or centre-correct only regime points.
- Retrain alone nearly matches combined (93.8% at 20, same width):
  combined's in-sample purchased residuals add little. Clean read
  is retrain; combined remains primary only because pre-declared.

## Optimiser after active loop: still hallucinates

Full-train models + 20 low_drag pool labels, minimise U90_C, kNN
proxy excluding purchased designs. Novel truth UNVERIFIED.

| Model | Labels | Claimed | Half-width | Veto | Proxy | Gap |
|---|---|---|---|---|---|---|
| HGB | none | 0.2372 | .0124 | no | 0.2654 | +0.0282 |
| HGB | active20 | 0.2375 | .0125 | no | 0.2716 | +0.0340 |
| HGB | random20 | 0.2373 | .0123 | no | 0.2716 | +0.0343 |
| poly2 | none | 0.2202 | .0174 | no | 0.2615 | +0.0413 |
| poly2 | active20 | 0.2213 | .0156 | no | 0.2635 | +0.0423 |
| poly2 | random20 | 0.2181 | .0200 | no | 0.2680 | +0.0499 |

Active labels do not shrink the optimiser gap; poly2 still claims
below best true Cd 0.2370 unflagged. Why: purchased labels cover
existing regime designs, optimiser searches continuous empty space
between them. Coverage on-manifold and safety off-manifold are
different problems. The routing answer stands: candidates the
interval cannot certify go to solver, and the optimiser's own
optimum must be a purchased/verified point or flagged, never
emitted on surrogate say-so. That verify-or-reject loop, with the
optimiser proposing and solver disposing, is the product claim;
"trust region makes free search safe" is dead and should be dropped
from pitch language.

## Verdict

Pre-declared success: PASS at 15 and 20 active labels on coverage.
Kill criteria: NOT triggered; do not pivot to benchmark-only.
Trust-region claim survives in narrowed form: conformal +
active solver labels fix regime coverage at sane width (89.6-93.8%
low_drag, width ~0.011, beats random), while free inverse
optimisation remains unsafe without solver verification of the
final candidate. Next: Week 5 verify-or-reject loop simulation
(optimiser proposes, budget buys solver label at optimum, iterate),
representative-label centre correction as separate channel, and
real OpenFOAM spot-check plan. Simulation caveat throughout:
pool labels are real CFD of existing designs; a live loop buys CFD
of optimiser-chosen designs, which may behave worse.
