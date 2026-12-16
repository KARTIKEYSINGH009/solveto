# Week 3 Disagreement + Floor + Distance Penalty: DrivAerML

Date: 2026-12-14. Status: measured on tabular data only. No CFD was run.
Protocol pre-registered in `week3_disagreement_floor.py` docstring before
results: arms A disagreement sigma, B + non-learned floor, C + deterministic
distance penalty inside U90, D one-sided upper bound. Calibration train/val
only, all arms reported. Arm A hypothesis came from Week 2 exploratory
analysis, acknowledged in the protocol; Week 3 is confirmation with frozen
constants, not blind discovery.

## Headline: material progress on coverage, gate still FAILS, optimiser still hallucinates

Arm C lifts low_drag coverage 49.5% (Week 2 best) -> **62.9%** at mean
half-width 0.0162, clearing the pre-declared material-progress bar
(>= 59.5% at sane width). It is still 17 points short of the 80% Day-30
gate. High_drag improves to 76.3%, geometry to 91.8%, rear_separation
holds 97.9%. The trust optimiser, however, still finds blind spots:
proxy gaps +0.027 (HGB) and +0.042 (poly2), poly2 claimed 0.2209 is
below the best true Cd in the dataset (0.2370) and unflagged. Floor
stopped half-width collapse; it did not stop hallucination.

## Coverage / mean half-width by arm (nominal 90%)

| Split | A disagreement | B +floor | C +distance | D one-sided upper |
|---|---|---|---|---|
| full | 88.0% / .0096 | 92.0% / .0128 | 92.0% / .0131 | 92.0% / .0128 |
| geometry | 83.5% / .0128 | 87.6% / .0135 | 91.8% / .0153 | 84.5% / .0115 |
| high_drag | 60.8% / .0169 | 61.9% / .0171 | 76.3% / .0187 | 28.9% / .0138 |
| low_drag | 42.3% / .0145 | 45.4% / .0147 | 62.9% / .0162 | 100.0% / .0117 |
| rear_separation | 97.9% / .0128 | 97.9% / .0133 | 97.9% / .0143 | 99.0% / .0133 |

Reading, arm by arm:

- **A disagreement alone is worse than Week 2 arm F on low_drag**
  (42.3% vs 49.5%): zoo disagreement senses regime difficulty but the
  normalized quantile calibrated on training-side val is too small.
  It is much better on high_drag (60.8% vs 23.7%) and geometry (83.5%).
- **B floor adds little coverage** (+3.1pp low_drag). Its job is
  optimiser-proofing, not coverage. Floor = baseline val q90 per split
  (0.0094 low_drag, 0.0124 full), constant, non-learned.
- **C distance penalty is the coverage engine**: +17.5pp low_drag,
  +14.4pp high_drag, +4.2pp geometry over B, at width still sane
  (<= 0.0187). Deterministic widening where designs leave the manifold
  works for coverage. Accepted-subset coverage on low_drag is 54.2%:
  part of C's gain sits in vetoed territory, stated plainly.
- **D one-sided upper bound exposes direction, and must not be read as
  a gate pass.** Low_drag upper coverage is 100% because the model
  overpredicts every low-drag car (bias +0.0145): conservative for
  optimisation. High_drag upper coverage is 28.9% because the model
  underpredicts (bias -0.0163): the dangerous direction, unprotected.
  The script's symmetric gate flag for D is an artefact of applying a
  two-sided gate to a one-sided arm; D is not gate-eligible. Symmetric
  headline stays arm C: gate FAILS (62.9% < 80%).

## Trust optimiser: floor works, penalty evaded, hallucination persists

| Model | Mode | Claimed | U90_C | Half-width | Floor | Penalty | d5 | Veto | kNN proxy | Gap |
|---|---|---|---|---|---|---|---|---|---|---|
| HGB | naive | 0.2371 | 0.2527 | 0.0156 | 0.0124 | 0.0000 | 3.31 | no | 0.2589 | +0.0218 |
| HGB | trust C | 0.2373 | 0.2497 | 0.0124 | 0.0124 | 0.0000 | 3.42 | no | 0.2646 | +0.0273 |
| poly2 | naive | 0.2152 | 0.2443 | 0.0290 | 0.0068 | 0.0054 | 4.64 | YES | 0.2647 | +0.0495 |
| poly2 | trust C | 0.2209 | 0.2378 | 0.0169 | 0.0068 | 0.0000 | 3.52 | no | 0.2625 | +0.0416 |

Pre-declared optimiser success criteria: **FAIL.** HGB gap shrinks only
marginally vs Week 2 trust (+0.0273 vs +0.0284); poly2 gap grows
(+0.0416 vs +0.0393). Half-width no longer collapses below floor
(Week 2: 0.0036-0.0048; Week 3 HGB sits exactly at floor 0.0124),
so the floor mechanism works as designed. But the distance penalty is
zero at both trust optima: d5 3.42-3.52 sits below the median val d5
(3.56), so the optimiser finds blind spots *inside* the nominal
manifold, where no distance term fires. Poly2 claimed 0.2209 remains
below every real CFD result and unflagged. Proxy is outside the
interval in all four rows. Novel-design truth UNVERIFIED, proxy only.

## Diagnosis: bias vs variance

Variance-side fixes (disagreement, floor, distance widening) have now
been tried in combination and buy low_drag 23.7% -> 62.9%. The remaining
failure is bias: low_drag centre is wrong by +0.0145, high_drag by
-0.0163, and no val-only signal can know the sign or size of regime
bias it has never seen. Week 2 oracle diagnostic: ~0.020 half-width
needed for 80% low_drag coverage at current centring, vs arm C 0.0162.
Widening further by fiat would pass coverage by making intervals
useless for optimisation (width approaching the drag effect itself).

What active labels would change, specifically: a handful of solver
labels inside the shifted regime (a) reveal bias sign/size, enabling
centre correction instead of symmetric widening; (b) recalibrate the
conformal quantile on-regime, so width is earned, not guessed;
(c) give the optimiser verified boundary points, converting veto
evasion into a routing decision (verify or reject). Without labels,
the remaining 17 points to the gate are not reachable honestly.

## Kill-gate read

Day-30 gate: still FAIL on symmetric arms (best low_drag 62.9% vs 80%
required; rear_separation passes). Material progress criterion: PASS
on arm C. Optimiser criterion: FAIL. Kill criteria are approaching
but not triggered: coverage mechanism is moving (+13.4pp over Week 2
best in one week), yet two independent failure modes remain (regime
bias, in-manifold blind spots). Week 4 must test active-label
simulation (held-out regime labels as solver stand-ins, clearly
labelled simulation, not CFD) and a penalty reference tighter than
median val d5, pre-registered. If low_drag cannot reach ~80% with
simulated active labels at sane width, Day-30 kill criteria apply:
pivot to benchmark/expose product, drop trust-region claim.
