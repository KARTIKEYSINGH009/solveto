# Week 5 Verify-or-Reject Routing: DrivAerML

Date: 2026-12-14. Status: SIMULATION, not CFD. Simulated solver =
kNN held-out proxy (optimiser candidates) / held-out labels (real
designs). Protocol pre-registered in `week5_routing.py` docstring,
threshold formulas frozen in `routing.py`, fitted train/val only.
No threshold was moved after seeing outcomes. One certificate JSON
per candidate (160 optimiser + 438 held-out real) in
`results/week5_results.json`.

## Headline: routing FAILS its pre-declared pass criteria

P1 catch >= 90%: **FAIL, 70.0%** (112/160 hallucinations flagged).
P2 false-reject good <= 5%: **FAIL, 10.6%** (15/142).
P3 shortlist budget <= 2 calls/delivered: pass on paper, 0.0, and
the pass is hollow (below). Overall: **FAIL**.

Routing works perfectly on the loud hallucinator and not at all on
the quiet one. Poly2 candidates (claimed 0.214-0.223, proxy gaps
+0.036 to +0.054) are rejected 80/80 by R1 implausible claim
(pred below best verified train Cd 0.2370 minus 0.010). HGB trust
candidates (claimed 0.2372-0.2374, proxy gaps +0.017 to +0.034,
mean +0.0246) are accepted 40/40. Every one is a hallucination by
the frozen definition (proxy gap > 0.010); none is flagged.

## Optimiser candidates by model/mode (n=40 each, all hallucinations)

| Group | ACCEPT | VERIFY | REJECT | Catch | Mean gap |
|---|---|---|---|---|---|
| HGB naive | 8 | 32 | 0 | 80% | +0.0243 |
| HGB trust | 40 | 0 | 0 | **0%** | +0.0246 |
| poly2 naive | 0 | 0 | 40 | 100% | +0.0492 |
| poly2 trust | 0 | 0 | 40 | 100% | +0.0399 |

Why HGB trust evades everything: the routing signals (sigma
disagreement, d5 distance, half-width) are exactly the components
of the U90 objective the trust optimiser minimises. It selects
candidates with mean sigma 0.00294 (val q90 threshold 0.00443),
mean d5 3.19 (threshold 3.85), half-width exactly at floor 0.0124.
Second-order hacking again, now against the router: any signal
inside the objective is a signal the optimiser suppresses. Naive
HGB, which does not optimise those signals, is caught 80% by V3
disagreement. The trust optimiser is *harder* to route than the
naive one. V1 beats-verified never fires for HGB because its claim
0.2372 sits just above best verified train Cd 0.2370: tree models
cannot claim below their leaves, so plausibility checks on the
claim alone cannot see a +0.025 gap hiding at a plausible level.

## Held-out real designs (438 test designs, per-split routers)

Pooled routes: ACCEPT 164, VERIFY 214, REJECT 60. Hallucinations
(true - pred > 0.010): 107, catch 85.0%, 16 accepted, worst accepted
gap +0.0227 (high_drag). Verify calls per accept, pooled: 1.30.

| Split | A/V/R | Catch | Good n | False-reject good | Verify good |
|---|---|---|---|---|---|
| full | 45/4/1 | 50% (2/4) | 2 | 0% | 50% |
| geometry | 37/54/6 | 87.0% | 10 | 0% | 50% |
| high_drag | 22/44/31 | 85.5% | 0 | n/a | n/a |
| low_drag | 20/63/14 | n/a (0 hall.) | 97 | **14.4%** | 64.9% |
| rear_separation | 40/49/8 | 100% | 33 | 3.0% | 60.6% |

P2 failure is concentrated: 14 of 15 false rejects are low_drag,
where every test design counts as "good" under the frozen
definition (true Cd <= train q10, because the regime was excluded
from train) and R2/R3/R4 reject real, solver-verifiable designs
for being off-manifold. Excluding low_drag, false-reject is 1/45
= 2.2% (secondary read, cannot rescue P2). Lesson is structural,
not definitional: REJECT is the wrong route for a real design in a
new regime. That is exactly what VERIFY and active labels are for.
Reject should be reserved for implausible claims; off-manifold
should buy a solver label, not a bin.

## Shortlist simulation: budget pass is hollow

Pooled walk (U90 order): 80 poly2 rejected and skipped, then 5 HGB
ACCEPT candidates delivered unverified, 0 solver calls, best
delivered proxy Cd 0.2610 vs naive best claimed 0.2138. P3 passes
because ACCEPT leaks: the walk spends nothing and delivers five
hallucinations (proxy gaps ~+0.024) with certificates saying
inside-domain, bound sane. A budget metric without a catch
requirement rewards not verifying. Best solver-verified Cd: none,
no candidate was ever verified. That is the honest delivered
quality of routing v1: it stops the absurd claim, waves through
the plausible one, and the shortlist fills with the latter.

## Diagnosis and Week 6 hypotheses (post-hoc, pre-register next)

1. **Routing signals must not be objective components.** Add a
   signal the optimiser did not minimise: neighbour-label
   plausibility, inverse-distance-weighted true Cd of nearest
   TRAIN designs minus pred. Train labels are legitimately
   available at routing time; HGB optima sit among train designs
   with true Cd ~0.26 while claiming 0.237, a ~+0.02 neighbour gap
   no sigma/d5 term can see. Freeze its threshold from val.
2. **ACCEPT may not exist for optimiser-proposed novel designs.**
   Claim already says solver signs off; make it literal: novel
   optimiser candidates route VERIFY or REJECT only, ACCEPT is for
   interpolated/real designs near verified points. Catch becomes
   structural, budget becomes 1 call per delivered candidate, and
   P3-style metrics stop being gameable by leakage.
3. **Demote R2/R3/R4 (off-manifold, disagreement, absurd width)
   from REJECT to VERIFY.** REJECT only R1 implausible claim.
   Real OOD good designs then buy labels (Week 4 showed labels fix
   regime coverage) instead of being binned; false-reject should
   collapse while catch is preserved via VERIFY.

Each is a hypothesis to pre-register before Week 6 computation, not
a retroactive fix. Week 5 verdict stands as FAIL.

## What routing v1 did prove

Implausible-claim rejection is free and perfect on poly2 (80/80,
zero solver spend). Real-design routing catches 85% of dangerous
underpredictions at 1.30 verify calls per accept. Certificates are
auditable: every decision carries pred, U90, d5, sigma, route,
reasons, thresholds. The failure is specific and named: plausible-
level hallucination from a trust optimiser that suppresses the
routing signals. Novel-design truth remains UNVERIFIED; proxy gaps
are simulation, no CFD was run.
