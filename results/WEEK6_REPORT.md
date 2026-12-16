# Week 6 No-Accept Routing: DrivAerML

Date: 2026-12-14. Status: SIMULATION, not CFD. Simulated solver =
kNN held-out proxy (optimiser candidates) / held-out labels (real
designs). Protocol pre-registered in `week6_no_accept_routing.py`
docstring, RouterV2 formulas frozen in `routing.py`, thresholds
fitted train/val only. Same candidate sets as Week 5 (160 optimiser
designs loaded from Week 5 certificates, refitted pred asserted
equal; 438 held-out real). One certificate per candidate (598) in
`results/week6_results.json`, now including neighbour_train_cd and
plausibility_gap.

## Headline: pre-declared PASS, structural and expensive

P1 catch >= 95%: **PASS, 100%** (160/160). Pre-declared caveat
applies in full: catch is structural under no-ACCEPT. It tests the
policy, not signal quality. Nothing novel ships unverified; that
part is real.
P2 false-reject good <= 5%: **PASS, 0.0%** (0/142, was 10.6%).
P3 best verified beats naive claimed reality: **PASS on paper**,
best solver-verified proxy Cd 0.2564 < naive claimed reality
0.2663 (proxy Cd of the lowest-claimed naive candidate, claimed
0.2138). The budget behind that pass is bad (below). Overall
pre-declared verdict: **PASS**. The honest read: safety is solved
by policy, efficiency is not solved at all.

## Optimiser candidates (n=40 each, all 160 hallucinations)

| Group | VERIFY | REJECT | Catch | Mean plaus. gap | V5 flag | Mean proxy gap |
|---|---|---|---|---|---|---|
| HGB naive | 40 | 0 | 100% | +0.0082 | 7.5% | +0.0243 |
| HGB trust | 40 | 0 | 100% | +0.0084 | 2.5% | +0.0246 |
| poly2 naive | 0 | 40 | 100% | +0.0365 | R5 92.5% | +0.0492 |
| poly2 trust | 0 | 40 | 100% | +0.0231 | R5 0% | +0.0399 |

H1 neighbour plausibility: **weak where it mattered.** HGB trust
candidates sit among train designs with mean neighbour Cd 0.2457
while claiming 0.2373, plausibility gap +0.0084, below the val q90
threshold 0.0131, so V5 flags only 1/40. The signal sees a third
of the true proxy gap (+0.0246): train neighbours are closer and
better than held-out reality around the optimum, so neighbour
labels understate the lie. For poly2 naive it is loud (+0.0365,
R5 on 37/40) but redundant, R1 already rejects 40/40 for free.
Plausibility is a useful certificate field and a free reject for
loud hallucinators; it does not catch the quiet one. No-ACCEPT
does that, by refusing to trust any novel claim.

## Held-out real designs (438, per-split routers)

Pooled routes: ACCEPT 141, VERIFY 297, REJECT 0 (Week 5:
164/214/60). False-reject good 0/142. Demotion H3 works exactly
as hypothesised: low_drag good designs now VERIFY 82/97, ACCEPT
15/97, REJECT 0/97 (was 14 rejected). Cost side, stated plainly:
verify rate on good designs is 81.0%, pooled verify calls per
accept 2.11 (Week 5: 1.30). False-reject was solved by buying
labels, not by discriminating better. Real hallucination catch is
unchanged at 85.0% (91/107, 16 accepted, worst accepted gap
+0.0227 high_drag): V5 added verify volume, not catch, on real
designs. Per split catch: full 50% (2/4), geometry 87.0%,
high_drag 85.5%, rear_separation 100%, low_drag n/a (0 hall.).

## Shortlist walk: budget is the failure inside the pass

Pooled U90-order walk: 80 poly2 rejected at zero cost, then 80
solver calls spent on HGB candidates, **79 wasted** (bound not
confirmed), 1 delivered-verified, list exhausted before reaching
5 delivered. Calls per delivered: 80. Calls to deliver the best
verified design: 80 (it was the last call). Best verified proxy
Cd 0.2564 is worse than best verified train Cd 0.2370 and worse
than the best label seen during the walk, 0.2540, which was not
delivered because its bound was not confirmed. Trust-only walk:
40 calls, 0 delivered. Naive-only: 40 calls, 1 delivered
(0.2564). Wasted-call value: 80 purchased labels, best 0.2540;
as active-learning data that has Week 4 value, as a delivery
pipeline it is near-useless. Two structural causes: (1) U90 order
front-loads the quiet hallucinations with the tightest fake
bounds, so the walk burns budget in worst-first order;
(2) delivered = bound confirmed conflates certificate validity
with design quality. A solver label IS the truth (simulated
here): a design verified at proxy 0.2540 is a known design,
deliverable on its label, even though the surrogate bound lied.
Bound confirmation should grade the surrogate, not gate delivery
of a solver-labelled design.

## What Week 6 proved, and Week 7 hypotheses (pre-register next)

Proved: no-ACCEPT + demotion makes novel-design safety structural
(0 unverified emissions, 0 false rejects) at a measurable price
(verify everything novel, 81% of good real designs). Plausibility
signal alone would not have caught HGB trust (V5 1/40).
Not proved: an efficient pipeline. 80 calls for 1 mediocre
verified design (0.2564, worse than train best) is not a product.

Week 7 hypotheses, to pre-register before computation:
1. Order the verify queue by neighbour Cd / plausibility, not U90:
   spend first where train labels say reality is best.
2. Deliver on solver label quality (best verified labels), grade
   bound confirmation separately as surrogate audit.
3. Close the active loop: after each batch of purchased labels,
   retrain + recalibrate (Week 4) and re-propose; measure calls
   to first verified design beating train best 0.2370, if any.
   Pre-declare a budget bar (e.g. <= 20 calls, >= 3 delivered)
   so P3 cannot pass hollowly again.

Novel-design truth remains UNVERIFIED; proxy gaps are simulation,
no CFD was run.
