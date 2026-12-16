# Week 7 Queue Ordering + Active Loop: DrivAerML

Date: 2026-12-15. Status: SIMULATION, not CFD. Simulated solver =
kNN held-out proxy labels. Protocol pre-registered in
`week7_queue_ordering.py` docstring before any Week 7 result was
computed. Static arms rank the identical 80-candidate VERIFY queue
from Weeks 5-6 (80 poly2 REJECT excluded at zero solver cost).
Delivery is on solver label quality: label <= 0.2600 Cd. Bound
confirmation (label <= U90) is surrogate audit only, no longer a
delivery gate. Prior knowledge disclosed in protocol: static pool
best proxy 0.2540 exceeds train best 0.2370, so beating train best
from the static pool was impossible by construction.

## Headline: pre-declared FAIL, ordering fix works, static bar missed

P1 neighbour fast + near pool best: **PASS**. First delivered at
call 1, best within 20 calls 0.2558 (bar <= 0.2560), within 0.002
of pool best at call 6.
P2 neighbour delivered + wasted: **FAIL**. Delivered 6 within 20
(bar >= 3) but wasted rate 70% (bar <= 50%).
P3 regenerative beats static neighbour: **PASS**. Best within 20
calls 0.2534 vs static neighbour 0.2558, delivered 10.
Overall pre-declared verdict: **FAIL** (all three required).
Honest read: queue ordering is a large efficiency win over U90,
and closing the active loop is larger still, but the static
neighbour queue alone does not meet the frozen waste bar. No arm
beat train best 0.2370; best label anywhere was 0.2534
(regenerative), still 16 counts above train best.

## Static ordering arms (same 80 queue, labels = proxy Cd)

| Arm | Best@5 | Best@10 | Best@20 | 1st del. | Near pool best | Del./20 | Wasted/20 |
|---|---|---|---|---|---|---|---|
| A U90 baseline | 0.2610 | 0.2610 | 0.2587 | call 14 | call 27 | 3 | 85% |
| B neighbour Cd | 0.2567 | 0.2558 | 0.2558 | call 1 | call 6 | 6 | 70% |
| C pred+0.5 plaus. | 0.2567 | 0.2558 | 0.2558 | call 1 | call 6 | 5 | 75% |
| D expected improv. | 0.2564 | 0.2564 | 0.2564 | call 1 | call 29 | 7 | 65% |
| E diversity batch | 0.2567 | 0.2558 | 0.2558 | call 1 | call 9 | 6 | 70% |

U90 order confirmed worst-first: no delivered design in its first
13 calls, best@20 only 0.2587, 6.7 calls per delivered. Every
neighbour-informed arm delivers on call 1 and reaches 0.2558 or
better by call 10. Neighbour Cd (B) and shrunk plausibility (C)
are near-identical, as expected: literal pred + plausibility gap
equals neighbour Cd exactly, disclosed in protocol. EI (D) is
best on delivered count (7/20, 2.86 calls/delivered) but slow to
find the pool's best region (near-pool-best at call 29): it
exploits plausible-good, not best. Diversity (E) matches B on
best@20 and delivered, no gain at frozen 0.002 credit. Bound
confirmation audit: 1/80 labels confirmed their U90 in every
static arm; the surrogate bound remains a lie detector reading,
not a delivery gate. Pool best 0.2540 is reached by all arms
eventually (best overall), ordering only changes when.

## Active loop (20 calls each, batches of 5, simulation)

| Arm | Best@5 | Best@10 | Best@20 | Del./20 | Wasted/20 | Calls/del. |
|---|---|---|---|---|---|---|
| F adaptive rerank | 0.2567 | 0.2567 | 0.2540 | 10 | 50% | 2.0 |
| G regenerative | 0.2576 | 0.2534 | 0.2534 | 10 | 50% | 2.0 |

F (rerank static queue after each purchased batch, retrain +
recalibrate, neighbour Cd against augmented train) finds the
pool best 0.2540 by call 11 and doubles delivered count vs static
B (10 vs 6). Purchased labels entering the neighbour reference
set is the mechanism: the queue learns where reality is good.
G (regenerate trust candidates each round from retrained model,
RouterV2 no-ACCEPT, verify neighbour-best 5) beats the static
pool best: 0.2534 at call 9 (round 2), 10 delivered. Rounds 3-4
then degrade (batch labels up to 0.2707): retraining on purchased
hallucination-region labels shifts claims up (pred 0.2373 ->
0.2405 by round 4, honest centring) but proposals drift to worse
proxy regions. No regenerated candidate was REJECTED (0/80
proposals); RouterV2 still cannot see the quiet hallucination,
no-ACCEPT policy carries safety. Bound confirmation 0/20 in both
active arms.

## What Week 7 proved, and Week 8 hypotheses

Proved: (1) U90 queue order was actively harmful; neighbour-label
ordering delivers immediately and near-optimally within 6 calls.
(2) Delivery on label quality + bound audit separation turns
Week 6's 80 calls / 1 delivered into 20 calls / 6-10 delivered
depending on arm. (3) Closing the loop (purchased labels into
train + neighbour reference, retrain/recalibrate) is the biggest
efficiency lever: wasted rate 70% -> 50%, delivered 6 -> 10.
Not proved: a pipeline that beats the best verified train design.
Best verified label 0.2534 remains well above train best 0.2370;
the optimiser + proxy system cannot currently propose a design
whose simulated truth beats the best real CFD run in train.
Whether that is proxy pessimism (kNN held-out averaging cannot
certify a genuinely better novel design) or real optimiser
failure is unknowable without CFD. Novel Cd remains UNVERIFIED.

Week 8 hypotheses, to pre-register before computation:
1. EI ordering inside the adaptive loop (D's delivered count +
   F's rerank learning), budget bar wasted <= 40% within 20.
2. Stop/restart rule for regeneration when batch labels degrade
   two rounds running (G rounds 3-4), spend remaining budget on
   static queue rerank instead.
3. Real solver check design: pick top verified-label candidates
   for OpenFOAM RANS, state fidelity gap vs DrivAerML
   scale-resolving truth before running anything.

Novel-design truth remains UNVERIFIED; proxy gaps are simulation,
no CFD was run.
