# Solveto

**Solver plus veto. Nothing ships without solver sign-off.**

Solveto is a lie detector for AI car design.

AI optimisers can invent drag numbers no real CFD run has ever achieved.
They do it by exploiting blind spots in fast surrogate models. Solveto
measures that lie, then builds the guardrails that stop it: conformal
trust regions, active solver labels, and verify-or-reject routing where
the real solver always signs off.

Cars first. Other physics later.

## The lie, measured

On DrivAerML, 484 real CFD runs, best true drag coefficient Cd **0.2370**.

A naive inverse optimiser claimed Cd **0.2150**. That is below every real
CFD result in the dataset, by 0.0220. Nearest held-out designs suggest
reality near 0.2698, a kNN proxy, not CFD truth. Claimed versus proxy gap:
**+0.0548 Cd**.

The best in-distribution surrogate was the worst liar under optimisation.
Poly2 ridge: test MAE 0.00275, R2 0.964, and still it hallucinated the
0.2150 claim. Accuracy on held-out data does not mean safety under
optimisation.

Conformal coverage collapsed out of distribution. Nominal 90% intervals
covered 90.0% in-distribution, but 69.1% on geometry shift, 23.7% on
low_drag, 20.6% on high_drag. Rear_separation held at 91.8%. Shift type
matters, not just shift size.

## Week by week, honest pass and fail

Every week ran a pre-registered protocol with declared pass and fail bars.
Failed runs stay in the results. No constant was tuned to flip a verdict.

| Week | What was tested | Result | Verdict |
|---|---|---|---|
| 1 | Reward-hacking expose, coverage collapse | Claimed Cd 0.2150 vs best true 0.2370, low_drag coverage 23.7% | Lie proven |
| 2 | Localised conformal, domain veto, pessimistic bound | low_drag coverage 23.7% to 49.5%, gate 80% | FAIL |
| 3 | Model disagreement, half-width floor, distance penalty | low_drag 62.9%, high_drag 76.3%, geometry 91.8% | FAIL, material progress |
| 4 | Simulated active solver labels, held-out labels as stand-ins, simulation not CFD | low_drag 89.6% at 15 labels, 93.8% at 20 labels | PASS, simulation only |
| 5 | Verify-or-reject routing | Catch 70% against a 90% bar, false-reject good 10.6% | FAIL |
| 6 | No-accept routing, novel designs verify or reject only | Catch 100%, false-reject good 0.0%, cost 80 solver calls, 79 wasted, 1 delivered | PASS on safety, poor on cost |
| 7 | Queue ordering plus active loop, simulation proxy labels | Delivered 10 of 20, wasted 50%, best label 0.2534, none beat train best 0.2370 | FAIL on waste bar |

Full reports: `results/WEEK1_REPORT.md` to `results/WEEK7_REPORT.md`.
Raw numbers: `results/week1_results.json` to `results/week7_results.json`.

## Current verdict

Solveto works on **safety**. It does not yet work on speed, and it has not
found a better car.

Safety was solved mainly by policy. Novel optimiser candidates cannot be
accepted without solver verification. That gives a 100% catch rate
structurally, because no accept path exists for unverified designs.

Efficiency is unsolved. Week 6 spent 80 solver calls to deliver 1
candidate, worse than the best design already in training data. Week 7
cut waste to 50% and delivered 10 of 20, best label Cd 0.2534, still
above train best 0.2370. No arm in seven weeks beat the best real design
already known.

## Limits, plainly

- No CFD was run in this repo. Week 4 and Week 7 solver labels are
  simulations using held-out labels as stand-ins. They are labelled
  simulation everywhere.
- Novel-design truth is unverified. kNN and held-out values are proxies,
  never CFD truth.
- Exact OpenFOAM replication of DrivAerML is not feasible. Production
  runs used proprietary ANSA morphing and roughly 160M-cell DDES. The
  nearest feasible protocol, Stage A steady RANS on held-out geometry,
  is designed in `OPENFOAM_VERIFICATION_DESIGN.md` and not yet run.
- Coverage repair needs active labels from the shifted regime. Widening
  intervals alone cannot fix regime bias. Weeks 2 and 3 proved that.
- Routing signals the optimiser can see get gamed. Week 5 proved that:
  HGB trust candidates were accepted 40 of 40.

## How it works

1. **Conformal trust region.** Prediction intervals calibrated per regime,
   with disagreement and distance signals, so claims carry honest bounds.
2. **Active solver labels.** Spend a small solver budget inside the
   shifted regime to fix bias at the source. Simulation reached 89.6%
   low_drag coverage at 15 labels.
3. **Verify-or-reject routing.** Novel optimiser candidates are routed to
   the solver or rejected. There is no accept without verification.
   `routing.py` holds the router and per-candidate certificates.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python week1_expose.py
.venv/bin/python week2_conformal.py
.venv/bin/python week3_disagreement_floor.py
.venv/bin/python week4_active_labels.py
.venv/bin/python week5_routing.py
.venv/bin/python week6_no_accept_routing.py
.venv/bin/python week7_queue_ordering.py
```

Each script writes its numbers to `results/weekN_results.json`.
Data used is the small tabular CSVs and split manifest in `data/`.
No CFD fields, STL, or STEP files are needed.

## Data and licence

DrivAerML dataset by Neil Ashton and collaborators, via Hugging Face
`neashton/drivaerml`, licensed **CC BY-SA 4.0**. Licence text in
`data/LICENSE.txt`. Derived data and results are shared under CC BY-SA 4.0
where applicable. Model weights are not distributed.

## Name

Solveto, solver plus veto, locked 2026-12-16. Known collisions, stated
honestly: SolveTO, a Toronto civic reporting app, shares the spelling.
An EU trademark SOLVETO is registered in Class 9 and 41. Lawyer clearance
is needed before branding spend. Full vetting record in `NAME_VETTING.md`.

## Honesty rules

No CFD result is claimed without running CFD. Simulation stays labelled
simulation. OOD splits are retrained per split to avoid leakage. Failed
runs stay in the JSON.
