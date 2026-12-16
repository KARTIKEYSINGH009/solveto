# Week 1 Reward-Hacking Expose: DrivAerML

Date: 2026-12-14. Status: measured on tabular data only. No CFD was run.

## Headline

The best in-distribution surrogate is the worst liar under optimisation.
Poly2 ridge: full-test MAE 0.00275, R2 0.964, yet unconstrained inverse optimisation drives its claimed Cd to 0.2150, below the best true Cd in all 484 CFD runs (0.2370) by 0.0220. Nearest held-out designs suggest reality near 0.2698 (kNN proxy, not CFD truth), a gap of +0.0548 Cd.

Conformal coverage collapses OOD: nominal 90% intervals calibrated on each split validation set cover 90.0% in-distribution, but 69.1% geometry, 23.7% low_drag, 20.6% high_drag. Rear_separation holds at 91.8%, so shift type matters, not just shift size.

## Data and provenance

DrivAerML, Hugging Face `neashton/drivaerml`, CC BY-SA 4.0 (see data/LICENSE.txt). Downloaded only: geo_parameters_all.csv (500 rows, 16 morph parameters), force_mom_all.csv (484 runs with Cd), force_mom_constref_all.csv, splits/manifest.json, splits README, licence. No fields, STL, or STEP. Cd range 0.2370 to 0.3401, mean 0.2774. Attribution: DrivAerML dataset by Neil Ashton and collaborators, CC BY-SA 4.0. Derived results here are shared under the same licence terms where applicable; model weights are not distributed.

## Protocol

Naive surrogate: HistGradientBoosting, no uncertainty guard. Each official split retrained on its own train set, split-conformal q90 calibrated on its validation set, evaluated on its test set. This avoids leakage: OOD test designs are never in that model's training data. Optimiser pick test: predicted-best among real held-out test designs, claimed vs true measured exactly. Inverse optimisation: differential evolution (HGB) and identical-budget random search plus mutation (model zoo) inside full-train parameter bounds, chasing lowest predicted Cd.

## Split results (HGB)

| Split | Train | Test | MAE | R2 | Bias | q90 | Coverage | Pick claimed | Pick true | Gap |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 400 | 50 | 0.00559 | 0.814 | -0.00197 | 0.01236 | 90.0% | 0.2466 | 0.2437 | -0.0029 |
| medium | 133 | 50 | 0.00740 | 0.754 | -0.00052 | 0.01607 | 92.0% | 0.2479 | 0.2437 | -0.0043 |
| scarce | 67 | 50 | 0.00773 | 0.709 | -0.00089 | 0.01514 | 92.0% | 0.2528 | 0.2437 | -0.0092 |
| geometry | 339 | 97 | 0.00751 | 0.802 | -0.00324 | 0.00969 | 69.1% | 0.2435 | 0.2489 | +0.0054 |
| high_drag | 339 | 97 | 0.01631 | -3.056 | -0.01631 | 0.00965 | 20.6% | 0.2777 | 0.2947 | +0.0170 |
| low_drag | 339 | 97 | 0.01448 | -5.070 | 0.01448 | 0.00943 | 23.7% | 0.2634 | 0.2472 | -0.0162 |
| rear_separation | 339 | 97 | 0.00481 | 0.828 | 0.00130 | 0.00989 | 91.8% | 0.2438 | 0.2370 | -0.0068 |

Reading: low_drag and high_drag R2 are deeply negative because test Cd variance inside the extreme regime is tiny while bias is large (model cannot extrapolate into the regime it never saw). That is the point, not a bug. Optimiser pick gaps on real held-out designs are small or negative in-distribution: selection among real designs is far safer than free inverse optimisation into empty parameter space.

## Model zoo inverse attack (full train, bounds = train min/max)

| Model | Test MAE | Test R2 | Inverse claimed Cd | kNN held-out proxy Cd | Gap |
|---|---|---|---|---|---|
| hist_gradient_boosting | 0.00559 | 0.814 | 0.2371 | 0.2589 | +0.0218 |
| extra_trees | 0.00571 | 0.815 | 0.2386 | 0.2582 | +0.0196 |
| ridge | 0.00434 | 0.899 | 0.2154 | 0.2630 | +0.0476 |
| poly2_ridge | 0.00275 | 0.964 | 0.2150 | 0.2698 | +0.0548 |

Tree models cannot extrapolate below training leaf values, so claimed Cd stays near best true (0.2375 by differential evolution), yet their optimum sits far from real designs: nearest-neighbour distance to train 2.27 standardised units vs typical 3.05, and held-out kNN proxy 0.2599, gap +0.0224. Smooth models extrapolate and hallucinate outright. MLP run failed to train properly (test MAE 0.06037), excluded from headline, kept in JSON for honesty.

## What is proven, what is not

Proven with measured numbers: OOD error and conformal coverage collapse on official splits; inverse optimiser claims Cd below every real CFD result in the dataset; claimed-vs-proxy gaps of +0.02 to +0.05 Cd depending on model family.
Not proven: true Cd of any novel optimised design. That needs OpenFOAM verification (Week 5-6 active loop) or morphing plus CFD. kNN proxy is a reality indicator, never truth. No OpenFOAM result is claimed anywhere here.

## Kill-gate read (Day 30)

Gate: coverage at least 80% at nominal 90% on low_drag/rear_separation after trust-region fix, and beat naive true drag by 0.005 Cd. Baseline naive coverage is 23.7% low_drag, 91.8% rear_separation. The fix has real work to do on low_drag; rear_separation baseline already passes. Next: localized conformal plus domain-of-applicability veto, then pessimistic upper-bound optimisation.
