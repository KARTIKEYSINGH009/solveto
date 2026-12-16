#!/usr/bin/env python3
"""Week 7 queue ordering + active loop, DrivAerML. SIMULATION, NOT CFD.

PRE-REGISTERED PROTOCOL (written before any Week 7 result computed;
ordering formulas, delivery threshold and budget bars frozen here;
no threshold may move after seeing outcomes).

Week 6 verdict being answered: no-ACCEPT routing PASS structural,
expensive: pooled U90-order walk spent 80 solver calls, 79 wasted
(bound not confirmed), 1 delivered, best verified proxy 0.2564,
best label seen 0.2540, train best 0.2370. U90 order front-loads
quiet hallucinations with tightest fake bounds (worst-first spend),
and delivered = bound-confirmed conflates surrogate audit with
design quality.

Prior knowledge disclosed: Week 6 already revealed the static
pool's best proxy label (0.2540) and that it exceeds train best
(0.2370). Beating train best from the static pool is therefore
impossible by construction; the budget bar below uses the
best-possible-proxy alternative. Regenerated candidates (active
loop) are not bound by that pool limit, but their proxy truth is
the same kNN held-out simulation.

Candidate pool (static ordering comparison): SAME 160 optimiser
candidates as Weeks 5-6, loaded from results/week6_results.json
certificates. RouterV2 routes stand: 80 poly2 REJECT (zero solver
cost, excluded from queue), 80 HGB VERIFY form the queue. Every
ordering arm ranks the identical 80-candidate queue. Simulated
solver label = proxy_cd_simulated_solver (kNN held-out proxy).
Novel Cd UNVERIFIED, no CFD.

Ordering arms (all reported, neighbour arm is primary hypothesis):
  A U90 baseline        : U90_cd ascending (Week 6 walk order).
  B neighbour Cd        : neighbour_train_cd ascending. Spend first
                          where train labels say reality is best.
  C pred+plausibility   : literal pred + plausibility_gap equals
                          neighbour Cd identically, so the arm is
                          the shrunk correction pred + 0.5*gap
                          ascending (half-trust the neighbour
                          correction). Identity disclosed, not hidden.
  D expected improvement: EI vs incumbent train_min_cd, Gaussian
                          mu = neighbour_train_cd (plausibility-
                          corrected mean), sigma = halfwidth_C/1.282
                          (U90 one-sided z), EI descending.
  E diversity batch     : greedy order; first pick = neighbour-best;
                          each next pick minimises
                          neighbour_cd - 0.002 * min standardised
                          distance to already-ordered candidates
                          (0.002 Cd credit per distance unit, frozen).

Delivery on label quality (frozen): a verified candidate is
DELIVERED iff its simulated solver label <= 0.2600 Cd
(train best 0.2370 + 0.023; a known-good design on its label).
Bound confirmation (label <= U90) is graded separately as
surrogate audit only; it no longer gates delivery.
Wasted call (primary): label > 0.2600 (quality miss).
Also reported per arm: best label within 5/10/20/40/80 calls,
calls to first label <= 0.2600, calls to within 0.002 of pool
best proxy, delivered count and wasted rate within 20 calls,
calls per delivered within 20, bound-confirmation rate.

Active loop (simulation; purchased labels = proxy labels):
  F adaptive rerank (neighbour): batches of 5, 4 rounds = 20 calls
    from the static queue. After each batch, purchased designs +
    labels join train; HGB surrogate + Week3Arms recalibrated
    (val set unchanged); remaining queue re-scored (neighbour Cd
    against augmented train) and re-ranked by arm B formula.
  G regenerative loop (primary active arm): batches of 5, 4 rounds
    = 20 calls. Each round: retrain as in F on train + purchased,
    generate trust candidates (min U90_C, Weeks 1-5 search budget,
    seed 100+round, diversity-select 20), route RouterV2 no-ACCEPT
    (REJECT skipped at zero solver cost, proposals counted), order
    VERIFY candidates by neighbour Cd (augmented train), verify
    top 5, add labels. Proxy truth for new designs: same kNN5
    held-out proxy as Weeks 5-6, labelled simulation.
  Static arm B at 20 calls is the comparator for both.

Pass criteria (pre-declared, all three required for PASS):
  P1 neighbour arm B reaches a label <= 0.2600 within <= 10 calls
     AND best label within 20 calls <= 0.2560 (pool best 0.2540
     + 0.002 tolerance, prior knowledge disclosed above).
  P2 neighbour arm B delivers >= 3 quality designs (label
     <= 0.2600) within 20 calls AND wasted rate within 20 calls
     <= 50%.
  P3 regenerative loop G within 20 calls: best verified label
     <= static arm B best label within 20 calls AND >= 3
     delivered-quality designs.
Beating train best 0.2370 is reported for every arm but is not a
pass gate (impossible in static pool, see disclosure). Anything
else is FAIL, reported as fail with diagnosis. Secondary arms
cannot rescue the verdict.

Data: Hugging Face neashton/drivaerml, CC BY-SA 4.0. Tabular only.
Simulated solver = kNN held-out proxy. No CFD was run.
"""
import json
import numpy as np
from scipy.stats import norm

from week3_disagreement_floor import ROOT, load, subset, make_hgb, Week3Arms
from week5_routing import optimise_population, diverse_top, fast_hw_c
from routing import RouterV2

WEEK6 = json.loads((ROOT / "results/week6_results.json").read_text())
DELIVER_CD = 0.2600
TRAIN_BEST = 0.2370
POOL_BEST_KNOWN = 0.2540
BATCH = 5
ROUNDS = 4
BUDGET = BATCH * ROUNDS  # 20 calls


def queue():
    certs = WEEK6["certificates"]["optimiser"]
    q = [c for c in certs if c["route"] == "VERIFY"]
    assert len(q) == 80, len(q)
    return q


def walk_metrics(labels, u90s, label):
    """labels/u90s in queue order; simulated solver spend = position."""
    labels = list(labels)
    best_at = {}
    for k in (5, 10, 20, 40, 80):
        if k <= len(labels):
            best_at[str(k)] = float(min(labels[:k]))
    def calls_to(pred):
        for i, y in enumerate(labels, 1):
            if pred(y):
                return i
        return None
    first20 = labels[:20]
    delivered20 = sum(y <= DELIVER_CD for y in first20)
    return {
        "arm": label,
        "queue_size": len(labels),
        "best_label_within_calls": best_at,
        "calls_to_first_delivered_le_0.2600": calls_to(
            lambda y: y <= DELIVER_CD),
        "calls_to_within_0.002_of_pool_best": calls_to(
            lambda y: y <= POOL_BEST_KNOWN + 0.002),
        "calls_to_beat_train_best_0.2370": calls_to(
            lambda y: y < TRAIN_BEST),
        "delivered_within_20": int(delivered20),
        "wasted_within_20": int(20 - delivered20) if len(first20) == 20
        else int(len(first20) - delivered20),
        "wasted_rate_within_20": float(
            (len(first20) - delivered20) / len(first20)),
        "calls_per_delivered_within_20": (
            20 / delivered20 if delivered20 else None),
        "best_label_overall": float(min(labels)),
        "bound_confirmation_rate_audit_only": float(np.mean(
            [y <= u for y, u in zip(labels, u90s)])),
        "truth_status": "SIMULATION: proxy labels, no CFD run",
    }


def static_arms(q, feats, mu, sd):
    scores = {
        "A_U90_baseline": [c["U90_cd"] for c in q],
        "B_neighbour_cd": [c["neighbour_train_cd"] for c in q],
        "C_pred_plus_half_plausibility": [
            c["pred_cd"] + 0.5 * c[
                "plausibility_gap_neighbour_minus_pred"] for c in q],
    }
    # D expected improvement, descending -> negate for ascending sort
    ei = []
    for c in q:
        mu_c = c["neighbour_train_cd"]
        sig = c["halfwidth_C"] / 1.282
        z = (TRAIN_BEST - mu_c) / sig
        ei.append((TRAIN_BEST - mu_c) * norm.cdf(z)
                  + sig * norm.pdf(z))
    scores["D_expected_improvement"] = [-v for v in ei]

    orders = {name: list(np.argsort(s)) for name, s in scores.items()}

    # E diversity greedy
    Z = np.array([[ (c["design"][f] - mu[i]) / sd[i]
                    for i, f in enumerate(feats)] for c in q])
    neigh = np.array([c["neighbour_train_cd"] for c in q])
    remaining = set(range(len(q)))
    first = int(np.argmin(neigh))
    order_e = [first]
    remaining.discard(first)
    while remaining:
        rem = sorted(remaining)
        dmin = np.array([min(np.linalg.norm(Z[i] - Z[j])
                              for j in order_e) for i in rem])
        pick = rem[int(np.argmin(neigh[rem] - 0.002 * dmin))]
        order_e.append(pick)
        remaining.discard(pick)
    orders["E_diversity_batch"] = order_e

    out = {}
    for name, order in orders.items():
        labels = [q[i]["proxy_cd_simulated_solver"] for i in order]
        u90s = [q[i]["U90_cd"] for i in order]
        out[name] = walk_metrics(labels, u90s, name)
        out[name]["first_10_labels"] = [float(y) for y in labels[:10]]
        print(name, json.dumps(out[name], indent=1))
    return out


def fit_state(Xtr, ytr, Xva, yva):
    model = make_hgb().fit(Xtr, ytr)
    arms = Week3Arms(model, Xtr, ytr, Xva, yva)
    router = RouterV2(arms, Xtr, ytr, Xva)
    return model, arms, router


def adaptive_rerank(q, feats, Xtr, ytr, Xva, yva):
    """Arm F: static queue, neighbour rerank after each batch."""
    remaining = list(q)
    Xa, ya = Xtr.copy(), ytr.copy()
    labels, u90s, rounds = [], [], []
    for r in range(ROUNDS):
        model, arms, router = fit_state(Xa, ya, Xva, yva)
        Xq = np.array([[c["design"][f] for f in feats]
                       for c in remaining])
        neigh = router.neighbour_cd(Xq)
        order = np.argsort(neigh)
        batch_idx = order[:BATCH]
        batch = [remaining[i] for i in batch_idx]
        for c in batch:
            labels.append(c["proxy_cd_simulated_solver"])
            u90s.append(c["U90_cd"])
        rounds.append({
            "round": r + 1,
            "batch_labels": [float(c["proxy_cd_simulated_solver"])
                             for c in batch],
            "best_so_far": float(min(labels)),
            "train_size_after": int(len(ya) + BATCH),
        })
        Xa = np.vstack([Xa, Xq[batch_idx]])
        ya = np.concatenate([ya, [c["proxy_cd_simulated_solver"]
                                  for c in batch]])
        chosen = set(batch_idx.tolist())
        remaining = [c for i, c in enumerate(remaining)
                     if i not in chosen]
    m = walk_metrics(labels, u90s, "F_adaptive_rerank_neighbour")
    m["rounds"] = rounds
    print("F", json.dumps(m, indent=1))
    return m


def regenerative(feats, df, splits, Xtr, ytr, Xva, yva):
    """Arm G: regenerate trust candidates each round, verify top 5."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    lo, hi = Xtr.min(0), Xtr.max(0)
    held_runs = set(splits["full_test"])
    for s in ["geometry", "high_drag", "low_drag", "rear_separation"]:
        held_runs |= set(splits[f"{s}_test"])
    held = subset(df, sorted(held_runs - set(splits["full_train"])))
    Zh = (held[feats].values - mu) / sd
    y_held = held["cd"].values

    def proxy_cd(X):
        out = []
        for x in X:
            d = np.sqrt(((Zh - (x - mu) / sd) ** 2).sum(axis=1))
            k = np.argsort(d)[:5]
            w = 1.0 / (d[k] + 1e-9)
            out.append(float(np.average(y_held[k], weights=w)))
        return np.array(out)

    Xa, ya = Xtr.copy(), ytr.copy()
    labels, u90s, rounds = [], [], []
    proposals = rejects = 0
    for r in range(ROUNDS):
        model, arms, router = fit_state(Xa, ya, Xva, yva)
        objective = lambda X: model.predict(X) + fast_hw_c(arms, X)
        rng = np.random.default_rng(100 + r)
        Xpop, obj = optimise_population(objective, lo, hi, rng)
        idx = diverse_top(Xpop, obj, mu, sd, k=20)
        Xc = Xpop[idx]
        proposals += len(Xc)
        certs = router.certificates(model, Xc, source="optimiser")
        cand = [(certs[i], Xc[i]) for i in range(len(Xc))
                if certs[i]["route"] == "VERIFY"]
        rejects += len(Xc) - len(cand)
        cand.sort(key=lambda t: t[0]["neighbour_train_cd"])
        batch = cand[:BATCH]
        assert len(batch) == BATCH, (r, len(batch))
        batch_labels = proxy_cd(np.array([x for _, x in batch]))
        for (c, _), y in zip(batch, batch_labels):
            labels.append(float(y))
            u90s.append(c["U90_cd"])
        rounds.append({
            "round": r + 1, "seed": 100 + r,
            "proposals": int(len(Xc)),
            "rejected_zero_cost": int(len(Xc) - len(cand)),
            "batch_claimed_pred": [float(c["pred_cd"])
                                   for c, _ in batch],
            "batch_neighbour_cd": [float(c["neighbour_train_cd"])
                                   for c, _ in batch],
            "batch_labels_proxy": [float(y) for y in batch_labels],
            "best_so_far": float(min(labels)),
            "train_size_after": int(len(ya) + BATCH),
        })
        Xa = np.vstack([Xa, np.array([x for _, x in batch])])
        ya = np.concatenate([ya, batch_labels])
    m = walk_metrics(labels, u90s, "G_regenerative_loop")
    m["rounds"] = rounds
    m["total_proposals"] = int(proposals)
    m["total_rejected_zero_cost"] = int(rejects)
    print("G", json.dumps(m, indent=1))
    return m


def main():
    df, feats, splits = load()
    tr = subset(df, splits["full_train"])
    va = subset(df, splits["full_val"])
    Xtr, ytr = tr[feats].values, tr["cd"].values
    Xva, yva = va[feats].values, va["cd"].values
    assert abs(float(ytr.min()) - TRAIN_BEST) < 0.001
    q = queue()
    pool_best = min(c["proxy_cd_simulated_solver"] for c in q)
    print("queue", len(q), "pool best proxy", pool_best)

    arms = static_arms(q, feats, Xtr.mean(0), Xtr.std(0))
    arms["F_adaptive_rerank_neighbour"] = adaptive_rerank(
        q, feats, Xtr, ytr, Xva, yva)
    arms["G_regenerative_loop"] = regenerative(
        feats, df, splits, Xtr, ytr, Xva, yva)

    b = arms["B_neighbour_cd"]
    g = arms["G_regenerative_loop"]
    p1 = (b["calls_to_first_delivered_le_0.2600"] is not None
          and b["calls_to_first_delivered_le_0.2600"] <= 10
          and b["best_label_within_calls"]["20"] <= 0.2560)
    p2 = (b["delivered_within_20"] >= 3
          and b["wasted_rate_within_20"] <= 0.50)
    p3 = (g["best_label_within_calls"]["20"]
          <= b["best_label_within_calls"]["20"]
          and g["delivered_within_20"] >= 3)
    verdict = {
        "P1_neighbour_fast_and_near_pool_best": bool(p1),
        "P2_neighbour_delivered_and_wasted": bool(p2),
        "P3_regenerative_beats_static_neighbour": bool(p3),
        "PASS": bool(p1 and p2 and p3),
        "deliver_threshold_cd": DELIVER_CD,
        "train_best_cd": float(ytr.min()),
        "pool_best_proxy_cd": float(pool_best),
        "beat_train_best_any_arm": {
            name: m["calls_to_beat_train_best_0.2370"]
            for name, m in arms.items()},
    }
    out = {
        "protocol": "pre-registered in week7_queue_ordering.py "
                    "docstring; same 80-candidate VERIFY queue as "
                    "Week 6 for static arms; delivery on label "
                    "quality <= 0.2600; bound confirmation audit only",
        "simulation_not_cfd": True,
        "arms": arms,
        "predeclared_verdict": verdict,
        "truth_status": "SIMULATION: simulated solver = kNN held-out "
                        "proxy. Novel-design Cd UNVERIFIED, no CFD run.",
    }
    (ROOT / "results/week7_results.json").write_text(
        json.dumps(out, indent=2))
    print("verdict", json.dumps(verdict, indent=2))
    print("wrote results/week7_results.json")


if __name__ == "__main__":
    main()
