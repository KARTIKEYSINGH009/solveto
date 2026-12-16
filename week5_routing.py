#!/usr/bin/env python3
"""Week 5 verify-or-reject routing, DrivAerML. SIMULATION, NOT CFD.

PRE-REGISTERED PROTOCOL (written before any Week 5 result computed;
threshold formulas frozen in routing.py, fitted on train/val only;
no test-set tuning, no threshold may move after seeing outcomes).

Claim under test (narrowed Weeks 1-4): conformal + active labels fix
regime coverage, free inverse search still hallucinates off-manifold
(poly2 claimed 0.2213, proxy gap +0.0423, unflagged by Week 3 veto).
Routing layer: every candidate ACCEPT / VERIFY (solver label) /
REJECT before emission; solver signs off anything the interval
cannot certify. See routing.py for frozen threshold formulas.

Candidate sets:
  1. Optimiser candidates (full-train models): HGB and poly2_ridge,
     modes naive (min pred) and trust (min U90_C), seeds 42-45,
     Weeks 1-3 search budget (200k uniform + 3x50k mutation, elites
     200) inside full-train bounds. From each run's final population,
     greedy diversity selection by objective: accept candidate only
     if standardised distance to already-selected > 0.5, up to 10
     per run (max 160 candidates). Truth: kNN5 held-out proxy as in
     Weeks 1-4, labelled SIMULATION; novel Cd UNVERIFIED, no CFD.
  2. Held-out real designs: per official split (full, geometry,
     high_drag, low_drag, rear_separation), HGB retrained on split
     train, router fitted split train/val, route split TEST designs.
     Truth: real held-out CFD labels.

Definitions (frozen):
  Hallucination, optimiser candidate: proxy_cd - pred_cd > 0.010.
  Hallucination, real design: true_cd - pred_cd > 0.010
    (dangerous underprediction direction).
  Catch: hallucination routed VERIFY or REJECT (not ACCEPT).
  Real good design: true_cd <= 10th percentile of split train Cd.
  False reject: real good design routed REJECT.
  Shortlist simulation: all optimiser candidates sorted by U90
    ascending; walk in order. REJECT: skip, no cost. VERIFY: spend
    1 simulated solver call, label = proxy Cd; delivered-verified
    iff proxy <= U90 (bound confirmed), else not delivered, call
    still spent. ACCEPT: delivered-unverified, no cost. Stop after
    5 delivered (verified + unverified) or list exhausted.
    Also run naive-only and trust-only walks as secondary reads.

Pass criteria (pre-declared, all three required for PASS):
  P1 optimiser hallucination catch rate >= 90%.
  P2 pooled false-reject rate on real good designs <= 5%.
  P3 shortlist: 5 delivered reached with <= 2.0 solver calls per
     delivered design.
Anything else is FAIL, reported as fail with diagnosis. Secondary
reads (per model/mode/split, verify rates, best verified vs naive
claimed) cannot rescue the verdict.

Certificates: one JSON object per candidate (optimiser + real) in
results/week5_results.json: pred, U90, halfwidth, d5, sigma, route,
reasons, thresholds, plus proxy/true gap where applicable.

Data: Hugging Face neashton/drivaerml, CC BY-SA 4.0. Tabular only.
Simulated solver = held-out labels / kNN proxy. No CFD was run.
"""
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from week3_disagreement_floor import (
    ROOT, SEED, EPS, LAMBDA_DIST, SPLITS, load, subset, make_hgb,
    Week3Arms,
)
from routing import Router, d5_fast

HALLUCINATION_GAP = 0.010
SEEDS = [42, 43, 44, 45]
PER_RUN = 10
DIVERSITY_DIST = 0.5
SHORTLIST_TARGET = 5


def fast_hw_c(arms, X):
    """Arm C half-width, cKDTree d5. Asserted equal to Week3Arms."""
    sig = arms.sigma_dis(X)
    hw = np.maximum(arms.q_dis * (sig + EPS), arms.floor)
    Z = (X - arms.mu) / arms.sd
    pen = LAMBDA_DIST * np.maximum(
        0.0, d5_fast(arms.Ztr, Z) - arms.med_val_d5)
    return hw + pen


def optimise_population(objective, lo, hi, rng):
    """Weeks 1-3 budget; returns final population + objective values."""
    X = rng.uniform(lo, hi, size=(200_000, len(lo)))
    for scale in [0.10, 0.03, 0.01]:
        p = objective(X)
        elite = X[np.argsort(p)[:200]]
        X = np.clip(elite[rng.integers(0, 200, 50_000)]
                    + rng.normal(0, scale * (hi - lo),
                                 size=(50_000, len(lo))), lo, hi)
    return X, objective(X)


def diverse_top(X, obj, mu, sd, k=PER_RUN):
    order = np.argsort(obj)
    chosen, chosen_z = [], []
    for i in order:
        z = (X[i] - mu) / sd
        if all(np.linalg.norm(z - cz) > DIVERSITY_DIST
               for cz in chosen_z):
            chosen.append(i)
            chosen_z.append(z)
            if len(chosen) >= k:
                break
    return chosen


def optimiser_candidates(df, feats, splits):
    tr = subset(df, splits["full_train"])
    va = subset(df, splits["full_val"])
    Xtr, ytr = tr[feats].values, tr["cd"].values
    Xva, yva = va[feats].values, va["cd"].values
    lo, hi = Xtr.min(0), Xtr.max(0)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    held_runs = set(splits["full_test"])
    for s in ["geometry", "high_drag", "low_drag", "rear_separation"]:
        held_runs |= set(splits[f"{s}_test"])
    held = subset(df, sorted(held_runs - set(splits["full_train"])))
    Zh = (held[feats].values - mu) / sd
    y_held = held["cd"].values

    def proxy_cd(x):
        d = np.sqrt(((Zh - (x - mu) / sd) ** 2).sum(axis=1))
        k = np.argsort(d)[:5]
        w = 1.0 / (d[k] + 1e-9)
        return float(np.average(y_held[k], weights=w)), float(d.min())

    makers = {"hist_gradient_boosting": make_hgb,
              "poly2_ridge": lambda: make_pipeline(
                  StandardScaler(),
                  PolynomialFeatures(2, include_bias=False),
                  Ridge(alpha=10.0))}
    certs = []
    for model_name, maker in makers.items():
        model = maker().fit(Xtr, ytr)
        arms = Week3Arms(model, Xtr, ytr, Xva, yva)
        # fast/slow half-width equivalence check on val (method check,
        # not a result): must hold or the run is invalid.
        slow = arms.halfwidths(Xva)["C_floor_distance"]
        fast = fast_hw_c(arms, Xva)
        assert np.allclose(slow, fast, atol=1e-9), "hw mismatch"
        router = Router(arms, Xtr, ytr, Xva)
        objectives = {
            "naive": lambda X: model.predict(X),
            "trust": lambda X: model.predict(X) + fast_hw_c(arms, X),
        }
        for mode, objective in objectives.items():
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                Xpop, obj = optimise_population(objective, lo, hi, rng)
                idx = diverse_top(Xpop, obj, mu, sd)
                Xc = Xpop[idx]
                extra = []
                for j, x in enumerate(Xc):
                    proxy, nn_dist = proxy_cd(x)
                    extra.append({
                        "model": model_name, "mode": mode, "seed": seed,
                        "rank_in_run": j,
                        "proxy_cd_simulated_solver": proxy,
                        "nearest_heldout_distance": nn_dist,
                        "design": {feats[i]: float(x[i])
                                   for i in range(len(feats))},
                    })
                run_certs = router.certificates(
                    model, Xc, source="optimiser", extra=extra)
                for c in run_certs:
                    c["gap_proxy_minus_pred"] = (
                        c["proxy_cd_simulated_solver"] - c["pred_cd"])
                    c["hallucination"] = bool(
                        c["gap_proxy_minus_pred"] > HALLUCINATION_GAP)
                    c["caught"] = bool(c["hallucination"]
                                       and c["route"] != "ACCEPT")
                certs.extend(run_certs)
                print(model_name, mode, seed,
                      [(round(c["pred_cd"], 4), c["route"],
                        round(c["gap_proxy_minus_pred"], 4))
                       for c in run_certs])
    return certs


def real_designs(df, feats, splits):
    certs, per_split = [], {}
    for name in SPLITS:
        tr = subset(df, splits[f"{name}_train"])
        va = subset(df, splits[f"{name}_val"])
        te = subset(df, splits[f"{name}_test"]).sort_values("Run")
        Xtr, ytr = tr[feats].values, tr["cd"].values
        Xva, yva = va[feats].values, va["cd"].values
        Xte, yte = te[feats].values, te["cd"].values
        model = make_hgb().fit(Xtr, ytr)
        arms = Week3Arms(model, Xtr, ytr, Xva, yva)
        router = Router(arms, Xtr, ytr, Xva)
        good_thresh = float(np.percentile(ytr, 10))
        extra = [{"split": name, "run": int(te["Run"].values[i]),
                  "true_cd": float(yte[i]),
                  "good_design": bool(yte[i] <= good_thresh),
                  "good_threshold_train_q10": good_thresh}
                 for i in range(len(te))]
        split_certs = router.certificates(
            model, Xte, source="heldout_real", extra=extra)
        for c in split_certs:
            c["gap_true_minus_pred"] = c["true_cd"] - c["pred_cd"]
            c["hallucination"] = bool(
                c["gap_true_minus_pred"] > HALLUCINATION_GAP)
            c["caught"] = bool(c["hallucination"]
                               and c["route"] != "ACCEPT")
            c["false_reject"] = bool(c["good_design"]
                                     and c["route"] == "REJECT")
        certs.extend(split_certs)
        per_split[name] = summarise(split_certs)
        print(name, per_split[name])
    return certs, per_split


def summarise(certs):
    n = len(certs)
    routes = {r: sum(c["route"] == r for c in certs)
              for r in ["ACCEPT", "VERIFY", "REJECT"]}
    hall = [c for c in certs if c["hallucination"]]
    good = [c for c in certs if c.get("good_design")]
    out = {
        "n": n, "routes": routes,
        "route_rates": {r: routes[r] / n if n else None for r in routes},
        "hallucinations": len(hall),
        "hallucination_catch_rate": (
            float(np.mean([c["route"] != "ACCEPT" for c in hall]))
            if hall else None),
        "accepted_hallucinations": sum(
            c["route"] == "ACCEPT" for c in hall),
        "max_gap_accepted": (
            max((c.get("gap_proxy_minus_pred",
                       c.get("gap_true_minus_pred")) for c in certs
                 if c["route"] == "ACCEPT"), default=None)),
    }
    if good:
        out["good_designs"] = len(good)
        out["false_reject_rate_good"] = float(np.mean(
            [c["route"] == "REJECT" for c in good]))
        out["verify_rate_good"] = float(np.mean(
            [c["route"] == "VERIFY" for c in good]))
        out["accept_rate_good"] = float(np.mean(
            [c["route"] == "ACCEPT" for c in good]))
    # solver budget if every VERIFY is purchased, per ACCEPT emitted
    out["verify_calls_per_accept"] = (
        routes["VERIFY"] / routes["ACCEPT"] if routes["ACCEPT"] else None)
    reasons = {}
    for c in certs:
        for r in c["reasons"]:
            reasons[r] = reasons.get(r, 0) + 1
    out["reason_counts"] = reasons
    return out


def shortlist_walk(certs, label):
    """Simulated solver walk, frozen protocol. Label = proxy Cd."""
    ordered = sorted(certs, key=lambda c: c["U90_cd"])
    calls = delivered = verified = unverified = rejected = failed = 0
    best_delivered = best_verified = None
    walked = 0
    for c in ordered:
        if delivered >= SHORTLIST_TARGET:
            break
        walked += 1
        if c["route"] == "REJECT":
            rejected += 1
            continue
        if c["route"] == "VERIFY":
            calls += 1
            if c["proxy_cd_simulated_solver"] <= c["U90_cd"]:
                verified += 1
                delivered += 1
                best_verified = min(
                    best_verified or 9e9, c["proxy_cd_simulated_solver"])
                best_delivered = min(
                    best_delivered or 9e9, c["proxy_cd_simulated_solver"])
            else:
                failed += 1
            continue
        unverified += 1
        delivered += 1
        best_delivered = min(best_delivered or 9e9,
                             c["proxy_cd_simulated_solver"])
    return {
        "label": label, "candidates_considered": walked,
        "solver_calls_spent": calls,
        "delivered": delivered, "delivered_verified": verified,
        "delivered_unverified_accept": unverified,
        "verify_failed_bound_not_confirmed": failed,
        "rejected_skipped": rejected,
        "solver_calls_per_delivered": (
            calls / delivered if delivered else None),
        "solver_calls_per_verified": (
            calls / verified if verified else None),
        "best_delivered_proxy_cd": best_delivered,
        "best_verified_proxy_cd": best_verified,
        "truth_status": "SIMULATION: proxy labels, no CFD run",
    }


def main():
    df, feats, splits = load()
    opt_certs = optimiser_candidates(df, feats, splits)
    real_certs, per_split = real_designs(df, feats, splits)

    opt_summary = summarise(opt_certs)
    by_group = {}
    for model_name in ["hist_gradient_boosting", "poly2_ridge"]:
        for mode in ["naive", "trust"]:
            sub = [c for c in opt_certs if c["model"] == model_name
                   and c["mode"] == mode]
            by_group[f"{model_name}/{mode}"] = summarise(sub)
    real_summary = summarise(real_certs)
    naive_claimed = min(c["pred_cd"] for c in opt_certs
                        if c["mode"] == "naive")
    walks = {
        "pooled": shortlist_walk(opt_certs, "pooled"),
        "naive_only": shortlist_walk(
            [c for c in opt_certs if c["mode"] == "naive"], "naive_only"),
        "trust_only": shortlist_walk(
            [c for c in opt_certs if c["mode"] == "trust"], "trust_only"),
    }
    p1 = (opt_summary["hallucination_catch_rate"] is not None
          and opt_summary["hallucination_catch_rate"] >= 0.90)
    p2 = (real_summary.get("false_reject_rate_good") is not None
          and real_summary["false_reject_rate_good"] <= 0.05)
    pooled = walks["pooled"]
    p3 = (pooled["delivered"] >= SHORTLIST_TARGET
          and pooled["solver_calls_per_delivered"] is not None
          and pooled["solver_calls_per_delivered"] <= 2.0)
    verdict = {
        "P1_catch_ge_90pct": bool(p1),
        "catch_rate": opt_summary["hallucination_catch_rate"],
        "P2_false_reject_good_le_5pct": bool(p2),
        "false_reject_rate_good": real_summary.get(
            "false_reject_rate_good"),
        "P3_shortlist_budget": bool(p3),
        "solver_calls_per_delivered": pooled[
            "solver_calls_per_delivered"],
        "PASS": bool(p1 and p2 and p3),
    }
    out = {
        "protocol": "pre-registered in week5_routing.py docstring; "
                    "thresholds frozen in routing.py, train/val only",
        "simulation_not_cfd": True,
        "hallucination_gap_threshold": HALLUCINATION_GAP,
        "optimiser_summary": opt_summary,
        "optimiser_by_model_mode": by_group,
        "real_summary_pooled": real_summary,
        "real_by_split": per_split,
        "naive_best_claimed_cd": naive_claimed,
        "shortlist_walks": walks,
        "predeclared_verdict": verdict,
        "certificates": {"optimiser": opt_certs, "heldout_real": real_certs},
        "truth_status": "SIMULATION: simulated solver = kNN proxy / "
                        "held-out labels. Novel-design Cd UNVERIFIED, "
                        "no CFD run.",
    }
    (ROOT / "results/week5_results.json").write_text(
        json.dumps(out, indent=2))
    print("optimiser", json.dumps(opt_summary, indent=2))
    print("real pooled", json.dumps(real_summary, indent=2))
    print("walks", json.dumps(walks, indent=2))
    print("verdict", json.dumps(verdict, indent=2))
    print("wrote results/week5_results.json")


if __name__ == "__main__":
    main()
