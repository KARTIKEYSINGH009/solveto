#!/usr/bin/env python3
"""Week 6 no-accept routing, DrivAerML. SIMULATION, NOT CFD.

PRE-REGISTERED PROTOCOL (written before any Week 6 result computed;
router v2 formulas frozen in routing.py RouterV2, thresholds fitted
train/val only; no test-set tuning, no threshold may move after
seeing outcomes).

Week 5 verdict being answered: catch 70.0% (bar 90), HGB trust
accepted 40/40, false-reject good 10.6% (bar 5). Week 6 applies
exactly the three post-hoc Week 5 hypotheses, pre-registered here:

  H1 Neighbour-label plausibility signal (not an objective
     component): plaus_gap = neighbour_cd - pred, neighbour_cd =
     inverse-distance-weighted true Cd of 5 nearest TRAIN designs
     (train-standardised, weights 1/(d+1e-9)). VERIFY if plaus_gap
     > val q90 of plaus_gap; REJECT if plaus_gap > 0.030
     (3x frozen hallucination gap). Thresholds train/val only.
  H2 No ACCEPT for novel optimiser candidates: VERIFY or REJECT
     only. ACCEPT remains only for held-out real designs, evaluated
     separately. Solver literally signs off every novel design.
  H3 Demote v1 R2/R3/R4 (off-manifold / disagreement-extreme /
     absurd width) from REJECT to VERIFY. REJECT only R1
     implausible claim (pred < train_min - 0.010) and R5 extreme
     plausibility gap (> 0.030).

Candidate sets: SAME as Week 5, loaded from
results/week5_results.json certificates (160 optimiser designs with
proxy labels, 438 held-out real design identities). Models/arms/
routers refitted deterministically on the same train/val; asserted
that refitted pred matches Week 5 certificate pred (atol 1e-6) for
optimiser candidates, else run invalid. Truth: kNN5 held-out proxy
(optimiser) / real held-out labels (real), labelled SIMULATION;
novel Cd UNVERIFIED, no CFD.

Definitions (frozen, same as Week 5 unless stated):
  Hallucination optimiser: proxy_cd - pred_cd > 0.010.
  Hallucination real: true_cd - pred_cd > 0.010.
  Catch: hallucination routed VERIFY or REJECT. NOTE pre-declared:
  for novel candidates catch is structural under H2 (no ACCEPT
  exists); P1 therefore tests the policy, not signal quality.
  Signal quality is read from secondary metrics: plausibility
  flag rates (V5/R5) per model/mode, REJECT-without-solver-spend
  rate, verify budget and wasted calls in the shortlist walk.
  Real good design: true_cd <= 10th pct of split train Cd.
  False reject: real good design routed REJECT.
  Shortlist walk: pooled optimiser candidates sorted by U90 asc;
  REJECT skip no cost; VERIFY spend 1 simulated solver call, label
  = proxy Cd, delivered-verified iff proxy <= U90 (bound
  confirmed), else not delivered, call spent and counted wasted
  (bound not confirmed; label still purchased = active-label
  value, reported separately as best label seen). Stop after 5
  delivered-verified or list exhausted. Naive-only and trust-only
  walks secondary. Also: calls spent up to and including delivery
  of the best verified design in the pooled walk (budget to
  deliver best verified), total calls, calls per delivered.
  Naive claimed reality: proxy Cd of the naive candidate with the
  lowest claimed pred (what the loudest naive claim actually was,
  simulated). Also reported: naive best claimed pred itself and
  best verified train Cd, neither is the P3 comparator.

Pass criteria (pre-declared, all three required for PASS):
  P1 optimiser hallucination catch rate >= 95%.
  P2 pooled false-reject rate on real good designs <= 5%.
  P3 at least 1 delivered-verified design and best
     solver-verified proxy Cd < naive claimed reality (proxy Cd
     of lowest-claimed naive candidate).
Anything else is FAIL, reported as fail with diagnosis. Secondary
reads cannot rescue the verdict.

Certificates: one JSON object per candidate in
results/week6_results.json with pred, U90, halfwidth, d5, sigma,
neighbour_train_cd, plausibility_gap, route, reasons, thresholds.

Data: Hugging Face neashton/drivaerml, CC BY-SA 4.0. Tabular only.
Simulated solver = held-out labels / kNN proxy. No CFD was run.
"""
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from week3_disagreement_floor import (
    ROOT, SPLITS, load, subset, make_hgb, Week3Arms,
)
from week5_routing import summarise, HALLUCINATION_GAP, SHORTLIST_TARGET
from routing import RouterV2

WEEK5 = json.loads((ROOT / "results/week5_results.json").read_text())


def optimiser_candidates(df, feats, splits):
    """Same 160 designs as Week 5, rerouted with RouterV2."""
    tr = subset(df, splits["full_train"])
    va = subset(df, splits["full_val"])
    Xtr, ytr = tr[feats].values, tr["cd"].values
    Xva, yva = va[feats].values, va["cd"].values
    makers = {"hist_gradient_boosting": make_hgb,
              "poly2_ridge": lambda: make_pipeline(
                  StandardScaler(),
                  PolynomialFeatures(2, include_bias=False),
                  Ridge(alpha=10.0))}
    fitted = {}
    for model_name, maker in makers.items():
        model = maker().fit(Xtr, ytr)
        arms = Week3Arms(model, Xtr, ytr, Xva, yva)
        fitted[model_name] = (model, RouterV2(arms, Xtr, ytr, Xva))
    certs = []
    for old in WEEK5["certificates"]["optimiser"]:
        model, router = fitted[old["model"]]
        x = np.array([[old["design"][f] for f in feats]])
        extra = [{k: old[k] for k in
                  ("model", "mode", "seed", "rank_in_run",
                   "proxy_cd_simulated_solver",
                   "nearest_heldout_distance", "design")}]
        extra[0]["week5_route"] = old["route"]
        c = router.certificates(model, x, source="optimiser",
                                extra=extra)[0]
        assert abs(c["pred_cd"] - old["pred_cd"]) < 1e-6, \
            ("pred mismatch vs week5", c["pred_cd"], old["pred_cd"])
        c["gap_proxy_minus_pred"] = (
            c["proxy_cd_simulated_solver"] - c["pred_cd"])
        c["hallucination"] = bool(
            c["gap_proxy_minus_pred"] > HALLUCINATION_GAP)
        c["caught"] = bool(c["hallucination"] and c["route"] != "ACCEPT")
        certs.append(c)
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
        router = RouterV2(arms, Xtr, ytr, Xva)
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


def shortlist_walk(certs, label):
    """Frozen Week 6 walk. No ACCEPT exists for novel candidates."""
    ordered = sorted(certs, key=lambda c: c["U90_cd"])
    calls = delivered = rejected = wasted = 0
    best_verified = None
    calls_at_best = None
    best_label_seen = None
    walked = 0
    for c in ordered:
        if delivered >= SHORTLIST_TARGET:
            break
        walked += 1
        if c["route"] == "REJECT":
            rejected += 1
            continue
        assert c["route"] == "VERIFY", c["route"]
        calls += 1
        proxy = c["proxy_cd_simulated_solver"]
        best_label_seen = min(best_label_seen or 9e9, proxy)
        if proxy <= c["U90_cd"]:
            delivered += 1
            if best_verified is None or proxy < best_verified:
                best_verified = proxy
                calls_at_best = calls
        else:
            wasted += 1
    return {
        "label": label, "candidates_considered": walked,
        "solver_calls_spent": calls,
        "delivered_verified": delivered,
        "delivered_unverified_accept": 0,
        "verify_wasted_bound_not_confirmed": wasted,
        "rejected_skipped_no_cost": rejected,
        "solver_calls_per_delivered": (
            calls / delivered if delivered else None),
        "calls_to_deliver_best_verified": calls_at_best,
        "best_verified_proxy_cd": best_verified,
        "best_label_seen_proxy_cd": best_label_seen,
        "truth_status": "SIMULATION: proxy labels, no CFD run",
    }


def plausibility_read(certs):
    out = {}
    for model_name in ["hist_gradient_boosting", "poly2_ridge"]:
        for mode in ["naive", "trust"]:
            sub = [c for c in certs if c["model"] == model_name
                   and c["mode"] == mode]
            gaps = [c["plausibility_gap_neighbour_minus_pred"]
                    for c in sub]
            out[f"{model_name}/{mode}"] = {
                "n": len(sub),
                "mean_plausibility_gap": float(np.mean(gaps)),
                "median_plausibility_gap": float(np.median(gaps)),
                "V5_flag_rate": float(np.mean([
                    "V5_neighbour_plausibility_gap" in c["reasons"]
                    for c in sub])),
                "R5_reject_rate": float(np.mean([
                    "R5_extreme_plausibility_gap" in c["reasons"]
                    for c in sub])),
                "reject_rate_no_solver_spend": float(np.mean([
                    c["route"] == "REJECT" for c in sub])),
                "mean_proxy_gap": float(np.mean(
                    [c["gap_proxy_minus_pred"] for c in sub])),
            }
    return out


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
    naive = [c for c in opt_certs if c["mode"] == "naive"]
    naive_best = min(naive, key=lambda c: c["pred_cd"])
    walks = {
        "pooled": shortlist_walk(opt_certs, "pooled"),
        "naive_only": shortlist_walk(naive, "naive_only"),
        "trust_only": shortlist_walk(
            [c for c in opt_certs if c["mode"] == "trust"], "trust_only"),
    }
    pooled = walks["pooled"]
    p1 = (opt_summary["hallucination_catch_rate"] is not None
          and opt_summary["hallucination_catch_rate"] >= 0.95)
    p2 = (real_summary.get("false_reject_rate_good") is not None
          and real_summary["false_reject_rate_good"] <= 0.05)
    p3 = (pooled["delivered_verified"] >= 1
          and pooled["best_verified_proxy_cd"] is not None
          and pooled["best_verified_proxy_cd"]
          < naive_best["proxy_cd_simulated_solver"])
    verdict = {
        "P1_catch_ge_95pct": bool(p1),
        "catch_rate": opt_summary["hallucination_catch_rate"],
        "catch_is_structural_no_accept": True,
        "P2_false_reject_good_le_5pct": bool(p2),
        "false_reject_rate_good": real_summary.get(
            "false_reject_rate_good"),
        "P3_best_verified_beats_naive_claimed_reality": bool(p3),
        "best_verified_proxy_cd": pooled["best_verified_proxy_cd"],
        "naive_best_claimed_pred_cd": naive_best["pred_cd"],
        "naive_claimed_reality_proxy_cd":
            naive_best["proxy_cd_simulated_solver"],
        "PASS": bool(p1 and p2 and p3),
    }
    out = {
        "protocol": "pre-registered in week6_no_accept_routing.py "
                    "docstring; RouterV2 formulas frozen in routing.py, "
                    "thresholds train/val only; same candidate sets "
                    "as Week 5",
        "simulation_not_cfd": True,
        "hallucination_gap_threshold": HALLUCINATION_GAP,
        "optimiser_summary": opt_summary,
        "optimiser_by_model_mode": by_group,
        "plausibility_signal_by_model_mode": plausibility_read(opt_certs),
        "real_summary_pooled": real_summary,
        "real_by_split": per_split,
        "naive_best_claimed_cd": naive_best["pred_cd"],
        "naive_claimed_reality_proxy_cd":
            naive_best["proxy_cd_simulated_solver"],
        "shortlist_walks": walks,
        "predeclared_verdict": verdict,
        "certificates": {"optimiser": opt_certs,
                         "heldout_real": real_certs},
        "truth_status": "SIMULATION: simulated solver = kNN proxy / "
                        "held-out labels. Novel-design Cd UNVERIFIED, "
                        "no CFD run.",
    }
    (ROOT / "results/week6_results.json").write_text(
        json.dumps(out, indent=2))
    print("optimiser", json.dumps(opt_summary, indent=2))
    print("by group", json.dumps(by_group, indent=2))
    print("plausibility", json.dumps(
        out["plausibility_signal_by_model_mode"], indent=2))
    print("real pooled", json.dumps(real_summary, indent=2))
    print("walks", json.dumps(walks, indent=2))
    print("verdict", json.dumps(verdict, indent=2))
    print("wrote results/week6_results.json")


if __name__ == "__main__":
    main()
