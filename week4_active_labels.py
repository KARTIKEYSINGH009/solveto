#!/usr/bin/env python3
"""Week 4 simulated active-label test, DrivAerML. SIMULATION, NOT CFD.

PRE-REGISTERED PROTOCOL (written before any Week 4 result was computed).

Question: do a handful of solver labels inside the shifted regime fix
what variance-side conformal could not (Week 3 arm C: low_drag 62.9%,
high_drag 76.3%, geometry 91.8%, rear_separation 97.9%, gate 80%)?

Simulation design, leakage control (critical):
  For each official split, its TEST set is deterministically divided
  BEFORE any selection or result: run ids sorted, permuted with
  numpy default_rng(42), first ceil(n/2) = candidate POOL, rest = EVAL.
  Pool labels are hidden except the budgeted labels an arm purchases.
  EVAL labels are never used for selection, calibration, bias
  correction, or retraining; eval is touched only to score coverage.
  Pool/eval sizes are reported per split. Purchased pool labels stand
  in for solver (OpenFOAM) labels: this is a SIMULATION of active
  learning using existing held-out CFD labels, not new CFD.

Selection (frozen score from the initial Week 3 arm C model, nested
budgets 5/10/15/20, i.e. rounds of 5):
  active : top-k pool points by initial half-width hw_C(x)
           (disagreement uncertainty + floor + distance penalty:
           uncertainty/boundary selection).
  random : nested random k, default_rng(123) permutation of pool,
           same budgets. Control for "any regime labels help".

Arms (per split, selection, budget; all reported, no cherry-picking):
  0 baseline_C   : Week 3 arm C, no purchased labels (eval subset).
  1 centre       : pred' = pred - mean(pred - y) over purchased labels
                   (regime bias correction), hw_C unchanged.
  2 recal        : q_dis recalibrated on val + purchased residuals
                   (normalized scores, original model), floor and
                   distance penalty unchanged, centre unchanged.
  3 centre_recal : centre correction, then q_dis recalibrated on
                   val + purchased centre-corrected residuals.
  4 retrain      : HGB + zoo retrained on train + purchased labels,
                   arm C recalibrated on val only (new model).
  5 combined     : PRIMARY ARM. Retrain on train + purchased, then
                   q_dis recalibrated on val + purchased residuals
                   of the retrained model. Purchased residuals are
                   in-sample for the retrained model; this optimism
                   is stated, and arm 4 is the clean retrain read.

Metrics: coverage at nominal 90% and mean half-width on EVAL only,
per split/arm/selection/budget. Absurd width > 0.025 Cd.
Success (pre-declared): primary arm 5 combined, active selection,
budget <= 20, low_drag EVAL coverage >= 80% at mean half-width
<= 0.025, AND beats random control (same arm/budget) by >= 5pp.
Near-success: >= 75% and beats random by >= 5pp. Anything else is
FAIL and the verdict is pivot to benchmark/expose, drop the
trust-region claim. Secondary arms are reported but cannot rescue
the verdict by cherry-picking; if only a secondary arm passes, that
is a Week 5 hypothesis, not a pass.

Optimiser after active loop (full-train models, HGB and poly2):
  Purchase 20 labels from the low_drag POOL by hw_C under the full
  model (active) vs 20 random pool labels (seed 123) vs none.
  Retrain main model + zoo on full_train + purchased, arm C
  recalibrated on full_val, minimise U90_C with the Weeks 1-3
  search budget. kNN proxy uses held-out designs excluding
  full_train and excluding purchased designs. Claimed/proxy/veto/
  gap reported. Novel-design truth UNVERIFIED, proxy only, no CFD.

Data: Hugging Face neashton/drivaerml, CC BY-SA 4.0. Tabular only.
"""
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from week3_disagreement_floor import (
    ROOT, SEED, EPS, ABSURD_HALFWIDTH, SPLITS, BEST_TRUE_CD,
    load, subset, make_hgb, conformal_q, Week3Arms, optimise,
)

BUDGETS = [5, 10, 15, 20]
ARMS = ["baseline_C", "centre", "recal", "centre_recal", "retrain", "combined"]


def pool_eval_split(test_runs):
    """Deterministic pool/eval division, fixed before any result."""
    runs = np.array(sorted(test_runs))
    perm = np.random.default_rng(SEED).permutation(len(runs))
    shuffled = runs[perm]
    n_pool = (len(runs) + 1) // 2
    return sorted(shuffled[:n_pool].tolist()), sorted(shuffled[n_pool:].tolist())


class ArmC:
    """Week 3 arm C predictor wrapper around a fitted Week3Arms."""

    def __init__(self, model, arms, centre_shift=0.0, q_dis=None):
        self.model, self.arms = model, arms
        self.centre_shift = centre_shift  # subtracted from pred
        self.q_dis = arms.q_dis if q_dis is None else q_dis

    def predict(self, X):
        return self.model.predict(X) - self.centre_shift

    def halfwidth(self, X):
        sig = self.arms.sigma_dis(X)
        hw = np.maximum(self.q_dis * (sig + EPS), self.arms.floor)
        return hw + self.arms.dist_penalty(X)


def build_arms(Xtr, ytr, Xva, yva, Xbuy, ybuy):
    """Return dict arm -> ArmC for one purchased label set."""
    base_model = make_hgb().fit(Xtr, ytr)
    base = Week3Arms(base_model, Xtr, ytr, Xva, yva)
    out = {"baseline_C": ArmC(base_model, base)}
    if len(ybuy) == 0:
        return out, base
    bias = float(np.mean(base_model.predict(Xbuy) - ybuy))  # pred - true
    resid_va = yva - base_model.predict(Xva)
    resid_buy = ybuy - base_model.predict(Xbuy)
    sig_va, sig_buy = base.sigma_dis(Xva), base.sigma_dis(Xbuy)
    q_recal = conformal_q(np.concatenate([
        np.abs(resid_va) / (sig_va + EPS),
        np.abs(resid_buy) / (sig_buy + EPS)]))
    # centre-corrected residuals: resid' = y - (pred - bias) = resid + bias
    q_centre_recal = conformal_q(np.concatenate([
        np.abs(resid_va + bias) / (sig_va + EPS),
        np.abs(resid_buy + bias) / (sig_buy + EPS)]))
    out["centre"] = ArmC(base_model, base, centre_shift=bias)
    out["recal"] = ArmC(base_model, base, q_dis=q_recal)
    out["centre_recal"] = ArmC(base_model, base, centre_shift=bias,
                               q_dis=q_centre_recal)
    # retrain on train + purchased
    Xall = np.vstack([Xtr, Xbuy]); yall = np.concatenate([ytr, ybuy])
    re_model = make_hgb().fit(Xall, yall)
    re_arms = Week3Arms(re_model, Xall, yall, Xva, yva)
    out["retrain"] = ArmC(re_model, re_arms)
    resid_va_re = yva - re_model.predict(Xva)
    resid_buy_re = ybuy - re_model.predict(Xbuy)  # in-sample, stated
    q_combined = conformal_q(np.concatenate([
        np.abs(resid_va_re) / (re_arms.sigma_dis(Xva) + EPS),
        np.abs(resid_buy_re) / (re_arms.sigma_dis(Xbuy) + EPS)]))
    out["combined"] = ArmC(re_model, re_arms, q_dis=q_combined)
    return out, base


def score(arm_c, Xev, yev):
    pred = arm_c.predict(Xev)
    hw = arm_c.halfwidth(Xev)
    covered = np.abs(yev - pred) <= hw
    vetoed, _ = arm_c.arms.veto(Xev, hw)
    return {"coverage": float(covered.mean()),
            "mean_halfwidth": float(hw.mean()),
            "eval_bias_pred_minus_true": float(np.mean(pred - yev)),
            "eval_mae": float(np.abs(yev - pred).mean()),
            "veto_rate": float(vetoed.mean()),
            "gate_pass": bool(covered.mean() >= 0.80
                              and hw.mean() <= ABSURD_HALFWIDTH)}


def evaluate_split(df, feats, splits, name):
    tr = subset(df, splits[f"{name}_train"])
    va = subset(df, splits[f"{name}_val"])
    pool_runs, eval_runs = pool_eval_split(splits[f"{name}_test"])
    pool = subset(df, pool_runs).sort_values("Run")
    ev = subset(df, eval_runs)
    Xtr, ytr = tr[feats].values, tr["cd"].values
    Xva, yva = va[feats].values, va["cd"].values
    Xpool, ypool = pool[feats].values, pool["cd"].values
    Xev, yev = ev[feats].values, ev["cd"].values
    assert not set(pool_runs) & set(eval_runs), "pool/eval overlap"
    # frozen selection scores from initial arm C
    init_model = make_hgb().fit(Xtr, ytr)
    init_arms = Week3Arms(init_model, Xtr, ytr, Xva, yva)
    hw_pool = ArmC(init_model, init_arms).halfwidth(Xpool)
    active_order = np.argsort(-hw_pool)
    random_order = np.random.default_rng(123).permutation(len(pool))
    out = {"train_n": len(tr), "val_n": len(va),
           "pool_n": len(pool), "eval_n": len(ev),
           "pool_runs": pool_runs, "eval_runs": eval_runs,
           "selections": {}}
    for sel_name, order in [("active", active_order), ("random", random_order)]:
        out["selections"][sel_name] = {}
        for budget in BUDGETS:
            idx = order[:budget]
            arms, _ = build_arms(Xtr, ytr, Xva, yva, Xpool[idx], ypool[idx])
            res = {a: score(c, Xev, yev) for a, c in arms.items()}
            out["selections"][sel_name][str(budget)] = {
                "purchased_runs": sorted(pool["Run"].values[idx].tolist()),
                "arms": res}
            print(name, sel_name, budget,
                  {a: (round(v["coverage"], 3), round(v["mean_halfwidth"], 4))
                   for a, v in res.items()})
    return out


def optimiser_after_active(df, feats, splits):
    tr = subset(df, splits["full_train"])
    va = subset(df, splits["full_val"])
    Xtr, ytr = tr[feats].values, tr["cd"].values
    Xva, yva = va[feats].values, va["cd"].values
    lo, hi = Xtr.min(0), Xtr.max(0)
    pool_runs, _ = pool_eval_split(splits["low_drag_test"])
    pool = subset(df, pool_runs).sort_values("Run")
    Xpool, ypool = pool[feats].values, pool["cd"].values
    init_model = make_hgb().fit(Xtr, ytr)
    init_arms = Week3Arms(init_model, Xtr, ytr, Xva, yva)
    hw_pool = ArmC(init_model, init_arms).halfwidth(Xpool)
    active_idx = np.argsort(-hw_pool)[:20]
    random_idx = np.random.default_rng(123).permutation(len(pool))[:20]
    held_runs = set(splits["full_test"])
    for s in ["geometry", "high_drag", "low_drag", "rear_separation"]:
        held_runs |= set(splits[f"{s}_test"])
    mu, sd = Xtr.mean(0), Xtr.std(0)
    makers = {"hist_gradient_boosting": make_hgb,
              "poly2_ridge": lambda: make_pipeline(
                  StandardScaler(), PolynomialFeatures(2, include_bias=False),
                  Ridge(alpha=10.0))}
    out = {}
    for model_name, maker in makers.items():
        out[model_name] = {}
        for cond, idx in [("none", np.array([], dtype=int)),
                          ("active20", active_idx), ("random20", random_idx)]:
            Xall = np.vstack([Xtr, Xpool[idx]]) if len(idx) else Xtr
            yall = np.concatenate([ytr, ypool[idx]]) if len(idx) else ytr
            model = maker().fit(Xall, yall)
            arms = Week3Arms(model, Xall, yall, Xva, yva)
            arm_c = ArmC(model, arms)
            purchased = set(pool["Run"].values[idx].tolist()) if len(idx) else set()
            held = subset(df, sorted(held_runs - set(splits["full_train"])
                                     - purchased))
            Zh = (held[feats].values - mu) / sd

            def objective(X):
                hw = np.empty(len(X))
                for i in range(0, len(X), 5000):
                    hw[i:i + 5000] = arm_c.halfwidth(X[i:i + 5000])
                return model.predict(X) + hw

            rng = np.random.default_rng(SEED)
            x, _ = optimise(objective, lo, hi, rng)
            x2 = x.reshape(1, -1)
            pred = float(model.predict(x2)[0])
            hw = float(arm_c.halfwidth(x2)[0])
            vetoed, d5 = arms.veto(x2, np.array([hw]))
            d_h = np.sqrt(((Zh - (x - mu) / sd) ** 2).sum(axis=1))
            k = np.argsort(d_h)[:5]
            w = 1.0 / (d_h[k] + 1e-9)
            proxy = float(np.average(held["cd"].values[k], weights=w))
            out[model_name][cond] = {
                "purchased_runs": sorted(purchased),
                "claimed_cd_pred": pred, "halfwidth_C": hw,
                "U90_C": pred + hw, "d5": float(d5[0]),
                "veto_flagged": bool(vetoed[0]),
                "claimed_below_best_true_cd": bool(pred < BEST_TRUE_CD),
                "knn5_heldout_proxy_cd": proxy,
                "gap_proxy_minus_claimed": proxy - pred,
                "proxy_inside_interval": bool(abs(proxy - pred) <= hw),
                "design": {feats[i]: float(x[i]) for i in range(len(feats))}}
            print(model_name, cond, "claimed", round(pred, 5),
                  "hw", round(hw, 5), "veto", bool(vetoed[0]),
                  "proxy", round(proxy, 5), "gap", round(proxy - pred, 5))
    out["truth_status"] = ("SIMULATION: purchased labels are existing "
                           "held-out CFD labels, no new CFD run. Novel "
                           "design truth UNVERIFIED, kNN proxy only.")
    return out


def main():
    df, feats, splits = load()
    out = {"protocol": "pre-registered in week4_active_labels.py docstring",
           "simulation_not_cfd": True, "nominal_level": 0.90,
           "budgets": BUDGETS, "primary_arm": "combined",
           "absurd_halfwidth_threshold": ABSURD_HALFWIDTH, "splits": {}}
    for name in SPLITS:
        out["splits"][name] = evaluate_split(df, feats, splits, name)
    # pre-declared success read, primary arm only
    verdict = {"success": False, "near_success": False, "detail": {}}
    for budget in BUDGETS:
        a = out["splits"]["low_drag"]["selections"]["active"][str(budget)]["arms"]["combined"]
        r = out["splits"]["low_drag"]["selections"]["random"][str(budget)]["arms"]["combined"]
        ok = (a["coverage"] >= 0.80 and a["mean_halfwidth"] <= ABSURD_HALFWIDTH
              and a["coverage"] - r["coverage"] >= 0.05)
        near = (a["coverage"] >= 0.75 and a["mean_halfwidth"] <= ABSURD_HALFWIDTH
                and a["coverage"] - r["coverage"] >= 0.05)
        verdict["detail"][str(budget)] = {
            "active_combined_coverage": a["coverage"],
            "active_combined_halfwidth": a["mean_halfwidth"],
            "random_combined_coverage": r["coverage"],
            "beats_random_pp": 100 * (a["coverage"] - r["coverage"]),
            "success": bool(ok), "near_success": bool(near)}
        verdict["success"] |= bool(ok)
        verdict["near_success"] |= bool(near)
    out["predeclared_verdict"] = verdict
    print("Pre-declared verdict:", json.dumps(verdict, indent=2))
    out["optimiser_after_active"] = optimiser_after_active(df, feats, splits)
    (ROOT / "results/week4_results.json").write_text(json.dumps(out, indent=2))
    print("wrote results/week4_results.json")


if __name__ == "__main__":
    main()
