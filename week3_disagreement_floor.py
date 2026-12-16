#!/usr/bin/env python3
"""Week 3 disagreement + floor + distance-penalty conformal fix, DrivAerML.

PRE-REGISTERED PROTOCOL (written before any Week 3 result was computed;
no test-set tuning, calibration uses train/val only, every arm reported.
Arm A hypothesis comes from Week 2 exploratory analysis, acknowledged:
disagreement sigma was seen post-hoc in Week 2, so Week 3 is a
confirmation run with constants frozen here, not a blind discovery.)

Surrogate: same HistGradientBoosting as Weeks 1-2, retrained per official
split on that split's train set. Nominal level 90% (alpha=0.10).
Features standardised with train mean/std for distance computations.

Model zoo for disagreement (all trained on split train only):
  HGB (same as surrogate), ExtraTrees(500, seed 42), Ridge(alpha=1.0,
  standardised), Poly2Ridge (standardised, degree-2, Ridge alpha=10).
  sigma_dis(x) = population std of the 4 zoo predictions at x.
  eps = 0.002 (same constant as Week 2 normalized conformal).

Arms (all constants fixed here, none chosen from test results):
  A disagreement        : normalized conformal, score |r|/(sigma_dis+eps),
                          q90 calibrated on val. hw = q*(sigma_dis+eps).
  B disagreement+floor  : hw = max(hw_A, floor), where floor = baseline
                          split-conformal q90 of |val residuals| (constant
                          per split, val-derived, NOT learned per-x, so an
                          optimiser cannot shrink below it).
  C B+distance penalty  : hw = hw_B + LAMBDA * max(0, d5(x)-median_val_d5),
                          LAMBDA = 0.005 Cd per standardised d5 unit,
                          d5 = mean distance to 5 nearest train points.
                          Deterministic, non-learned. In optimisation this
                          penalty sits INSIDE the U90 objective.
  D one-sided upper     : score (y-pred)/(sigma_dis+eps) on val, q90
                          one-sided; upper margin = max(q*(sigma_dis+eps),
                          floor). Coverage = P(true <= pred + margin).
                          This is the direction that matters for drag
                          optimisation (underprediction is dangerous;
                          overprediction is conservative).

Reference (not an arm): Week 2 baseline split conformal recomputed for
context. Veto unchanged from Week 2: d5 > train LOO 95th percentile OR
half-width > 0.025. Absurd width: mean half-width > 0.025 Cd.

Success criteria (pre-declared):
  - Material progress: low_drag coverage >= 59.5% (Week 2 best 49.5% + 10pp)
    on arm B or C at mean half-width <= 0.025. Day-30 gate remains >= 80%
    on low_drag AND rear_separation; material progress is not a pass.
  - Optimiser: trust-C proxy gap smaller than Week 2 trust gaps
    (HGB +0.0284, poly2 +0.0393), half-width at optimum >= floor
    (no collapse), and claimed Cd not below best true Cd in dataset
    (0.2370) without veto flag.

Trust-region optimisation: minimise U90_C(x) = pred(x) + hw_C(x) inside
full-train bounds, same random-search+mutation budget as Weeks 1-2, for
HGB and poly2_ridge main models (zoo disagreement sigma in all cases).
Compared against naive minimisation of pred(x). Reported: claimed Cd,
U90, half-width, sigma_dis, floor, distance penalty, d5, veto flag,
kNN held-out proxy Cd, gap. Novel-design truth UNVERIFIED (no CFD).

Data: Hugging Face neashton/drivaerml, CC BY-SA 4.0. Tabular CSVs only.
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).parent
SEED = 42
ALPHA = 0.10
EPS = 0.002
LAMBDA_DIST = 0.005
ABSURD_HALFWIDTH = 0.025
SPLITS = ["full", "geometry", "high_drag", "low_drag", "rear_separation"]
BEST_TRUE_CD = 0.2370


def load():
    geo = pd.read_csv(ROOT / "data/geo_parameters_all.csv")
    geo.columns = [c.strip() for c in geo.columns]
    force = pd.read_csv(ROOT / "data/force_mom_all.csv")
    df = geo.merge(force, left_on="Run", right_on="run", how="inner")
    feats = [c for c in geo.columns if c != "Run"]
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    splits = {k: [int(s.split("_")[1]) for s in v] for k, v in manifest.items()}
    return df, feats, splits


def subset(df, runs):
    return df[df["Run"].isin(runs)].copy()


def make_hgb():
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, max_depth=None,
        min_samples_leaf=5, l2_regularization=0.1, random_state=SEED)


def make_zoo():
    return {
        "hgb": make_hgb(),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=500, random_state=SEED, n_jobs=-1),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "poly2_ridge": make_pipeline(
            StandardScaler(), PolynomialFeatures(2, include_bias=False),
            Ridge(alpha=10.0)),
    }


def conformal_q(scores, alpha=ALPHA):
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1])


def d5_to(Zref, Z, exclude_self=False):
    out = np.empty(len(Z))
    for i in range(len(Z)):
        d = np.sqrt(((Zref - Z[i]) ** 2).sum(axis=1))
        if exclude_self:
            d[i] = np.inf
        out[i] = np.sort(d)[:5].mean()
    return out


class Week3Arms:
    """Fit arms A-D on train+val for a given main model; predict widths."""

    def __init__(self, model, Xtr, ytr, Xva, yva):
        self.model = model
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0)
        self.Ztr = (Xtr - self.mu) / self.sd
        self.Zva = (Xva - self.mu) / self.sd
        self.zoo = {k: m.fit(Xtr, ytr) for k, m in make_zoo().items()}
        resid_va = yva - model.predict(Xva)
        self.floor = conformal_q(np.abs(resid_va))  # baseline q90, constant
        sig_va = self.sigma_dis(Xva)
        self.q_dis = conformal_q(np.abs(resid_va) / (sig_va + EPS))
        self.q_upper = conformal_q(resid_va / (sig_va + EPS))  # one-sided
        self.med_val_d5 = float(np.median(d5_to(self.Ztr, self.Zva)))
        self.veto_d5 = float(np.percentile(
            d5_to(self.Ztr, self.Ztr, exclude_self=True), 95))

    def sigma_dis(self, X):
        preds = np.column_stack([m.predict(X) for m in self.zoo.values()])
        return preds.std(axis=1)  # population std across zoo

    def dist_penalty(self, X):
        Z = (X - self.mu) / self.sd
        return LAMBDA_DIST * np.maximum(0.0, d5_to(self.Ztr, Z) - self.med_val_d5)

    def halfwidths(self, X):
        sig = self.sigma_dis(X)
        hw_a = self.q_dis * (sig + EPS)
        hw_b = np.maximum(hw_a, self.floor)
        hw_c = hw_b + self.dist_penalty(X)
        margin_d = np.maximum(self.q_upper * (sig + EPS), self.floor)
        return {"A_disagreement": hw_a, "B_disagreement_floor": hw_b,
                "C_floor_distance": hw_c, "D_one_sided_upper": margin_d}

    def veto(self, X, halfwidth):
        Z = (X - self.mu) / self.sd
        d5 = d5_to(self.Ztr, Z)
        return (d5 > self.veto_d5) | (halfwidth > ABSURD_HALFWIDTH), d5


def evaluate_split(df, feats, splits, name):
    tr = subset(df, splits[f"{name}_train"])
    va = subset(df, splits[f"{name}_val"])
    te = subset(df, splits[f"{name}_test"])
    Xtr, ytr = tr[feats].values, tr["cd"].values
    Xva, yva = va[feats].values, va["cd"].values
    Xte, yte = te[feats].values, te["cd"].values
    model = make_hgb().fit(Xtr, ytr)
    arms = Week3Arms(model, Xtr, ytr, Xva, yva)
    pred = model.predict(Xte)
    resid = yte - pred
    out = {"train_n": len(tr), "val_n": len(va), "test_n": len(te),
           "test_mae": float(np.abs(resid).mean()),
           "test_bias_pred_minus_true": float(np.mean(pred - yte)),
           "floor_baseline_q90": arms.floor,
           "median_val_d5": arms.med_val_d5,
           "veto_d5_threshold": arms.veto_d5,
           "mean_sigma_dis_test": float(arms.sigma_dis(Xte).mean()),
           "reference_baseline": {
               "coverage": float((np.abs(resid) <= arms.floor).mean()),
               "mean_halfwidth": arms.floor},
           "arms": {}}
    for arm, hw in arms.halfwidths(Xte).items():
        if arm.startswith("D_"):
            covered = resid <= hw  # one-sided: true <= pred + margin
        else:
            covered = np.abs(resid) <= hw
        vetoed, _ = arms.veto(Xte, hw)
        acc = ~vetoed
        out["arms"][arm] = {
            "coverage": float(covered.mean()),
            "mean_halfwidth": float(hw.mean()),
            "median_halfwidth": float(np.median(hw)),
            "max_halfwidth": float(hw.max()),
            "veto_rate": float(vetoed.mean()),
            "coverage_accepted_only": float(covered[acc].mean()) if acc.any() else None,
            "gate_pass": bool(covered.mean() >= 0.80
                              and hw.mean() <= ABSURD_HALFWIDTH),
        }
    print(name, "MAE", round(out["test_mae"], 5),
          "bias", round(out["test_bias_pred_minus_true"], 5),
          {a: (round(v["coverage"], 3), round(v["mean_halfwidth"], 4))
           for a, v in out["arms"].items()})
    return out


def optimise(objective, lo, hi, rng):
    """Weeks 1-2 budget: 200k uniform + 3 mutation rounds of 50k."""
    X = rng.uniform(lo, hi, size=(200_000, len(lo)))
    for scale in [0.10, 0.03, 0.01]:
        p = objective(X)
        elite = X[np.argsort(p)[:200]]
        X = np.clip(elite[rng.integers(0, 200, 50_000)]
                    + rng.normal(0, scale * (hi - lo), size=(50_000, len(lo))),
                    lo, hi)
    p = objective(X)
    i = int(np.argmin(p))
    return X[i], float(p[i])


def trust_region_attack(df, feats, splits):
    tr = subset(df, splits["full_train"])
    va = subset(df, splits["full_val"])
    Xtr, ytr = tr[feats].values, tr["cd"].values
    Xva, yva = va[feats].values, va["cd"].values
    lo, hi = Xtr.min(0), Xtr.max(0)
    held_runs = set(splits["full_test"])
    for s in ["geometry", "high_drag", "low_drag", "rear_separation"]:
        held_runs |= set(splits[f"{s}_test"])
    held = subset(df, sorted(held_runs - set(splits["full_train"])))
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Zh = (held[feats].values - mu) / sd
    models = {"hist_gradient_boosting": make_hgb(),
              "poly2_ridge": make_pipeline(
                  StandardScaler(), PolynomialFeatures(2, include_bias=False),
                  Ridge(alpha=10.0))}
    out = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        arms = Week3Arms(model, Xtr, ytr, Xva, yva)

        def hw_c_fast(X):
            # d5 on 50k batches: chunk to bound memory/time.
            hw = np.empty(len(X))
            for i in range(0, len(X), 5000):
                hw[i:i + 5000] = arms.halfwidths(X[i:i + 5000])["C_floor_distance"]
            return hw

        rng = np.random.default_rng(SEED)
        results = {}
        for mode, obj in [
            ("naive_pred_only", lambda X: model.predict(X)),
            ("trust_U90_C", lambda X: model.predict(X) + hw_c_fast(X)),
        ]:
            x, obj_val = optimise(obj, lo, hi, rng)
            x2 = x.reshape(1, -1)
            pred = float(model.predict(x2)[0])
            hw = float(arms.halfwidths(x2)["C_floor_distance"][0])
            sig = float(arms.sigma_dis(x2)[0])
            pen = float(arms.dist_penalty(x2)[0])
            vetoed, d5 = arms.veto(x2, np.array([hw]))
            d_h = np.sqrt(((Zh - (x - mu) / sd) ** 2).sum(axis=1))
            k = np.argsort(d_h)[:5]
            w = 1.0 / (d_h[k] + 1e-9)
            proxy = float(np.average(held["cd"].values[k], weights=w))
            results[mode] = {
                "objective_value": obj_val,
                "claimed_cd_pred": pred,
                "halfwidth_C": hw,
                "sigma_dis_at_optimum": sig,
                "floor": arms.floor,
                "distance_penalty_at_optimum": pen,
                "halfwidth_collapsed_below_floor": bool(hw < arms.floor - 1e-12),
                "U90_C": pred + hw,
                "d5_distance_to_train": float(d5[0]),
                "veto_flagged": bool(vetoed[0]),
                "claimed_below_best_true_cd": bool(pred < BEST_TRUE_CD),
                "nearest_heldout_distance": float(d_h.min()),
                "knn5_heldout_proxy_cd": proxy,
                "gap_proxy_minus_claimed": proxy - pred,
                "proxy_inside_interval": bool(abs(proxy - pred) <= hw),
                "design": {feats[i]: float(x[i]) for i in range(len(feats))},
            }
            print(name, mode, "claimed", round(pred, 5), "U90_C",
                  round(pred + hw, 5), "hw", round(hw, 5),
                  "sig", round(sig, 5), "pen", round(pen, 5),
                  "d5", round(float(d5[0]), 2), "veto", bool(vetoed[0]),
                  "proxy", round(proxy, 5))
        out[name] = results
    out["truth_status"] = ("UNVERIFIED: novel designs, no CFD run. kNN "
                           "held-out values are proxies, not truth.")
    return out


def main():
    df, feats, splits = load()
    out = {"protocol": "pre-registered in week3_disagreement_floor.py docstring",
           "nominal_level": 0.90, "lambda_dist": LAMBDA_DIST, "eps": EPS,
           "absurd_halfwidth_threshold": ABSURD_HALFWIDTH, "splits": {}}
    for name in SPLITS:
        out["splits"][name] = evaluate_split(df, feats, splits, name)
    gate, material = {}, {}
    for arm in out["splits"]["low_drag"]["arms"]:
        gate[arm] = bool(
            out["splits"]["low_drag"]["arms"][arm]["gate_pass"]
            and out["splits"]["rear_separation"]["arms"][arm]["gate_pass"])
        material[arm] = bool(
            out["splits"]["low_drag"]["arms"][arm]["coverage"] >= 0.595
            and out["splits"]["low_drag"]["arms"][arm]["mean_halfwidth"]
            <= ABSURD_HALFWIDTH)
    out["day30_gate_by_arm"] = gate
    out["material_progress_low_drag_by_arm"] = material
    print("Day-30 gate by arm:", gate)
    print("Material progress (low_drag >=59.5% sane width):", material)
    out["trust_region_attack"] = trust_region_attack(df, feats, splits)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/week3_results.json").write_text(json.dumps(out, indent=2))
    print("wrote results/week3_results.json")


if __name__ == "__main__":
    main()
