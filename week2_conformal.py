#!/usr/bin/env python3
"""Week 2 conformal fix on DrivAerML tabular data.

PRE-REGISTERED PROTOCOL (written before any Week 2 result was computed;
no test-set tuning, calibration uses train/val only, every arm reported):

Surrogate: same HistGradientBoosting as Week 1, retrained per official
split on that split's train set. Nominal level 90% (alpha=0.10).
Features standardised with train mean/std for all distance computations.

Arms (all constants fixed here, none chosen from test results):
  A baseline_split      : Week 1 split conformal, q90 of |val residuals|.
  B normalized          : score |r| / (sigma(x) + 0.002), sigma = HGB
                          regressor on out-of-fold |residuals| within train
                          (5-fold, seed 42). Calibrated on val scores.
  C localized_knn       : per-test weighted 90% quantile of val |residuals|,
                          weights exp(-d^2 / (2 h^2)) in standardised space,
                          h = median val-to-val nearest-neighbour distance.
  D distance_scaled     : q90 * clip(d5(x) / median_val_d5, 1, 4),
                          d5 = mean distance to 5 nearest train points.
  E mahalanobis_scaled  : q90 * clip(sqrt(maha(x)/median_val_maha), 1, 4),
                          shrinkage covariance (0.1 * I) on standardised train.
  F combined_BD         : normalized conformal half-width multiplied by the
                          same distance factor as D. Pre-declared candidate.

Domain-of-applicability veto (fixed): flag x if d5(x) exceeds the 95th
percentile of train leave-one-out d5, OR interval half-width > 0.025.
Coverage/width reported overall and on the accepted (non-vetoed) subset,
with acceptance rate. A veto that rejects everything is not a pass.

Day-30 gate (pre-declared): low_drag AND rear_separation empirical
coverage >= 80% at nominal 90%, with mean half-width <= 0.025 Cd
(above that is absurd: ~10% of Cd, wider than the effect being optimised).
Gate judged on arm F and also reported for every arm; no cherry-picking.

Trust-region optimisation: minimise U90(x) = pred(x) + halfwidth_F(x)
inside full-train bounds, same random-search+mutation budget as Week 1
model zoo, for HGB and poly2_ridge. Compared against naive minimisation
of pred(x) alone. Reported: claimed Cd, U90, half-width, d5 distance,
veto flag, kNN held-out proxy Cd. Novel-design truth UNVERIFIED (no CFD).

Data: Hugging Face neashton/drivaerml, CC BY-SA 4.0. Tabular CSVs only.
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).parent
SEED = 42
ALPHA = 0.10
EPS_SIGMA = 0.002
DIST_CAP = 4.0
ABSURD_HALFWIDTH = 0.025
SPLITS = ["full", "geometry", "high_drag", "low_drag", "rear_separation"]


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


def make_model():
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, max_depth=None,
        min_samples_leaf=5, l2_regularization=0.1, random_state=SEED)


def conformal_q(scores, alpha=ALPHA):
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1])


def d5_to(Zref, Z, exclude_self=False):
    """Mean distance to 5 nearest points in Zref for each row of Z."""
    out = np.empty(len(Z))
    for i in range(len(Z)):
        d = np.sqrt(((Zref - Z[i]) ** 2).sum(axis=1))
        if exclude_self:
            d[i] = np.inf
        out[i] = np.sort(d)[:5].mean()
    return out


class ConformalArms:
    """Fit all pre-registered arms on train+val; predict half-widths."""

    def __init__(self, model, Xtr, ytr, Xva, yva):
        self.model = model
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0)
        self.Ztr = (Xtr - self.mu) / self.sd
        self.Zva = (Xva - self.mu) / self.sd
        resid_va = yva - model.predict(Xva)
        self.q_base = conformal_q(np.abs(resid_va))
        # B: sigma model on out-of-fold |residuals| within train.
        oof = np.zeros(len(Xtr))
        kf = KFold(5, shuffle=True, random_state=SEED)
        for tri, tei in kf.split(Xtr):
            m = make_model().fit(Xtr[tri], ytr[tri])
            oof[tei] = np.abs(ytr[tei] - m.predict(Xtr[tei]))
        self.sigma_model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, min_samples_leaf=10,
            random_state=SEED).fit(Xtr, oof)
        self.q_norm = conformal_q(
            np.abs(resid_va) / (self.sigma(Xva) + EPS_SIGMA))
        # C: localized bandwidth from val geometry only.
        nn = []
        for i in range(len(self.Zva)):
            d = np.sqrt(((self.Zva - self.Zva[i]) ** 2).sum(axis=1))
            d[i] = np.inf
            nn.append(d.min())
        self.h = float(np.median(nn))
        self.val_abs_resid = np.abs(resid_va)
        # D: distance scaling reference.
        self.med_val_d5 = float(np.median(d5_to(self.Ztr, self.Zva)))
        # E: Mahalanobis with shrinkage covariance on standardised train.
        cov = np.cov(self.Ztr.T) + 0.1 * np.eye(self.Ztr.shape[1])
        self.prec = np.linalg.inv(cov)
        self.med_val_maha = float(np.median(self.maha(self.Zva)))
        # Veto threshold: 95th pct of train LOO d5.
        self.veto_d5 = float(np.percentile(
            d5_to(self.Ztr, self.Ztr, exclude_self=True), 95))

    def sigma(self, X):
        return np.clip(self.sigma_model.predict(X), 0, None)

    def maha(self, Z):
        return np.einsum("ij,jk,ik->i", Z, self.prec, Z)

    def dist_factor(self, X):
        Z = (X - self.mu) / self.sd
        return np.clip(d5_to(self.Ztr, Z) / self.med_val_d5, 1, DIST_CAP)

    def halfwidths(self, X):
        Z = (X - self.mu) / self.sd
        hw = {}
        hw["A_baseline_split"] = np.full(len(X), self.q_base)
        hw["B_normalized"] = self.q_norm * (self.sigma(X) + EPS_SIGMA)
        # C: localized weighted quantile per point.
        loc = np.empty(len(X))
        order = np.argsort(self.val_abs_resid)
        sorted_r = self.val_abs_resid[order]
        for i in range(len(X)):
            d = np.sqrt(((self.Zva - Z[i]) ** 2).sum(axis=1))
            w = np.exp(-(d ** 2) / (2 * self.h ** 2))[order]
            cw = np.cumsum(w) / w.sum()
            # finite-sample style correction: target (1-alpha)(1+1/n_eff)
            n_eff = w.sum() ** 2 / (w ** 2).sum()
            target = min(1.0, (1 - ALPHA) * (1 + 1 / max(n_eff, 1)))
            loc[i] = sorted_r[min(np.searchsorted(cw, target), len(sorted_r) - 1)]
        hw["C_localized_knn"] = loc
        hw["D_distance_scaled"] = self.q_base * self.dist_factor(X)
        maha_factor = np.clip(np.sqrt(self.maha(Z) / self.med_val_maha),
                              1, DIST_CAP)
        hw["E_mahalanobis_scaled"] = self.q_base * maha_factor
        hw["F_combined_BD"] = hw["B_normalized"] * self.dist_factor(X)
        return hw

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
    model = make_model().fit(Xtr, ytr)
    arms = ConformalArms(model, Xtr, ytr, Xva, yva)
    pred = model.predict(Xte)
    resid = np.abs(yte - pred)
    out = {"train_n": len(tr), "val_n": len(va), "test_n": len(te),
           "test_mae": float(resid.mean()),
           "test_bias_pred_minus_true": float(np.mean(pred - yte)),
           "veto_d5_threshold": arms.veto_d5, "arms": {}}
    for arm, hw in arms.halfwidths(Xte).items():
        covered = resid <= hw
        vetoed, d5 = arms.veto(Xte, hw)
        acc = ~vetoed
        out["arms"][arm] = {
            "coverage": float(covered.mean()),
            "mean_halfwidth": float(hw.mean()),
            "median_halfwidth": float(np.median(hw)),
            "max_halfwidth": float(hw.max()),
            "veto_rate": float(vetoed.mean()),
            "coverage_accepted_only": float(covered[acc].mean()) if acc.any() else None,
            "mean_halfwidth_accepted": float(hw[acc].mean()) if acc.any() else None,
            "gate_pass": bool(covered.mean() >= 0.80
                              and hw.mean() <= ABSURD_HALFWIDTH),
        }
    print(name, "MAE", round(out["test_mae"], 5),
          {a: (round(v["coverage"], 3), round(v["mean_halfwidth"], 4))
           for a, v in out["arms"].items()})
    return out


def optimise(objective, lo, hi, rng):
    """Week 1 budget: 200k uniform + 3 mutation rounds of 50k."""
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
    models = {
        "hist_gradient_boosting": make_model(),
        "poly2_ridge": make_pipeline(
            StandardScaler(), PolynomialFeatures(2, include_bias=False),
            Ridge(alpha=10.0)),
    }
    out = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        arms = ConformalArms(model, Xtr, ytr, Xva, yva)
        rng = np.random.default_rng(SEED)
        # Vectorised half-width for arm F on candidate batches.
        def hw_f(X):
            return arms.halfwidths(X)["F_combined_BD"]
        # halfwidths() localized arm is O(n*val); batch objective uses
        # only B*D components recomputed directly for speed.
        def hw_f_fast(X):
            return (arms.q_norm * (arms.sigma(X) + EPS_SIGMA)
                    * arms.dist_factor(X))
        results = {}
        for mode, obj in [
            ("naive_pred_only", lambda X: model.predict(X)),
            ("trust_U90", lambda X: model.predict(X) + hw_f_fast(X)),
        ]:
            x, obj_val = optimise(obj, lo, hi, rng)
            pred = float(model.predict(x.reshape(1, -1))[0])
            hw = float(hw_f_fast(x.reshape(1, -1))[0])
            vetoed, d5 = arms.veto(x.reshape(1, -1), np.array([hw]))
            d_h = np.sqrt(((Zh - (x - mu) / sd) ** 2).sum(axis=1))
            k = np.argsort(d_h)[:5]
            w = 1.0 / (d_h[k] + 1e-9)
            proxy = float(np.average(held["cd"].values[k], weights=w))
            results[mode] = {
                "objective_value": obj_val,
                "claimed_cd_pred": pred,
                "halfwidth_F": hw,
                "U90": pred + hw,
                "d5_distance_to_train": float(d5[0]),
                "veto_flagged": bool(vetoed[0]),
                "nearest_heldout_distance": float(d_h.min()),
                "knn5_heldout_proxy_cd": proxy,
                "gap_proxy_minus_claimed": proxy - pred,
                "proxy_inside_interval": bool(abs(proxy - pred) <= hw),
                "design": {feats[i]: float(x[i]) for i in range(len(feats))},
            }
            print(name, mode, "claimed", round(pred, 5), "U90",
                  round(pred + hw, 5), "hw", round(hw, 5),
                  "d5", round(float(d5[0]), 2), "veto", bool(vetoed[0]),
                  "proxy", round(proxy, 5))
        out[name] = results
    out["truth_status"] = ("UNVERIFIED: novel designs, no CFD run. kNN "
                           "held-out values are proxies, not truth.")
    return out


def main():
    df, feats, splits = load()
    out = {"protocol": "pre-registered in week2_conformal.py docstring",
           "nominal_level": 0.90, "absurd_halfwidth_threshold": ABSURD_HALFWIDTH,
           "splits": {}}
    for name in SPLITS:
        out["splits"][name] = evaluate_split(df, feats, splits, name)
    # Day-30 gate per arm: low_drag and rear_separation both pass.
    gate = {}
    for arm in out["splits"]["low_drag"]["arms"]:
        gate[arm] = bool(
            out["splits"]["low_drag"]["arms"][arm]["gate_pass"]
            and out["splits"]["rear_separation"]["arms"][arm]["gate_pass"])
    out["day30_gate_by_arm"] = gate
    print("Day-30 gate by arm:", gate)
    out["trust_region_attack"] = trust_region_attack(df, feats, splits)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/week2_results.json").write_text(json.dumps(out, indent=2))
    print("wrote results/week2_results.json")


if __name__ == "__main__":
    main()
