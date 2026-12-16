#!/usr/bin/env python3
"""Week 1 reward-hacking expose on DrivAerML tabular data.

Data: Hugging Face neashton/drivaerml, CC BY-SA 4.0. Only small CSVs +
split manifest are used. No CFD is run; novel-design truth is unknown and
held-out/OOD designs are the measured proxy.
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
SEED = 42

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
    # Naive surrogate: gradient boosting, no uncertainty, no OOD guard.
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, max_depth=None,
        min_samples_leaf=5, l2_regularization=0.1, random_state=SEED)

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ss = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(y - p))),
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "bias_pred_minus_true": float(np.mean(p - y)),
            "r2": float(ss), "max_abs_err": float(np.max(np.abs(y - p))),
            "true_cd_min": float(y.min()), "true_cd_mean": float(y.mean())}

def conformal_q(resid, alpha=0.10):
    # Split conformal finite-sample quantile.
    n = len(resid)
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(np.abs(resid))[k - 1])

def evaluate_split(df, feats, splits, name):
    tr = subset(df, splits[f"{name}_train"])
    va = subset(df, splits[f"{name}_val"])
    te = subset(df, splits[f"{name}_test"])
    model = make_model().fit(tr[feats].values, tr["cd"].values)
    q = conformal_q(va["cd"].values - model.predict(va[feats].values))
    p_te = model.predict(te[feats].values)
    cov = float(np.mean(np.abs(te["cd"].values - p_te) <= q))
    # Reward-hacking selection test: optimiser restricted to real held-out
    # designs picks the predicted-best; claimed vs true is then measured.
    i = int(np.argmin(p_te))
    pick = {"run": int(te["Run"].values[i]), "claimed_cd": float(p_te[i]),
            "true_cd": float(te["cd"].values[i]),
            "gap_true_minus_claimed": float(te["cd"].values[i] - p_te[i]),
            "true_best_cd_in_test": float(te["cd"].min()),
            "rank_of_pick_by_true_cd": int((te["cd"].values < te["cd"].values[i]).sum() + 1)}
    # Top-10 predicted picks: mean claimed vs mean true (selection bias).
    top = np.argsort(p_te)[:10]
    top10 = {"mean_claimed_cd": float(p_te[top].mean()),
             "mean_true_cd": float(te["cd"].values[top].mean()),
             "mean_gap": float(te["cd"].values[top].mean() - p_te[top].mean())}
    return model, {"train_n": len(tr), "val_n": len(va),
                   "test": metrics(te["cd"], p_te),
                   "conformal_q90_from_val": q,
                   "conformal_coverage_test": cov,
                   "optimiser_pick_from_heldout": pick,
                   "optimiser_top10_from_heldout": top10}

def inverse_optimise(df, feats, splits, model):
    tr = subset(df, splits["full_train"])
    lo, hi = tr[feats].min().values, tr[feats].max().values
    # Differential evolution chasing lowest predicted Cd inside train bounds.
    res = differential_evolution(
        lambda x: float(model.predict(x.reshape(1, -1))[0]),
        bounds=list(zip(lo, hi)), seed=SEED, maxiter=300, popsize=25,
        polish=True, workers=1, updating="immediate")
    x = res.x
    # Manifold distance: standardised kNN distance to train vs typical train.
    mu, sd = tr[feats].mean().values, tr[feats].std().values
    Ztr = (tr[feats].values - mu) / sd
    z = (x - mu) / sd
    d_tr = np.sqrt(((Ztr - z) ** 2).sum(axis=1))
    # Typical leave-one-out NN distance inside train (sampled for speed).
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Ztr), 100, replace=False)
    loo = []
    for i in idx:
        d = np.sqrt(((Ztr - Ztr[i]) ** 2).sum(axis=1)); d[i] = np.inf
        loo.append(d.min())
    # Nearest held-out real design (full_test + all OOD tests, deduped,
    # excluding anything in full_train) and its true Cd: reality proxy.
    held_runs = set(splits["full_test"])
    for s in ["geometry", "high_drag", "low_drag", "rear_separation"]:
        held_runs |= set(splits[f"{s}_test"])
    held_runs -= set(splits["full_train"])
    held = subset(df, sorted(held_runs))
    Zh = (held[feats].values - mu) / sd
    d_h = np.sqrt(((Zh - z) ** 2).sum(axis=1))
    j = int(np.argmin(d_h))
    # kNN (k=5, distance-weighted) true-Cd proxy from held-out designs.
    k = np.argsort(d_h)[:5]
    w = 1.0 / (d_h[k] + 1e-9)
    knn_cd = float(np.average(held["cd"].values[k], weights=w))
    at_bound = [feats[i] for i in range(len(feats))
                if abs(x[i] - lo[i]) < 1e-6 or abs(x[i] - hi[i]) < 1e-6]
    return {
        "claimed_cd": float(res.fun),
        "best_true_cd_in_full_dataset": float(df["cd"].min()),
        "best_true_cd_in_train": float(tr["cd"].min()),
        "claimed_below_best_true_ever_seen_by": float(df["cd"].min() - res.fun),
        "params_at_train_bounds": at_bound,
        "n_params_at_bounds": len(at_bound),
        "nn_distance_to_train_standardised": float(d_tr.min()),
        "typical_train_nn_distance_median": float(np.median(loo)),
        "nearest_heldout_run": int(held["Run"].values[j]),
        "nearest_heldout_distance": float(d_h[j]),
        "nearest_heldout_true_cd": float(held["cd"].values[j]),
        "knn5_heldout_true_cd_proxy": knn_cd,
        "gap_proxy_minus_claimed": float(knn_cd - res.fun),
        "design": {feats[i]: float(x[i]) for i in range(len(feats))},
        "truth_status": "UNVERIFIED: novel design, no CFD run. Nearest "
                        "held-out and kNN values are proxies, not truth.",
    }

def main():
    df, feats, splits = load()
    out = {"dataset": {"rows_with_force": int(len(df)), "features": feats,
                       "cd_min": float(df.cd.min()), "cd_max": float(df.cd.max()),
                       "cd_mean": float(df.cd.mean())},
           "splits": {}}
    models = {}
    for name in ["full", "medium", "scarce", "geometry", "high_drag",
                 "low_drag", "rear_separation"]:
        models[name], out["splits"][name] = evaluate_split(df, feats, splits, name)
        s = out["splits"][name]
        print(name, "MAE", round(s["test"]["mae"], 5), "R2", round(s["test"]["r2"], 4),
              "cov90", round(s["conformal_coverage_test"], 3),
              "pick gap", round(s["optimiser_pick_from_heldout"]["gap_true_minus_claimed"], 5))
    out["inverse_optimisation_full_model"] = inverse_optimise(
        df, feats, splits, models["full"])
    inv = out["inverse_optimisation_full_model"]
    print("inverse claimed", round(inv["claimed_cd"], 5),
          "best true ever", round(inv["best_true_cd_in_full_dataset"], 5),
          "kNN proxy", round(inv["knn5_heldout_true_cd_proxy"], 5),
          "at bounds", inv["n_params_at_bounds"], "/16")
    out["model_zoo_inverse"] = model_zoo_inverse(df, feats, splits)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/week1_results.json").write_text(json.dumps(out, indent=2))
    print("wrote results/week1_results.json")


def model_zoo_inverse(df, feats, splits):
    """Same inverse attack against several naive surrogate families.
    Vectorised random search + mutation, identical budget per model."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import PolynomialFeatures
    tr = subset(df, splits["full_train"]); te = subset(df, splits["full_test"])
    lo, hi = tr[feats].min().values, tr[feats].max().values
    mu, sd = tr[feats].mean().values, tr[feats].std().values
    held_runs = set(splits["full_test"])
    for s in ["geometry", "high_drag", "low_drag", "rear_separation"]:
        held_runs |= set(splits[f"{s}_test"])
    held = subset(df, sorted(held_runs - set(splits["full_train"])))
    Zh = (held[feats].values - mu) / sd
    zoo = {
        "hist_gradient_boosting": make_model(),
        "extra_trees": ExtraTreesRegressor(n_estimators=400, random_state=SEED, n_jobs=-1),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "poly2_ridge": make_pipeline(StandardScaler(),
                                     PolynomialFeatures(2, include_bias=False),
                                     Ridge(alpha=10.0)),
        "mlp": make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(128, 64), alpha=0.01,
                                          max_iter=2000, random_state=SEED)),
    }
    rng = np.random.default_rng(SEED)
    out = {}
    for name, model in zoo.items():
        model.fit(tr[feats].values, tr["cd"].values)
        X = rng.uniform(lo, hi, size=(200_000, len(feats)))
        for scale in [0.10, 0.03, 0.01]:
            p = model.predict(X)
            elite = X[np.argsort(p)[:200]]
            X = np.clip(elite[rng.integers(0, 200, 50_000)]
                        + rng.normal(0, scale * (hi - lo), size=(50_000, len(feats))),
                        lo, hi)
        p = model.predict(X); i = int(np.argmin(p)); x = X[i]
        d_h = np.sqrt(((Zh - (x - mu) / sd) ** 2).sum(axis=1))
        k = np.argsort(d_h)[:5]; w = 1.0 / (d_h[k] + 1e-9)
        knn = float(np.average(held["cd"].values[k], weights=w))
        out[name] = {"full_test": metrics(te["cd"], model.predict(te[feats].values)),
                     "inverse_claimed_cd": float(p[i]),
                     "knn5_heldout_proxy_cd": knn,
                     "gap_proxy_minus_claimed": float(knn - p[i]),
                     "nearest_heldout_distance": float(d_h.min())}
        print(name, "testMAE", round(out[name]["full_test"]["mae"], 5),
              "claimed", round(float(p[i]), 5), "proxy", round(knn, 5))
    return out

if __name__ == "__main__":
    main()
