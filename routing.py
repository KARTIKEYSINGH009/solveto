#!/usr/bin/env python3
"""Verify-or-reject routing layer for surrogate-proposed designs.

Claim (narrowed Weeks 1-4): conformal intervals + active solver labels
fix regime coverage, but free inverse search still hallucinates
off-manifold. So no optimiser candidate is emitted on surrogate
say-so alone. Every candidate is routed, before emission, to exactly
one of:

  ACCEPT  inside domain, bound sane: emit with certificate.
  VERIFY  boundary: route to solver (active label purchase); emit
          only if the solver label confirms the bound.
  REJECT  off-manifold or claim implausible: do not emit, do not
          spend solver budget.

Solver always signs off anything the interval cannot certify.
Free search is never safe; routing is the safety mechanism.

Thresholds are FORMULAS frozen here, fitted on train/val only
(Week 5 protocol, pre-registered in week5_routing.py). No test
design, test label, or optimiser outcome may move them.

Reference statistics (train/val only):
  train_min_cd   best (lowest) true Cd in train: best verified design.
  floor          Week 3 arm C floor: val q90 |residual| (constant).
  d5_val_q90     90th pct of d5 (mean dist to 5 nearest train, in
                 train-standardised space) over validation designs.
  sigma_val_q90  90th pct of zoo disagreement sigma over val.
  sigma_val_med  median zoo disagreement sigma over val.
  d5_train_q99   99th pct of train leave-one-out d5.

REJECT if any (reason codes R1-R4):
  R1 implausible_claim : pred < train_min_cd - 0.010
       (claims to beat every verified design by >10 drag counts;
        Weeks 1-4 poly2 claimed 0.215-0.221 vs best true 0.2370)
  R2 off_manifold      : d5 > d5_train_q99
  R3 disagreement_extreme: sigma > 4 * sigma_val_med
  R4 absurd_width      : halfwidth > 0.025 (Week 2 absurd threshold)

VERIFY if not REJECT and any (reason codes V1-V4):
  V1 beats_verified    : pred < train_min_cd
       (any claim to beat the best verified design needs solver
        confirmation, however in-manifold it looks)
  V2 boundary_distance : d5 > d5_val_q90
  V3 boundary_disagreement: sigma > sigma_val_q90
  V4 wide_bound        : halfwidth > 1.5 * floor

ACCEPT otherwise (reason A0 inside_domain_bound_sane).

Certificate: one JSON object per candidate with pred, U90,
halfwidth, d5, sigma_dis, route, reasons, and the reference
thresholds used, so any routing decision is auditable after the fact.
"""
import numpy as np
from scipy.spatial import cKDTree

REJECT_CLAIM_MARGIN = 0.010   # Cd below best verified -> implausible
ABSURD_HALFWIDTH = 0.025      # Week 2 threshold, unchanged
SIGMA_EXTREME_MULT = 4.0      # x median val disagreement
WIDE_BOUND_MULT = 1.5         # x conformal floor


def d5_fast(Zref, Z, exclude_self=False):
    """Mean distance to 5 nearest reference points (cKDTree).

    Mathematically identical to week3 d5_to; exclude_self drops the
    zero self-match by querying 6 neighbours.
    """
    tree = cKDTree(Zref)
    k = 6 if exclude_self else 5
    d, _ = tree.query(Z, k=k)
    if exclude_self:
        d = d[:, 1:]
    return d.mean(axis=1)


class Router:
    """Fit reference thresholds on train/val; route candidates.

    arms: a fitted Week3Arms (provides mu/sd, floor, sigma_dis,
    halfwidths). ytr: train true Cd. Xva: validation designs.
    """

    def __init__(self, arms, Xtr, ytr, Xva):
        self.arms = arms
        self.train_min_cd = float(np.min(ytr))
        self.floor = float(arms.floor)
        Ztr = (Xtr - arms.mu) / arms.sd
        Zva = (Xva - arms.mu) / arms.sd
        self.d5_val_q90 = float(np.percentile(d5_fast(Ztr, Zva), 90))
        self.d5_train_q99 = float(np.percentile(
            d5_fast(Ztr, Ztr, exclude_self=True), 99))
        sig_va = arms.sigma_dis(Xva)
        self.sigma_val_q90 = float(np.percentile(sig_va, 90))
        self.sigma_val_med = float(np.median(sig_va))
        self.thresholds = {
            "train_min_cd": self.train_min_cd,
            "reject_claim_below": self.train_min_cd - REJECT_CLAIM_MARGIN,
            "floor": self.floor,
            "wide_bound_above": WIDE_BOUND_MULT * self.floor,
            "absurd_halfwidth_above": ABSURD_HALFWIDTH,
            "d5_val_q90": self.d5_val_q90,
            "d5_train_q99": self.d5_train_q99,
            "sigma_val_q90": self.sigma_val_q90,
            "sigma_val_median": self.sigma_val_med,
            "sigma_extreme_above": SIGMA_EXTREME_MULT * self.sigma_val_med,
        }

    def signals(self, model, X):
        """pred, U90, halfwidth (arm C), d5, sigma for candidate rows."""
        X = np.atleast_2d(X)
        pred = model.predict(X)
        hw = self.arms.halfwidths(X)["C_floor_distance"]
        Z = (X - self.arms.mu) / self.arms.sd
        Ztr = (self.arms.Ztr)
        d5 = d5_fast(Ztr, Z)
        sigma = self.arms.sigma_dis(X)
        return pred, pred + hw, hw, d5, sigma

    def route_one(self, pred, u90, hw, d5, sigma):
        reasons = []
        if pred < self.train_min_cd - REJECT_CLAIM_MARGIN:
            reasons.append("R1_implausible_claim")
        if d5 > self.d5_train_q99:
            reasons.append("R2_off_manifold")
        if sigma > SIGMA_EXTREME_MULT * self.sigma_val_med:
            reasons.append("R3_disagreement_extreme")
        if hw > ABSURD_HALFWIDTH:
            reasons.append("R4_absurd_width")
        if reasons:
            return "REJECT", reasons
        if pred < self.train_min_cd:
            reasons.append("V1_beats_verified")
        if d5 > self.d5_val_q90:
            reasons.append("V2_boundary_distance")
        if sigma > self.sigma_val_q90:
            reasons.append("V3_boundary_disagreement")
        if hw > WIDE_BOUND_MULT * self.floor:
            reasons.append("V4_wide_bound")
        if reasons:
            return "VERIFY", reasons
        return "ACCEPT", ["A0_inside_domain_bound_sane"]

    def certificates(self, model, X, source, extra=None):
        """One certificate dict per candidate row."""
        X = np.atleast_2d(X)
        pred, u90, hw, d5, sigma = self.signals(model, X)
        certs = []
        for i in range(len(X)):
            route, reasons = self.route_one(
                float(pred[i]), float(u90[i]), float(hw[i]),
                float(d5[i]), float(sigma[i]))
            cert = {
                "source": source,
                "pred_cd": float(pred[i]),
                "U90_cd": float(u90[i]),
                "halfwidth_C": float(hw[i]),
                "d5_distance_to_train": float(d5[i]),
                "sigma_dis": float(sigma[i]),
                "route": route,
                "reasons": reasons,
                "thresholds": self.thresholds,
            }
            if extra is not None:
                cert.update(extra[i])
            certs.append(cert)
        return certs


# ------------------------------------------------------------------
# Router v2 (Week 6, pre-registered in week6_no_accept_routing.py
# docstring before any Week 6 result was computed).
#
# Changes from v1, exactly the three Week 5 hypotheses:
#  1. Neighbour-label plausibility signal, NOT an objective component:
#     plaus_gap = neighbour_cd - pred, where neighbour_cd is the
#     inverse-distance-weighted true Cd of the 5 nearest TRAIN
#     designs (train-standardised space, weights 1/(d+1e-9), same
#     weighting as the kNN proxy). Train labels are legitimately
#     available at routing time. Thresholds fitted train/val only:
#     VERIFY if plaus_gap > val q90 of plaus_gap (val designs, main
#     model pred); REJECT if plaus_gap > PLAUSIBILITY_EXTREME
#     (0.030 Cd = 3x the frozen 0.010 hallucination gap).
#  2. No ACCEPT for novel optimiser candidates: source="optimiser"
#     routes VERIFY or REJECT only (reason V0_novel_candidate).
#     ACCEPT exists only for held-out real / interpolated designs.
#     Solver literally signs off every novel design.
#  3. Demotion: v1 R2 off-manifold, R3 disagreement-extreme and
#     R4 absurd-width no longer REJECT; they are VERIFY reasons
#     (folded into V2/V3/V4). REJECT is reserved for R1 implausible
#     claim and R5 extreme plausibility gap. Real OOD designs buy
#     a solver label instead of being binned.
# ------------------------------------------------------------------
PLAUSIBILITY_EXTREME = 0.030  # 3x frozen hallucination gap 0.010
PLAUSIBILITY_K = 5


class RouterV2:
    """Week 6 router. arms: fitted Week3Arms; Xtr/ytr train; Xva val.

    Val plausibility threshold uses arms.model predictions on val.
    """

    def __init__(self, arms, Xtr, ytr, Xva):
        self.arms = arms
        self.Xtr, self.ytr = Xtr, ytr
        self.train_min_cd = float(np.min(ytr))
        self.floor = float(arms.floor)
        Ztr = (Xtr - arms.mu) / arms.sd
        Zva = (Xva - arms.mu) / arms.sd
        self.Ztr = Ztr
        self.d5_val_q90 = float(np.percentile(d5_fast(Ztr, Zva), 90))
        sig_va = arms.sigma_dis(Xva)
        self.sigma_val_q90 = float(np.percentile(sig_va, 90))
        plaus_va = self.neighbour_cd(Xva) - arms.model.predict(Xva)
        self.plaus_val_q90 = float(np.percentile(plaus_va, 90))
        self.plaus_val_median = float(np.median(plaus_va))
        self.thresholds = {
            "train_min_cd": self.train_min_cd,
            "reject_claim_below": self.train_min_cd - REJECT_CLAIM_MARGIN,
            "floor": self.floor,
            "wide_bound_above": WIDE_BOUND_MULT * self.floor,
            "d5_val_q90": self.d5_val_q90,
            "sigma_val_q90": self.sigma_val_q90,
            "plausibility_val_q90": self.plaus_val_q90,
            "plausibility_val_median": self.plaus_val_median,
            "plausibility_extreme_above": PLAUSIBILITY_EXTREME,
            "novel_candidates_accept": False,
        }

    def neighbour_cd(self, X):
        """Inverse-distance-weighted true Cd of 5 nearest train rows."""
        X = np.atleast_2d(X)
        Z = (X - self.arms.mu) / self.arms.sd
        tree = cKDTree(self.Ztr)
        d, idx = tree.query(Z, k=PLAUSIBILITY_K)
        w = 1.0 / (d + 1e-9)
        return (w * self.ytr[idx]).sum(axis=1) / w.sum(axis=1)

    def signals(self, model, X):
        X = np.atleast_2d(X)
        pred = model.predict(X)
        hw = self.arms.halfwidths(X)["C_floor_distance"]
        Z = (X - self.arms.mu) / self.arms.sd
        d5 = d5_fast(self.Ztr, Z)
        sigma = self.arms.sigma_dis(X)
        neigh = self.neighbour_cd(X)
        return pred, pred + hw, hw, d5, sigma, neigh, neigh - pred

    def route_one(self, pred, hw, d5, sigma, plaus_gap, novel):
        reasons = []
        if pred < self.train_min_cd - REJECT_CLAIM_MARGIN:
            reasons.append("R1_implausible_claim")
        if plaus_gap > PLAUSIBILITY_EXTREME:
            reasons.append("R5_extreme_plausibility_gap")
        if reasons:
            return "REJECT", reasons
        if novel:
            reasons.append("V0_novel_candidate_no_accept")
        if pred < self.train_min_cd:
            reasons.append("V1_beats_verified")
        if d5 > self.d5_val_q90:
            reasons.append("V2_boundary_or_off_manifold_distance")
        if sigma > self.sigma_val_q90:
            reasons.append("V3_boundary_or_extreme_disagreement")
        if hw > WIDE_BOUND_MULT * self.floor:
            reasons.append("V4_wide_or_absurd_bound")
        if plaus_gap > self.plaus_val_q90:
            reasons.append("V5_neighbour_plausibility_gap")
        if reasons:
            return "VERIFY", reasons
        return "ACCEPT", ["A0_inside_domain_bound_sane"]

    def certificates(self, model, X, source, extra=None):
        """source='optimiser' => novel, never ACCEPT. Else real."""
        X = np.atleast_2d(X)
        novel = source == "optimiser"
        pred, u90, hw, d5, sigma, neigh, plaus = self.signals(model, X)
        certs = []
        for i in range(len(X)):
            route, reasons = self.route_one(
                float(pred[i]), float(hw[i]), float(d5[i]),
                float(sigma[i]), float(plaus[i]), novel)
            cert = {
                "source": source,
                "novel_optimiser_candidate": bool(novel),
                "pred_cd": float(pred[i]),
                "U90_cd": float(u90[i]),
                "halfwidth_C": float(hw[i]),
                "d5_distance_to_train": float(d5[i]),
                "sigma_dis": float(sigma[i]),
                "neighbour_train_cd": float(neigh[i]),
                "plausibility_gap_neighbour_minus_pred": float(plaus[i]),
                "route": route,
                "reasons": reasons,
                "thresholds": self.thresholds,
            }
            if extra is not None:
                cert.update(extra[i])
            certs.append(cert)
        return certs
