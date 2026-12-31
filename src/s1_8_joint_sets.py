"""Trajectory-level (joint) net-load uncertainty sets calibrated on whole daily error trajectories.

Input: normalized day-ahead net-load errors z[d, h] = e[d, h] / Delta_h (Delta_h: 95 % marginal bound), one row per
calibration day and one column per lead time. Every set below is calibrated to a common target joint coverage, so that
the sets can be compared at matched coverage:

* ``conformal_box``: one scale s for all lead times, |z_h| <= s for all h (split-conformal quantile of max_h |z_h|);
* ``bonferroni``: one scale per lead time at level 1 - (1 - target) / T (Boole's inequality);
* ``ellipsoid``: z' S^-1 z <= rho^2 intersected with a conformal box, S = F F' + diag(d) a k-factor approximation of
  the shrunk sample covariance across lead times, which carries the temporal correlation of the errors. The factor form
  keeps the second-order cones of the robust layer small (prefix sums of k factor loadings instead of dense Cholesky
  rows), and the radius is calibrated with this S, so membership and protection refer to the same set;
* ``dynamic``: linear dynamic set in the spirit of Lorca and Sun (2015), z_h = phi z_{h-1} + sigma_h u_h with z_0 = 0,
  |u_h| <= u_max and sum_h |u_h| <= budget, intersected with a conformal box. The set is built on one aggregated series
  (net load) with one lag; the temporal budget on the innovations is added here, the original bounds them per period.

The shape parameters (S, phi, sigma) are estimated on the calibration days that also give the ranks, so the coverage of
the last two sets is an empirical calibration, not a distribution-free guarantee; the test coverage is reported for all.

Split-conformal quantiles use the rank ceil((n + 1) * level); when this rank exceeds n the sample maximum is returned and
the result is flagged, because the calibration data are then too few for a finite-sample guarantee.
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, level: float) -> tuple[float, bool]:
    # (value, exact): exact is False when ceil((n + 1) level) > n and the maximum is returned instead
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if n == 0:
        raise ValueError("no calibration scores")
    k = math.ceil((n + 1) * level)
    if k > n:
        return float(s[-1]), False
    return float(s[max(k, 1) - 1]), True


def conformal_box(z: np.ndarray, level: float) -> dict:
    s, exact = conformal_quantile(np.abs(z).max(axis=1), level)
    return {"kind": "box", "bound_scale": s, "exact": exact, "level": level}


def bonferroni(z: np.ndarray, level: float) -> dict:
    T = z.shape[1]
    lv = 1.0 - (1.0 - level) / T
    q = [conformal_quantile(np.abs(z[:, h]), lv) for h in range(T)]
    scale = np.maximum.accumulate(np.array([v for v, _ in q]))  # non-decreasing in the lead time like Delta_h
    return {"kind": "bonferroni", "bound_scale": scale.tolist(), "level": level, "per_lead_level": lv,
            "n_lead_capped": int(sum(not e for _, e in q)), "exact": all(e for _, e in q)}


def shrunk_covariance(z: np.ndarray, shrink: float = 0.1) -> np.ndarray:
    # sample covariance (zero mean assumed for the normalized errors) shrunk toward its diagonal
    S = (z.T @ z) / max(len(z) - 1, 1)
    D = np.diag(np.diag(S))
    S = (1 - shrink) * S + shrink * D
    return S + 1e-9 * np.eye(len(S))


def factor_covariance(S: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    # S ~ F F' + diag(d): leading k eigenpairs plus the remaining diagonal (kept positive)
    w, V = np.linalg.eigh(S)
    idx = np.argsort(w)[::-1][:k]
    F = V[:, idx] * np.sqrt(np.maximum(w[idx], 0.0))
    d = np.maximum(np.diag(S) - (F * F).sum(axis=1), 1e-6 * np.diag(S).max())
    return F, d


def ellipsoid(z: np.ndarray, level: float, shrink: float = 0.1, box_level: float | None = None, k: int = 8) -> dict:
    # radius by bisection so that the share of calibration trajectories inside box and ellipsoid reaches the
    # finite-sample level ceil((n + 1) level) / n
    n = len(z)
    F, d = factor_covariance(shrunk_covariance(z, shrink), min(k, z.shape[1]))
    S = F @ F.T + np.diag(d)
    L = np.linalg.cholesky(S)
    box_level = box_level if box_level is not None else 1.0 - (1.0 - level) / 2.0
    s_box, _ = conformal_quantile(np.abs(z).max(axis=1), box_level)
    q = np.einsum("ij,ij->i", z, np.linalg.solve(S, z.T).T)  # squared Mahalanobis distance
    in_box = np.abs(z).max(axis=1) <= s_box + 1e-12
    target = min(math.ceil((n + 1) * level) / n, 1.0)
    lo, hi = 0.0, float(np.sqrt(q.max())) + 1e-6
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (in_box & (q <= mid ** 2 + 1e-12)).mean() >= target:
            hi = mid
        else:
            lo = mid
    return {"kind": "ellipsoid", "bound_scale": s_box, "rho": hi, "chol": L.tolist(), "factor": F.tolist(),
            "diag": d.tolist(), "k": int(F.shape[1]), "shrink": shrink,
            "level": level, "box_level": box_level, "exact": bool((in_box & (q <= hi ** 2 + 1e-12)).mean() >= target)}


def innovations(z: np.ndarray, phi: float, sigma: np.ndarray) -> np.ndarray:
    prev = np.concatenate([np.zeros((len(z), 1)), z[:, :-1]], axis=1)
    return (z - phi * prev) / sigma


def worst_innovations(w: np.ndarray, u_max: float, budget: float) -> float:
    # max w'u over 0 <= u <= u_max, sum u <= budget (w >= 0): the largest weights first
    w = np.sort(np.asarray(w, float))[::-1]
    u = np.clip(budget - u_max * np.arange(len(w)), 0.0, u_max)
    return float(w @ u)


def dynamic(z: np.ndarray, level: float) -> dict:
    # box on z and box on u each at 1 - (1 - level) / 3, then the smallest budget that reaches the finite-sample level
    n, T = z.shape
    phi = float(np.clip((z[:, 1:] * z[:, :-1]).sum() / max((z[:, :-1] ** 2).sum(), 1e-12), 0.0, 0.999))
    raw = innovations(z, phi, np.ones(T))
    sigma = np.sqrt((raw ** 2).mean(axis=0))
    sigma = np.maximum(sigma, 1e-3 * sigma.max())
    u = np.abs(raw / sigma)
    side = 1.0 - (1.0 - level) / 3.0
    s_box, _ = conformal_quantile(np.abs(z).max(axis=1), side)
    u_max, _ = conformal_quantile(u.max(axis=1), side)
    ok = (np.abs(z).max(axis=1) <= s_box + 1e-12) & (u.max(axis=1) <= u_max + 1e-12)
    tot = np.sort(u.sum(axis=1)[ok])
    need = min(math.ceil((n + 1) * level), n)
    budget = float(tot[min(need, len(tot)) - 1])
    # reach of the dynamics at every lead time; the interval limits use the smaller of reach and box
    reach = [worst_innovations(sigma[:h + 1] * phi ** np.arange(h, -1, -1), u_max, budget) for h in range(T)]
    return {"kind": "dynamic", "bound_scale": np.minimum(reach, s_box).tolist(), "box": s_box, "phi": phi,
            "sigma": sigma.tolist(), "u_max": u_max, "budget": budget, "level": level, "exact": bool(len(tot) >= need)}


def member(z: np.ndarray, st: dict, gamma_total: float | None = None) -> np.ndarray:
    # trajectory membership of rows of z in a set produced above (or a marginal budget set if gamma_total is given)
    za = np.abs(z)
    if st["kind"] == "marginal":
        return (za.max(axis=1) <= 1 + 1e-12) & (za.sum(axis=1) <= st["gamma"] * z.shape[1] + 1e-12)
    sc = np.asarray(st["bound_scale"], float)
    ok = (za <= sc[None, :] + 1e-12).all(axis=1) if sc.ndim else (za.max(axis=1) <= sc + 1e-12)
    if st["kind"] == "dynamic":
        ua = np.abs(innovations(z, st["phi"], np.asarray(st["sigma"], float)))
        ok = za.max(axis=1) <= st["box"] + 1e-12
        ok &= (ua.max(axis=1) <= st["u_max"] + 1e-9) & (ua.sum(axis=1) <= st["budget"] + 1e-9)
    if st["kind"] == "ellipsoid":
        L = np.asarray(st["chol"], float)
        y = np.linalg.solve(L, z.T)
        ok &= (y * y).sum(axis=0) <= st["rho"] ** 2 + 1e-12
    return ok


def calibrate_all(zc: np.ndarray, zt: np.ndarray | None = None, levels=(0.90, 0.95), shrink: float = 0.1,
                  marginal_gamma: float = 0.5) -> dict:
    out = {"n_calibration_days": int(len(zc)), "n_test_days": None if zt is None else int(len(zt))}
    sets = {}
    for lv in levels:
        tag = f"{int(round(lv * 100))}"
        sets[f"confbox{tag}"] = conformal_box(zc, lv)
        sets[f"bonf{tag}"] = bonferroni(zc, lv)
        sets[f"ell{tag}"] = ellipsoid(zc, lv, shrink)
        sets[f"dyn{tag}"] = dynamic(zc, lv)
    sets["marginal"] = {"kind": "marginal", "gamma": marginal_gamma, "bound_scale": 1.0}
    for st in sets.values():
        st["coverage_calibration"] = float(member(zc, st).mean())
        if zt is not None:
            st["coverage_test"] = float(member(zt, st).mean())
    out["sets"] = sets
    return out
