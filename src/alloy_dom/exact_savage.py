"""
Exact Savage Linearization & O(n log n) Paired Dominance Engine (Theorem 1 & Proposition 1).

Supports five strictly proper / decision-analytic binary scoring rules:
  - brier           : (p - y)^2
  - logloss         : -y log p - (1 - y) log(1 - p) (clipped to [eps_clip, 1 - eps_clip])
  - spherical       : -(y p + (1 - y)(1 - p)) / sqrt(p^2 + (1 - p)^2)
  - cost            : p_t * 1{p >= p_t} * (1 - y) + (1 - p_t) * 1{p < p_t} * y
  - integrated_cost : (1/(b-a)) int_a^b L_{p_t}(p, y) dp_t  (Schervish integrated DCA loss)

Convention: Delta_L = mean(L(p_A, Y) - L(p_B, Y)). Negative Delta_L means Model A beats Model B.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .validation import (
    validate_aligned_inputs,
    validate_binary_labels,
    validate_probabilities,
    validate_sesp_pair,
)


VALID_RULES = ("brier", "logloss", "spherical", "cost", "integrated_cost")


def savage_paired_weights(
    p_a: np.ndarray,
    p_b: np.ndarray,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Savage affine representation: L(p_A, Y) - L(p_B, Y) = c0 + w * Y for Y in {0, 1}.
    """
    pa = validate_probabilities(p_a, name="p_a")
    pb = validate_probabilities(p_b, name="p_b")
    if pa.shape != pb.shape:
        raise ValueError(f"Shape mismatch: {pa.shape} vs {pb.shape}")

    if rule == "brier":
        c0 = pa * pa - pb * pb
        w = 2.0 * (pb - pa)
    elif rule == "logloss":
        pa_c = np.clip(pa, eps_clip, 1.0 - eps_clip)
        pb_c = np.clip(pb, eps_clip, 1.0 - eps_clip)
        c0 = np.log1p(-pb_c) - np.log1p(-pa_c)
        w = (np.log(pb_c) - np.log1p(-pb_c)) - (np.log(pa_c) - np.log1p(-pa_c))
    elif rule == "spherical":
        pa_c = np.clip(pa, 0.0, 1.0)
        pb_c = np.clip(pb, 0.0, 1.0)
        ra = np.sqrt(pa_c * pa_c + (1.0 - pa_c) ** 2)
        rb = np.sqrt(pb_c * pb_c + (1.0 - pb_c) ** 2)
        c0 = (1.0 - pb_c) / rb - (1.0 - pa_c) / ra
        w = (1.0 - 2.0 * pa_c) / ra - (1.0 - 2.0 * pb_c) / rb
    elif rule == "cost":
        da = (pa >= p_thresh).astype(np.float64)
        db = (pb >= p_thresh).astype(np.float64)
        c0 = p_thresh * (da - db)
        w = db - da
    elif rule == "integrated_cost":
        a, b = float(dca_range[0]), float(dca_range[1])
        if not (0.0 <= a < b <= 1.0):
            raise ValueError(f"Invalid dca_range: {dca_range}")
        span = b - a
        pa_t = np.clip(pa, a, b)
        pb_t = np.clip(pb, a, b)
        c0 = (pa_t * pa_t - pb_t * pb_t) / (2.0 * span)
        w = (pb_t - pa_t) / span
    else:
        raise ValueError(f"Unknown proper scoring rule '{rule}'. Expected one of {VALID_RULES}.")

    return c0, w


def paired_loss_diff(
    p_a: np.ndarray,
    p_b: np.ndarray,
    y: np.ndarray,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
) -> float:
    """Direct mean(L(p_A, y) - L(p_B, y)) computed via the exact Savage identity."""
    c0, w = savage_paired_weights(
        p_a, p_b, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    y_arr = validate_binary_labels(y, name="y")
    if y_arr.size != c0.size:
        raise ValueError(f"Shape mismatch: len(y)={y_arr.size} vs len(p_a)={c0.size}")
    return float(np.mean(c0 + w * y_arr.astype(np.float64)))


def best_k_flips(vals: np.ndarray, k: int, minimize: bool) -> float:
    """Exact sum of up to k most beneficial flip gains (O(m) via np.partition)."""
    if k <= 0 or len(vals) == 0:
        return 0.0
    if minimize:
        cand = vals[vals < 0.0]
        if len(cand) == 0:
            return 0.0
        if k >= len(cand):
            return float(np.sum(cand))
        return float(np.sum(np.partition(cand, k - 1)[:k]))
    cand = vals[vals > 0.0]
    if len(cand) == 0:
        return 0.0
    if k >= len(cand):
        return float(np.sum(cand))
    return float(np.sum(np.partition(cand, len(cand) - k)[-k:]))


def prefix_best_sums(vals: np.ndarray, minimize: bool) -> np.ndarray:
    """Prefix array pref[k] = optimal sum using at most k flips (O(m log m))."""
    pref = np.zeros(len(vals) + 1, dtype=np.float64)
    if len(vals) == 0:
        return pref
    if minimize:
        s = np.sort(np.minimum(vals, 0.0))
    else:
        s = np.sort(np.maximum(vals, 0.0))[::-1]
    pref[1:] = np.cumsum(s)
    return pref


def exact_alloy_paired_bounds(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    budgets_dict: dict,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
) -> dict:
    """
    Theorem 1: Exact O(n) / O(n log n) paired dominance bounds over multi-tier polytope Y(u):
      sum_{i in I_{t,0}} Y_i <= u_{t,0}  and  sum_{i in I_{t,1}} (1 - Y_i) <= u_{t,1}.
    """
    pa, pb, t_arr, r, _ = validate_aligned_inputs(p_a, p_b, tiers, r_obs)
    c0, w = savage_paired_weights(
        pa, pb, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    n = len(r)

    base_sum = float(np.sum(c0 + w * r))
    min_shift = 0.0
    max_shift = 0.0

    for t in np.unique(t_arr):
        u_fn, u_fp = budgets_dict.get(t, (0, 0))
        mask_t = t_arr == t
        w0 = w[mask_t & (r == 0)]
        w1 = w[mask_t & (r == 1)]
        u0 = max(0, min(int(u_fn), len(w0)))
        u1 = max(0, min(int(u_fp), len(w1)))
        min_shift += best_k_flips(w0, u0, minimize=True)
        max_shift += best_k_flips(w0, u0, minimize=False)
        min_shift += best_k_flips(-w1, u1, minimize=True)
        max_shift += best_k_flips(-w1, u1, minimize=False)

    delta_obs = base_sum / n
    delta_lo = (base_sum + min_shift) / n
    delta_hi = (base_sum + max_shift) / n
    return {
        "delta_obs": float(delta_obs),
        "delta_lo": float(delta_lo),
        "delta_hi": float(delta_hi),
        "certified_a_beats_b": bool(delta_hi < 0.0),
        "certified_b_beats_a": bool(delta_lo > 0.0),
        "reversals_possible": bool(delta_lo <= 0.0 <= delta_hi),
    }


def exact_alloy_sesp_bounds(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    sesp_dict: dict,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
) -> dict:
    """
    Proposition 1: Exact O(n log n) 2D coupled sweep under tier sensitivity & specificity bounds:
      Se_t(Y) >= se_min  and  Sp_t(Y) >= sp_min.
    """
    pa, pb, t_arr, r, _ = validate_aligned_inputs(p_a, p_b, tiers, r_obs)
    c0, w = savage_paired_weights(
        pa, pb, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    n = len(r)

    base_sum = float(np.sum(c0 + w * r))
    min_shift = 0.0
    max_shift = 0.0

    for t in np.unique(t_arr):
        se_min, sp_min = validate_sesp_pair(sesp_dict.get(t, (1.0, 1.0)), tier=t)
        mask_t = t_arr == t
        w0 = w[mask_t & (r == 0)]
        w1 = w[mask_t & (r == 1)]
        n0, n1 = len(w0), len(w1)

        p0_min = prefix_best_sums(w0, minimize=True)
        p0_max = prefix_best_sums(w0, minimize=False)
        p1_min = prefix_best_sums(-w1, minimize=True)
        p1_max = prefix_best_sums(-w1, minimize=False)

        best_lo = float("inf")
        best_hi = float("-inf")
        for u1 in range(n1 + 1):
            if se_min <= 0.0:
                u0_se = n0
            elif se_min >= 1.0:
                u0_se = 0
            else:
                u0_se = int(math.floor(((1.0 - se_min) * (n1 - u1)) / se_min + 1e-12))
            if sp_min <= 0.0:
                u0_sp = n0
            elif sp_min >= 1.0:
                if u1 > 0:
                    continue
                u0_sp = n0
            else:
                u0_sp = int(math.floor(n0 - (sp_min * u1) / (1.0 - sp_min) + 1e-12))

            u0_max = min(n0, u0_se, u0_sp)
            if u0_max < 0:
                continue
            cand_lo = p0_min[u0_max] + p1_min[u1]
            cand_hi = p0_max[u0_max] + p1_max[u1]
            if cand_lo < best_lo:
                best_lo = cand_lo
            if cand_hi > best_hi:
                best_hi = cand_hi

        if math.isfinite(best_lo):
            min_shift += best_lo
        if math.isfinite(best_hi):
            max_shift += best_hi

    delta_obs = base_sum / n
    delta_lo = (base_sum + min_shift) / n
    delta_hi = (base_sum + max_shift) / n
    return {
        "delta_obs": float(delta_obs),
        "delta_lo": float(delta_lo),
        "delta_hi": float(delta_hi),
        "certified_a_beats_b": bool(delta_hi < 0.0),
        "certified_b_beats_a": bool(delta_lo > 0.0),
        "reversals_possible": bool(delta_lo <= 0.0 <= delta_hi),
    }


def compute_breakdown_epsilon(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    tier_weights: dict,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
    max_iters: int = 50,
    cap_at_unit: bool = True,
) -> float:
    """
    Proposition 1: Exact minimum scalar epsilon* >= 0 at which the observed winner can be reversed
    under integer cell budgets u_{t,r}(eps) = floor(min(1, alpha_{t,r} * eps) * n_{t,r}).

    When cap_at_unit=True (default), epsilon is restricted to [0, 1] so the reported value
    is directly interpretable as a cell error rate on the highest-weight tier (alpha=1.0),
    returning inf if no reversal occurs within [0, 1].
    """
    pa, pb, t_arr, r, _ = validate_aligned_inputs(p_a, p_b, tiers, r_obs)
    c0, w = savage_paired_weights(
        pa, pb, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    uniq_t = np.unique(t_arr)
    cell_counts = {}
    weights_norm = {}
    max_eps = 0.0
    for t in uniq_t:
        m_t = t_arr == t
        cell_counts[t] = (int(np.sum(m_t & (r == 0))), int(np.sum(m_t & (r == 1))))
        wt = tier_weights.get(t, 0.0)
        if isinstance(wt, (tuple, list)):
            afn, afp = float(wt[0]), float(wt[1])
        else:
            afn = afp = float(wt)
        weights_norm[t] = (afn, afp)
        if afn > 0.0 and cell_counts[t][0] > 0:
            max_eps = max(max_eps, 1.0 / afn)
        if afp > 0.0 and cell_counts[t][1] > 0:
            max_eps = max(max_eps, 1.0 / afp)

    if cap_at_unit:
        max_eps = min(max_eps, 1.0)

    base_sum = float(np.sum(c0 + w * r))
    if abs(base_sum) <= 1e-15:
        return 0.0
    if max_eps <= 0.0:
        return float("inf")

    a_wins = base_sum < 0.0
    pref_by_tier = {}
    for t in uniq_t:
        m_t = t_arr == t
        w0 = w[m_t & (r == 0)]
        w1 = w[m_t & (r == 1)]
        pref_by_tier[t] = (
            prefix_best_sums(w0, minimize=not a_wins),
            prefix_best_sums(-w1, minimize=not a_wins),
        )

    def breaks_at(eps: float) -> bool:
        shift = 0.0
        for t in uniq_t:
            n0, n1 = cell_counts[t]
            afn, afp = weights_norm[t]
            u0 = int(math.floor(min(1.0, afn * eps) * n0 + 1e-12)) if afn > 0.0 else 0
            u1 = int(math.floor(min(1.0, afp * eps) * n1 + 1e-12)) if afp > 0.0 else 0
            p0, p1 = pref_by_tier[t]
            shift += p0[u0] + p1[u1]
        if a_wins:
            return (base_sum + shift) >= -1e-15
        return (base_sum + shift) <= 1e-15

    if not breaks_at(max_eps):
        return float("inf")

    lo, hi = 0.0, max_eps
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        if breaks_at(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


def compute_2d_breakdown_frontier(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    tier_x: str,
    tier_y: str,
    flip_x: str = "fn",
    flip_y: str = "fn",
    grid_x: np.ndarray | None = None,
    fixed_budgets: dict | None = None,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
    max_iters: int = 40,
) -> dict:
    """
    Proposition 1: Exact 2D monotonically non-increasing breakdown frontier (eps_x, eps_y*(eps_x))
    between two active cells (tier_x, flip_x) and (tier_y, flip_y).

    Returns dict with arrays 'eps_x', 'eps_y_star' (inf if even eps_y=1 cannot break),
    'already_broken' (bool array where eps_x alone already breaks), and 'a_wins_obs'.
    """
    pa, pb, t_arr, r, _ = validate_aligned_inputs(p_a, p_b, tiers, r_obs)
    c0, w = savage_paired_weights(
        pa, pb, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    base_sum = float(np.sum(c0 + w * r))
    a_wins = base_sum < 0.0
    if grid_x is None:
        grid_x = np.linspace(0.0, 0.25, 26)
    else:
        grid_x = np.asarray(grid_x, dtype=np.float64)

    def _cell_gains(t_name: str, flip_kind: str) -> np.ndarray:
        m = t_arr == t_name
        if flip_kind == "fn":
            return w[m & (r == 0)]
        elif flip_kind == "fp":
            return -w[m & (r == 1)]
        raise ValueError(f"flip_kind must be 'fn' or 'fp', got '{flip_kind}'")

    px = prefix_best_sums(_cell_gains(tier_x, flip_x), minimize=not a_wins)
    py = prefix_best_sums(_cell_gains(tier_y, flip_y), minimize=not a_wins)
    nx = len(px) - 1
    ny = len(py) - 1

    fixed_shift = 0.0
    if fixed_budgets:
        for t, (u0, u1) in fixed_budgets.items():
            m_t = t_arr == t
            if t == tier_x and flip_x == "fn":
                u0 = 0
            if t == tier_x and flip_x == "fp":
                u1 = 0
            if t == tier_y and flip_y == "fn":
                u0 = 0
            if t == tier_y and flip_y == "fp":
                u1 = 0
            fixed_shift += best_k_flips(w[m_t & (r == 0)], int(u0), minimize=not a_wins)
            fixed_shift += best_k_flips(-w[m_t & (r == 1)], int(u1), minimize=not a_wins)

    eps_y_star = np.empty_like(grid_x)
    already_broken = np.zeros(len(grid_x), dtype=bool)

    for idx, ex in enumerate(grid_x):
        ux = max(0, min(nx, int(math.floor(min(1.0, max(0.0, ex)) * nx + 1e-12))))
        cur_base = base_sum + fixed_shift + px[ux]
        if abs(base_sum) <= 1e-15 or (a_wins and cur_base >= -1e-15) or ((not a_wins) and cur_base <= 1e-15):
            eps_y_star[idx] = 0.0
            already_broken[idx] = True
            continue
        if ny == 0:
            eps_y_star[idx] = float("inf")
            continue
        max_total = cur_base + py[ny]
        if (a_wins and max_total < -1e-15) or ((not a_wins) and max_total > 1e-15):
            eps_y_star[idx] = float("inf")
            continue
        lo, hi = 0.0, 1.0
        for _ in range(max_iters):
            mid = 0.5 * (lo + hi)
            uy = max(0, min(ny, int(math.floor(mid * ny + 1e-12))))
            val = cur_base + py[uy]
            if (a_wins and val >= -1e-15) or ((not a_wins) and val <= 1e-15):
                hi = mid
            else:
                lo = mid
        eps_y_star[idx] = hi

    return {
        "eps_x": grid_x,
        "eps_y_star": eps_y_star,
        "already_broken": already_broken,
        "a_wins_obs": a_wins,
        "delta_obs": float(base_sum / len(r)),
    }


def milp_reference_solver(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    budgets_dict: dict | None = None,
    sesp_dict: dict | None = None,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
) -> dict:
    """
    Exact integer MILP reference solver (HiGHS via scipy.optimize.milp) for verification.
    Supports either fixed-count budgets_dict OR coupled (Se, Sp) sesp_dict.
    """
    c0, w = savage_paired_weights(
        p_a, p_b, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    r = np.asarray(r_obs, dtype=np.int64)
    t_arr = np.asarray(tiers)
    n = len(r)
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))

    rows, cols, data = [], [], []
    lb_c, ub_c = [], []
    row_id = 0

    for t in np.unique(t_arr):
        m_t = t_arr == t
        idx0 = np.flatnonzero(m_t & (r == 0))
        idx1 = np.flatnonzero(m_t & (r == 1))
        if budgets_dict is not None:
            u_fn, u_fp = budgets_dict.get(t, (0, 0))
            if len(idx0) > 0:
                for i in idx0:
                    rows.append(row_id); cols.append(i); data.append(1.0)
                lb_c.append(-np.inf); ub_c.append(float(u_fn)); row_id += 1
            if len(idx1) > 0:
                for i in idx1:
                    rows.append(row_id); cols.append(i); data.append(-1.0)
                lb_c.append(-np.inf); ub_c.append(float(u_fp - len(idx1))); row_id += 1
        elif sesp_dict is not None:
            se_min, sp_min = sesp_dict.get(t, (1.0, 1.0))
            se_min, sp_min = float(se_min), float(sp_min)
            if se_min > 0.0 and (len(idx0) > 0 or len(idx1) > 0):
                for i in idx1:
                    rows.append(row_id); cols.append(i); data.append(1.0 - se_min)
                for i in idx0:
                    rows.append(row_id); cols.append(i); data.append(-se_min)
                lb_c.append(0.0); ub_c.append(np.inf); row_id += 1
            if sp_min > 0.0 and (len(idx0) > 0 or len(idx1) > 0):
                for i in idx0:
                    rows.append(row_id); cols.append(i); data.append(-(1.0 - sp_min))
                for i in idx1:
                    rows.append(row_id); cols.append(i); data.append(sp_min)
                lb_c.append(sp_min * len(idx1) - (1.0 - sp_min) * len(idx0))
                ub_c.append(np.inf); row_id += 1

    A = csc_matrix((data, (rows, cols)), shape=(row_id, n)) if row_id > 0 else csc_matrix((1, n))
    lc = LinearConstraint(A, lb_c, ub_c) if row_id > 0 else LinearConstraint(A, [-1.0], [1.0])

    res_min = milp(c=w / n, integrality=integrality, bounds=bounds, constraints=lc)
    res_max = milp(c=-w / n, integrality=integrality, bounds=bounds, constraints=lc)
    if not (res_min.success and res_max.success):
        raise RuntimeError(f"MILP failed: min={res_min.message}, max={res_max.message}")

    c0_mean = float(np.mean(c0))
    return {
        "delta_lo": c0_mean + float(res_min.fun),
        "delta_hi": c0_mean - float(res_max.fun),
    }
