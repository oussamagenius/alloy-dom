"""
Finite-Sample PAC Envelopes, Imbens-Manski Population CIs, Cluster-Robust Error Budgets,
and Conditional-Independence Bias Formula (Theorems 2 & 3).
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta as beta_dist, binom, norm

from .exact_savage import best_k_flips, exact_alloy_paired_bounds, savage_paired_weights
from .validation import (
    validate_aligned_inputs,
    validate_delta,
    validate_rate_pair,
)


def _exact_binom_upper_quantile(m: int, p: float, tail_alpha: float) -> int:
    """Smallest integer u in [0, m] such that P(Bin(m, p) <= u) >= 1 - tail_alpha."""
    if m <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return m
    u = int(binom.ppf(1.0 - tail_alpha, m, p))
    while u < m and binom.sf(u, m, p) > tail_alpha:
        u += 1
    while u > 0 and binom.sf(u - 1, m, p) <= tail_alpha:
        u -= 1
    return max(0, min(m, u))


def pac_tier_budgets_from_audit(
    cell_counts: dict,
    audit_specs: dict,
    delta: float = 0.05,
) -> tuple[dict, dict]:
    """
    Theorem 3a: Simultaneous finite-sample (1 - delta) integer flip budgets across active
    imperfect tier cells (IID observations).

    audit_specs maps tier -> (spec_fn, spec_fp), where each spec is either:
      - tuple (k_err, m_tot): paired double-reference audit -> Clopper-Pearson + Binomial tail
      - float rate_upper:     fixed valid upper error rate -> Binomial upper tail
    """
    delta = validate_delta(delta)
    active_count = 0
    for t, (n0, n1) in cell_counts.items():
        if t not in audit_specs:
            continue
        spec_fn, spec_fp = audit_specs[t]
        for nc, sp in [(n0, spec_fn), (n1, spec_fp)]:
            if nc <= 0:
                continue
            if isinstance(sp, (tuple, list)) or float(sp) > 0.0:
                active_count += 1

    budgets = {t: (0, 0) for t in cell_counts}
    upper_rates = {t: (0.0, 0.0) for t in cell_counts}
    if active_count == 0:
        return budgets, upper_rates

    alpha_cell = delta / float(active_count)
    for t, (n0, n1) in cell_counts.items():
        if t not in audit_specs:
            continue
        spec_fn, spec_fp = audit_specs[t]
        u_pair = [0, 0]
        r_pair = [0.0, 0.0]
        for idx, (nc, sp) in enumerate([(n0, spec_fn), (n1, spec_fp)]):
            if nc <= 0:
                continue
            if isinstance(sp, (tuple, list)):
                k_err, m_tot = int(sp[0]), int(sp[1])
                if m_tot <= 0 or k_err >= m_tot:
                    p_hi = 1.0
                else:
                    p_hi = float(beta_dist.ppf(1.0 - alpha_cell / 2.0, k_err + 1, m_tot - k_err))
                u_pair[idx] = _exact_binom_upper_quantile(nc, p_hi, alpha_cell / 2.0)
                r_pair[idx] = p_hi
            else:
                rate = float(sp)
                if rate > 0.0:
                    u_pair[idx] = _exact_binom_upper_quantile(nc, rate, alpha_cell)
                    r_pair[idx] = rate
        budgets[t] = (u_pair[0], u_pair[1])
        upper_rates[t] = (r_pair[0], r_pair[1])
    return budgets, upper_rates


def wsr_cluster_upper_budget(
    cluster_sizes: np.ndarray,
    rate_upper: float,
    alpha: float = 0.05,
) -> int:
    """
    Theorem 3c: Distribution-free finite-sample upper bound on total flips sum_g X_g
    across independent patients/clusters of sizes m_g, valid under ARBITRARY intra-patient
    correlation (X_g in [0, m_g], E[X_g] <= rate_upper * m_g).

    Takes min(n_c, u_Hoeffding, u_Bernstein) — deterministic before seeing errors, so no
    extra union bound is required.
    """
    alpha = validate_delta(alpha)
    m = np.asarray(cluster_sizes, dtype=np.float64)
    m = m[m > 0]
    n_c = int(round(float(np.sum(m))))
    r = float(rate_upper)
    if n_c <= 0 or r <= 0.0:
        return 0
    if r >= 1.0:
        return n_c

    s2 = float(np.sum(m * m))
    m_max = float(np.max(m))
    ln_inv_a = math.log(1.0 / max(alpha, 1e-15))

    # Weighted Hoeffding bound
    u_h = int(math.ceil(r * n_c + math.sqrt(0.5 * s2 * ln_inv_a) - 1e-12))

    # Worst-case Bernstein variance under arbitrary intra-cluster correlation:
    # Var(X_g) <= m_g^2 * q_g * (1 - q_g) <= m_g^2 * min(r*(1-r), 0.25) for r<=0.5 else 0.25
    v_factor = r * (1.0 - r) if r <= 0.5 else 0.25
    v_sum = v_factor * s2
    b_term = m_max * ln_inv_a / 3.0
    t_b = b_term + math.sqrt(b_term * b_term + 2.0 * v_sum * ln_inv_a)
    u_b = int(math.ceil(r * n_c + t_b - 1e-12))

    return max(0, min(n_c, min(u_h, u_b)))


def cluster_pac_tier_budgets(
    tiers: np.ndarray,
    r_obs: np.ndarray,
    cluster_ids: np.ndarray,
    rate_dict: dict,
    delta: float = 0.05,
) -> dict:
    """
    Theorem 3c: Simultaneous (1 - delta) cluster-robust flip budgets across all active imperfect
    tier cells (valid under arbitrary intra-patient correlation).
    """
    delta = validate_delta(delta)
    t_arr = np.asarray(tiers)
    r = np.asarray(r_obs, dtype=np.int64)
    cids = np.asarray(cluster_ids)
    uniq_t = np.unique(t_arr)

    active = []
    for t in uniq_t:
        rfn, rfp = validate_rate_pair(rate_dict.get(t, (0.0, 0.0)), tier=t)
        m_t = t_arr == t
        if float(rfn) > 0.0 and np.any(m_t & (r == 0)):
            active.append((t, 0, float(rfn)))
        if float(rfp) > 0.0 and np.any(m_t & (r == 1)):
            active.append((t, 1, float(rfp)))

    budgets = {t: (0, 0) for t in uniq_t}
    if not active:
        return budgets

    alpha_cell = delta / float(len(active))
    tmp = {t: [0, 0] for t in uniq_t}
    for t, r_val, r_up in active:
        mask = (t_arr == t) & (r == r_val)
        _, counts = np.unique(cids[mask], return_counts=True)
        tmp[t][r_val] = wsr_cluster_upper_budget(counts, r_up, alpha=alpha_cell)
    return {t: (tmp[t][0], tmp[t][1]) for t in uniq_t}


def imbens_manski_critical_value(
    width: float,
    se_lo: float,
    se_hi: float,
    delta: float = 0.05,
) -> float:
    """
    Theorem 3b: Solve Imbens & Manski (2004, Econometrica) critical value c_bar in
    [z_{1-delta}, z_{1-delta/2}] satisfying:
      Phi(c_bar + max(0, width) / max(se_lo, se_hi)) - Phi(-c_bar) = 1 - delta.
    """
    delta = validate_delta(delta)
    z_one = float(norm.ppf(1.0 - delta))
    z_two = float(norm.ppf(1.0 - delta / 2.0))
    se_max = max(float(se_lo), float(se_hi))
    w_pos = max(0.0, float(width))
    if se_max <= 1e-15:
        return z_two
    ratio = w_pos / se_max
    if ratio >= 30.0:
        return z_one
    if ratio <= 1e-12:
        return z_two

    def f(c: float) -> float:
        return float(norm.cdf(c + ratio) - norm.cdf(-c) - (1.0 - delta))

    if f(z_one) >= 0.0:
        return z_one
    if f(z_two) <= 0.0:
        return z_two
    return float(brentq(f, z_one, z_two, xtol=1e-10))


def _bootstrap_alloy_samples(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    rate_dict: dict,
    rule: str,
    p_thresh: float,
    dca_range: tuple[float, float],
    eps_clip: float,
    n_boot: int,
    cluster_ids: np.ndarray | None,
    seed: int,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Internal helper returning point sharp bounds and bootstrap arrays (obs_b, lo_b, hi_b)."""
    pa, pb, t_arr, r, cids_val = validate_aligned_inputs(p_a, p_b, tiers, r_obs, cluster_ids=cluster_ids)
    uniq_t = np.unique(t_arr)

    budgets_pt = {}
    for t in uniq_t:
        rfn, rfp = validate_rate_pair(rate_dict.get(t, (0.0, 0.0)), tier=t)
        m_t = t_arr == t
        n0 = int(np.sum(m_t & (r == 0)))
        n1 = int(np.sum(m_t & (r == 1)))
        u0 = max(0, min(n0, int(math.ceil(float(rfn) * n0 - 1e-12)))) if float(rfn) > 0.0 else 0
        u1 = max(0, min(n1, int(math.ceil(float(rfp) * n1 - 1e-12)))) if float(rfp) > 0.0 else 0
        budgets_pt[t] = (u0, u1)

    pt = exact_alloy_paired_bounds(
        pa, pb, t_arr, r, budgets_pt,
        rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip,
    )
    c0, w = savage_paired_weights(
        pa, pb, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    base_i = c0 + w * r

    # Pre-encode active imperfect cells as compact int8 IDs and signed flip gains
    # to eliminate string array slicing and comparisons inside the bootstrap loop.
    cell_id = np.full(len(r), -1, dtype=np.int16)
    gain = np.zeros(len(r), dtype=np.float64)
    cell_rates: list[float] = []
    for t in uniq_t:
        rfn, rfp = rate_dict.get(t, (0.0, 0.0))
        m_t = t_arr == t
        if float(rfn) > 0.0:
            m0 = m_t & (r == 0)
            if np.any(m0):
                cid = len(cell_rates)
                cell_rates.append(float(rfn))
                cell_id[m0] = cid
                gain[m0] = w[m0]
        if float(rfp) > 0.0:
            m1 = m_t & (r == 1)
            if np.any(m1):
                cid = len(cell_rates)
                cell_rates.append(float(rfp))
                cell_id[m1] = cid
                gain[m1] = -w[m1]
    n_active = len(cell_rates)

    rng = np.random.default_rng(seed)
    if cluster_ids is not None:
        cids = np.asarray(cluster_ids)
        uniq_c, inv = np.unique(cids, return_inverse=True)
        grp_idx = [np.flatnonzero(inv == g) for g in range(len(uniq_c))]
        g_cnt = len(grp_idx)
        idx_mat = None
    else:
        n = len(r)
        idx_mat = rng.integers(0, n, size=(n_boot, n)) if (n_boot * n <= 2_500_000) else None

    obs_b = np.empty(n_boot, dtype=np.float64)
    lo_b = np.empty(n_boot, dtype=np.float64)
    hi_b = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        if cluster_ids is not None:
            chosen = rng.integers(0, g_cnt, size=g_cnt)
            idx = np.concatenate([grp_idx[g] for g in chosen])
        elif idx_mat is not None:
            idx = idx_mat[b]
        else:
            idx = rng.integers(0, n, size=n)

        base = float(base_i[idx].sum())
        mn_s = 0.0
        mx_s = 0.0
        if n_active > 0:
            c_sub = cell_id[idx]
            g_sub = gain[idx]
            for cid in range(n_active):
                g_c = g_sub[c_sub == cid]
                nc = g_c.size
                if nc == 0:
                    continue
                uc = int(math.ceil(cell_rates[cid] * nc - 1e-12))
                if uc > nc:
                    uc = nc
                elif uc <= 0:
                    continue
                mn_s += best_k_flips(g_c, uc, True)
                mx_s += best_k_flips(g_c, uc, False)
        denom = float(idx.size)
        obs_b[b] = base / denom
        lo_b[b] = (base + mn_s) / denom
        hi_b[b] = (base + mx_s) / denom

    return pt, obs_b, lo_b, hi_b


def imbens_manski_alloy_ci(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    rate_dict: dict,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    n_boot: int = 400,
    cluster_ids: np.ndarray | None = None,
    delta: float = 0.05,
    seed: int = 42,
    eps_clip: float = 1e-4,
) -> dict:
    """
    Theorem 3b: Population (1 - delta) Imbens-Manski confidence interval on sharp AlloyDom
    bounds, with optional patient-cluster bootstrap.
    """
    delta = validate_delta(delta)
    pt, obs_b, lo_b, hi_b = _bootstrap_alloy_samples(
        p_a, p_b, tiers, r_obs, rate_dict, rule, p_thresh, dca_range,
        eps_clip, n_boot, cluster_ids, seed,
    )
    se_lo = float(np.std(lo_b, ddof=1)) if n_boot > 1 else 0.0
    se_hi = float(np.std(hi_b, ddof=1)) if n_boot > 1 else 0.0
    width = max(0.0, pt["delta_hi"] - pt["delta_lo"])
    c_bar = imbens_manski_critical_value(width, se_lo, se_hi, delta=delta)
    im_lo = float(pt["delta_lo"] - c_bar * se_lo)
    im_hi = float(pt["delta_hi"] + c_bar * se_hi)

    a2 = delta / 2.0
    obs_ci_lo = float(np.quantile(obs_b, a2))
    obs_ci_hi = float(np.quantile(obs_b, 1.0 - a2))

    # One-sided normal endpoint p-value for H0: mu_hi >= 0 or mu_lo <= 0
    z_a = float(pt["delta_hi"] / se_hi) if se_hi > 1e-15 else (-np.inf if pt["delta_hi"] < 0 else np.inf)
    z_b = float(pt["delta_lo"] / se_lo) if se_lo > 1e-15 else (np.inf if pt["delta_lo"] > 0 else -np.inf)
    p_a_beats_b = float(norm.cdf(z_a))
    p_b_beats_a = float(norm.sf(z_b))

    return {
        "delta_obs": pt["delta_obs"],
        "obs_ci_lo": obs_ci_lo,
        "obs_ci_hi": obs_ci_hi,
        "naive_sig_p05": bool(obs_ci_hi < 0.0 or obs_ci_lo > 0.0),
        "delta_lo": pt["delta_lo"],
        "delta_hi": pt["delta_hi"],
        "se_lo": se_lo,
        "se_hi": se_hi,
        "c_bar_im": c_bar,
        "im_lo": im_lo,
        "im_hi": im_hi,
        "p_im_a_beats_b": p_a_beats_b,
        "p_im_b_beats_a": p_b_beats_a,
        "p_im_two_sided": float(min(1.0, 2.0 * min(p_a_beats_b, p_b_beats_a))),
        "im_cert_a_beats_b": bool(im_hi < 0.0),
        "im_cert_b_beats_a": bool(im_lo > 0.0),
        "im_cert_either": bool(im_hi < 0.0 or im_lo > 0.0),
    }


def paired_bootstrap_alloy_ci(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    rate_dict: dict,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    n_boot: int = 400,
    cluster_ids: np.ndarray | None = None,
    delta: float = 0.05,
    seed: int = 42,
    eps_clip: float = 1e-4,
) -> dict:
    """
    Paired nonparametric (or patient-cluster) bootstrap CI on both observed Delta_L(R)
    and sharp AlloyDom bounds [delta_lo, delta_hi].
    """
    pt, obs_b, lo_b, hi_b = _bootstrap_alloy_samples(
        p_a, p_b, tiers, r_obs, rate_dict, rule, p_thresh, dca_range,
        eps_clip, n_boot, cluster_ids, seed,
    )
    a2 = delta / 2.0
    obs_ci_lo = float(np.quantile(obs_b, a2))
    obs_ci_hi = float(np.quantile(obs_b, 1.0 - a2))
    lo_ci_lo = float(np.quantile(lo_b, a2))
    hi_ci_hi = float(np.quantile(hi_b, 1.0 - a2))
    p_naive = 2.0 * min(float(np.mean(obs_b <= 0.0)), float(np.mean(obs_b >= 0.0)))
    p_naive = max(1.0 / (n_boot + 1.0), min(1.0, p_naive))

    return {
        "delta_obs": pt["delta_obs"],
        "obs_ci_lo": obs_ci_lo,
        "obs_ci_hi": obs_ci_hi,
        "naive_sig_p05": bool(obs_ci_hi < 0.0 or obs_ci_lo > 0.0),
        "p_naive_boot": p_naive,
        "delta_lo": pt["delta_lo"],
        "delta_hi": pt["delta_hi"],
        "ci_lo": lo_ci_lo,
        "ci_hi": hi_ci_hi,
        "alloy_proof_a_beats_b": bool(hi_ci_hi < 0.0),
        "alloy_proof_b_beats_a": bool(lo_ci_lo > 0.0),
        "alloy_proof_either": bool(hi_ci_hi < 0.0 or lo_ci_lo > 0.0),
    }


def rogan_gladen_ci_baseline(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    r_obs: np.ndarray,
    sesp_dict: dict,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    n_boot: int = 300,
    delta: float = 0.05,
    seed: int = 42,
    eps_clip: float = 1e-4,
) -> dict:
    """
    Classical Conditional-Independence adjusted paired difference (Rogan-Gladen / Natarajan)
    with paired nonparametric bootstrap (1 - delta) CI.
    """
    c0, w = savage_paired_weights(
        p_a, p_b, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    r = np.asarray(r_obs, dtype=np.float64)
    t_arr = np.asarray(tiers)
    y_adj = np.empty_like(r)
    for t in np.unique(t_arr):
        se, sp = sesp_dict.get(t, (1.0, 1.0))
        denom = max(float(se) + float(sp) - 1.0, 1e-6)
        m_t = t_arr == t
        y_adj[m_t] = (r[m_t] - (1.0 - float(sp))) / denom

    d_i = c0 + w * y_adj
    est = float(np.mean(d_i))
    rng = np.random.default_rng(seed)
    n = len(d_i)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, min(n_boot, 2_000_000 // max(n, 1)))
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, n, size=(e - s, n))
        boot_vals[s:e] = d_i[idx].mean(axis=1)
    ci_lo = float(np.quantile(boot_vals, delta / 2.0))
    ci_hi = float(np.quantile(boot_vals, 1.0 - delta / 2.0))
    return {
        "delta_rg": est,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "certified_a_beats_b": bool(ci_hi < 0.0),
        "certified_b_beats_a": bool(ci_lo > 0.0),
    }


def incorporation_bias_formula(
    p_a: np.ndarray,
    p_b: np.ndarray,
    tiers: np.ndarray,
    y_true: np.ndarray,
    r_obs: np.ndarray,
    sesp_dict: dict,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    eps_clip: float = 1e-4,
) -> float:
    """
    Evaluate the exact closed-form Rogan-Gladen / Natarajan asymptotic bias formula
    (Theorem 2 in THEORY_PROOFS.md) on a sample:
      sum_t [P(T=t) / (Se_t + Sp_t - 1)] * sum_{y in {0,1}} P(Y=y|T=t) Cov(w, R-Y | T=t, Y=y).
    """
    _, w = savage_paired_weights(
        p_a, p_b, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
    )
    t_arr = np.asarray(tiers)
    y = np.asarray(y_true, dtype=np.float64)
    r = np.asarray(r_obs, dtype=np.float64)
    err = r - y
    n = float(len(y))
    total_bias = 0.0
    for t in np.unique(t_arr):
        m_t = t_arr == t
        nt = float(np.sum(m_t))
        if nt <= 0:
            continue
        se, sp = sesp_dict.get(t, (1.0, 1.0))
        denom = float(se) + float(sp) - 1.0
        if denom <= 1e-12:
            continue
        inner = 0.0
        for yv in (0.0, 1.0):
            m_ty = m_t & (y == yv)
            nty = float(np.sum(m_ty))
            if nty <= 1:
                continue
            w_sub = w[m_ty]
            e_sub = err[m_ty]
            cov = float(np.mean((w_sub - np.mean(w_sub)) * (e_sub - np.mean(e_sub))))
            inner += (nty / nt) * cov
        total_bias += (nt / n) * (inner / denom)
    return float(total_bias)


# Backward-compatible legacy alias (retained for v0.1.0 callers)
theorem3_bias_formula = incorporation_bias_formula
