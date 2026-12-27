"""
Full Consolidated Experimental Campaign (D1-D6) for AlloyDom.
Driven by configs/campaign_config.yaml, CPU only (0 EUR GPU), read-only clinical CSVs.
Generates outputs/tables/*.csv, outputs/campaign_summary.json, and outputs/manifest_hashes.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from scipy.stats import norm

from alloy_dom import (
    IARC_MODEL_COLS,
    check_strict_partial_order,
    cluster_pac_tier_budgets,
    compute_2d_breakdown_frontier,
    compute_breakdown_epsilon,
    exact_alloy_paired_bounds,
    exact_alloy_sesp_bounds,
    imbens_manski_alloy_ci,
    incorporation_bias_formula,
    load_buet,
    load_ddi,
    load_ham10000,
    load_iarc_150,
    load_iarc_paired,
    load_isic2018,
    load_pad_ufes,
    milp_reference_solver,
    pac_tier_budgets_from_audit,
    paired_loss_diff,
    rogan_gladen_ci_baseline,
    run_dominance_tournament,
    savage_paired_weights,
)

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "campaign_config.yaml"
TABLES_DIR = ROOT / "outputs" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_sanitize(obj):
    """Convert non-finite floats to strict JSON representations (NaN -> None, +/-Inf -> string)."""
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _parse_audit_specs(d: dict) -> dict:
    """Parse YAML audit spec dict mapping tier -> (spec_fn, spec_fp), where each spec is float or (k, m)."""
    out = {}
    for k, v in d.items():
        pair = []
        for elem in v:
            if isinstance(elem, (list, tuple)):
                pair.append((int(elem[0]), int(elem[1])))
            else:
                pair.append(float(elem))
        out[k] = (pair[0], pair[1])
    return out


# =============================================================================
# D1: Exactness vs MILP HiGHS (150 instances x 5 rules) & CPU Runtime Scaling
# =============================================================================
def run_d1(cfg: dict) -> dict:
    print("=== [D1] Exactness vs MILP HiGHS (5 Proper Rules) & Runtime Scaling ===", flush=True)
    d1c = cfg["d1_exactness_runtime"]
    rules = cfg["statistical"]["rules_all"]
    p_t = float(cfg["statistical"]["p_thresh_cost"])
    dca = tuple(cfg["statistical"]["dca_range"])
    rng = np.random.default_rng(int(d1c["seed"]))
    tier_names = np.array(["histo", "follow_up", "consensus"])

    rows = []
    for inst in range(int(d1c["n_instances"])):
        n = int(rng.choice(d1c["n_sizes"]))
        tiers = rng.choice(tier_names, size=n, p=[0.35, 0.40, 0.25])
        y = rng.integers(0, 2, size=n)
        r = y.copy()
        for idx in range(n):
            if tiers[idx] == "follow_up" and y[idx] == 1 and rng.uniform() < 0.15:
                r[idx] = 0
            elif tiers[idx] == "consensus" and rng.uniform() < 0.22:
                r[idx] = 1 - y[idx]
        pa = np.clip(expit(1.2 * (y - 0.5) + rng.normal(0, 0.9, n)), 0.01, 0.99)
        pb = np.clip(expit(0.95 * (y - 0.5) + rng.normal(0, 1.0, n)), 0.01, 0.99)
        budgets = {
            "histo": (0, 0),
            "follow_up": (int(rng.integers(0, 5)), int(rng.integers(0, 2))),
            "consensus": (int(rng.integers(0, 6)), int(rng.integers(0, 5))),
        }
        sesp = {
            "histo": (1.0, 1.0),
            "follow_up": (float(rng.uniform(0.75, 0.95)), float(rng.uniform(0.90, 1.0))),
            "consensus": (float(rng.uniform(0.65, 0.90)), float(rng.uniform(0.70, 0.95))),
        }
        tw = {"histo": 0.0, "follow_up": 0.3, "consensus": 1.0}
        for rule in rules:
            fb = exact_alloy_paired_bounds(pa, pb, tiers, r, budgets, rule=rule, p_thresh=p_t, dca_range=dca)
            rb = milp_reference_solver(pa, pb, tiers, r, budgets_dict=budgets, rule=rule, p_thresh=p_t, dca_range=dca)
            err_b = max(abs(fb["delta_lo"] - rb["delta_lo"]), abs(fb["delta_hi"] - rb["delta_hi"]))

            fs = exact_alloy_sesp_bounds(pa, pb, tiers, r, sesp, rule=rule, p_thresh=p_t, dca_range=dca)
            rs = milp_reference_solver(pa, pb, tiers, r, sesp_dict=sesp, rule=rule, p_thresh=p_t, dca_range=dca)
            err_s = max(abs(fs["delta_lo"] - rs["delta_lo"]), abs(fs["delta_hi"] - rs["delta_hi"]))

            eps_s = compute_breakdown_epsilon(pa, pb, tiers, r, tw, rule=rule, p_thresh=p_t, dca_range=dca)
            eps_ok = True
            if math.isfinite(eps_s) and eps_s > 0.0:
                def _ev(ev: float) -> dict:
                    bd = {}
                    for tk, wtk in tw.items():
                        m = tiers == tk
                        bd[tk] = (
                            int(math.floor(min(1.0, wtk * ev) * int(np.sum(m & (r == 0))) + 1e-12)),
                            int(math.floor(min(1.0, wtk * ev) * int(np.sum(m & (r == 1))) + 1e-12)),
                        )
                    return exact_alloy_paired_bounds(pa, pb, tiers, r, bd, rule=rule, p_thresh=p_t, dca_range=dca)
                hi_r = _ev(eps_s + 1e-6)
                lo_r = _ev(max(0.0, eps_s - 1e-6))
                if fb["delta_obs"] < 0:
                    eps_ok = (hi_r["delta_hi"] >= -1e-12) and (lo_r["delta_hi"] < 1e-12 or eps_s <= 2e-6)
                else:
                    eps_ok = (hi_r["delta_lo"] <= 1e-12) and (lo_r["delta_lo"] > -1e-12 or eps_s <= 2e-6)

            rows.append({
                "instance": inst, "n": n, "rule": rule,
                "err_budget_vs_milp": err_b,
                "err_sesp_vs_milp": err_s,
                "eps_star": eps_s if math.isfinite(eps_s) else np.inf,
                "eps_star_ok": bool(eps_ok),
            })

    df_ex = pd.DataFrame(rows)
    df_ex.to_csv(TABLES_DIR / "d1_exactness_vs_milp.csv", index=False)

    # Single-core CPU runtime scaling up to N=100,000
    rt_rows = []
    reps = int(d1c["runtime_repeats"])
    for n_rt in d1c["runtime_n_grid"]:
        n_rt = int(n_rt)
        tiers_rt = rng.choice(tier_names, size=n_rt, p=[0.40, 0.45, 0.15])
        r_rt = rng.integers(0, 2, size=n_rt)
        pa_rt = rng.uniform(0.01, 0.99, size=n_rt)
        pb_rt = rng.uniform(0.01, 0.99, size=n_rt)
        bd_rt = {"histo": (0, 0), "follow_up": (int(0.015 * n_rt), 0), "consensus": (int(0.08 * n_rt), 0)}
        tw_rt = {"histo": 0.0, "follow_up": 0.2, "consensus": 1.0}
        t_bounds = []
        t_eps = []
        for _ in range(reps):
            t0 = time.perf_counter()
            exact_alloy_paired_bounds(pa_rt, pb_rt, tiers_rt, r_rt, bd_rt, rule="brier")
            t_bounds.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            compute_breakdown_epsilon(pa_rt, pb_rt, tiers_rt, r_rt, tw_rt, rule="brier")
            t_eps.append((time.perf_counter() - t1) * 1000.0)
        rt_rows.append({
            "n": n_rt,
            "bounds_median_ms": round(float(np.median(t_bounds)), 3),
            "bounds_p95_ms": round(float(np.quantile(t_bounds, 0.95)), 3),
            "eps_star_median_ms": round(float(np.median(t_eps)), 3),
        })
        print(f"  N={n_rt:6d} | Th1 bounds={rt_rows[-1]['bounds_median_ms']:6.2f} ms | eps*={rt_rows[-1]['eps_star_median_ms']:6.2f} ms", flush=True)

    df_rt = pd.DataFrame(rt_rows)
    df_rt.to_csv(TABLES_DIR / "d1_runtime_scaling.csv", index=False)

    max_err_b = float(df_ex["err_budget_vs_milp"].max())
    max_err_s = float(df_ex["err_sesp_vs_milp"].max())
    eps_ok_cnt = int(df_ex["eps_star_ok"].sum())
    print(f"  [D1 SUMMARY] {len(df_ex)} checks | max_err_budget={max_err_b:.2e} | max_err_sesp={max_err_s:.2e} | eps*_ok={eps_ok_cnt}/{len(df_ex)}", flush=True)
    return {
        "n_checks_per_solver": len(df_ex),
        "max_err_budget_vs_milp": max_err_b,
        "max_err_sesp_vs_milp": max_err_s,
        "eps_star_ok": f"{eps_ok_cnt}/{len(df_ex)}",
        "runtime_n100k_bounds_ms": float(df_rt.loc[df_rt["n"] == 100000, "bounds_median_ms"].iloc[0]),
    }


# =============================================================================
# D2: Synthetic Calibration & Incorporation Mirage (1,000 MC reps, 2 regimes)
# =============================================================================
def _sample_synthetic_batch(rng: np.random.Generator, n: int, rho_inc: float, regime: str):
    """Generate (pa, pb, tiers, y, r, true_rates, oracle_sesp)."""
    if regime == "equipoise":
        # Clinically close models (Model A slightly truly better than Model B) with strong consensus tier (50%)
        tiers = rng.choice(["histo", "follow_up", "consensus"], size=n, p=[0.25, 0.25, 0.50])
        y = (rng.uniform(size=n) < 0.35).astype(np.int64)
        pa = np.clip(expit(1.30 * (y - 0.5) + rng.normal(0, 0.85, n)), 0.01, 0.99)
        pb = np.clip(expit(1.22 * (y - 0.5) + rng.normal(0, 0.85, n)), 0.01, 0.99)
        p_fn_cons, p_fp_cons = 0.25, 0.12
        p_fn_fu, p_fp_fu = 0.03, 0.0
    else:
        # Preserved distant_prereg regime from initial pre-registered pilot
        tiers = rng.choice(["histo", "follow_up", "consensus"], size=n, p=[0.40, 0.40, 0.20])
        y = (rng.uniform(size=n) < 0.35).astype(np.int64)
        pa = np.clip(expit(1.10 * (y - 0.5) + rng.normal(0, 0.95, n)), 0.01, 0.99)
        pb = np.clip(expit(1.45 * (y - 0.5) + rng.normal(0, 0.85, n)), 0.01, 0.99)
        p_fn_cons, p_fp_cons = 0.20, 0.10
        p_fn_fu, p_fp_fu = 0.02, 0.0

    r = y.copy()
    # Follow-up: mild FN errors
    m_fu_pos = (tiers == "follow_up") & (y == 1)
    r[m_fu_pos] = (rng.uniform(size=int(np.sum(m_fu_pos))) > p_fn_fu).astype(np.int64)

    # Consensus: genuine Binomial FN/FP counts aligned with incorporation strength rho_inc
    _, w = savage_paired_weights(pa, pb, rule="brier")
    m_c_pos = np.flatnonzero((tiers == "consensus") & (y == 1))
    m_c_neg = np.flatnonzero((tiers == "consensus") & (y == 0))
    k_fn = int(rng.binomial(len(m_c_pos), p_fn_cons)) if len(m_c_pos) > 0 else 0
    k_fp = int(rng.binomial(len(m_c_neg), p_fp_cons)) if len(m_c_neg) > 0 else 0
    if k_fn > 0:
        # Under Model A truly beating B (delta_L < 0), flipping Y=1 -> R=0 where w_i is most positive
        # pushes observed Delta_L(R) MORE negative? No: R=0 removes +w_i, so flipping where w_i < 0
        # makes R look worse for A (pushes Delta_L(R) POSITIVE -> favors B!).
        # Generalize cleanly: choose flips that shift Delta_L toward wrong sign via -w (for FN) and +w (for FP)
        target_sign = 1.0 if regime == "equipoise" else -1.0
        # On I_{cons, Y=1}: changing Y->R=0 shifts Delta_L by -w_i
        util_fn = (-target_sign * w[m_c_pos]) / max(float(np.std(w[m_c_pos])), 1e-6)
        score_fn = rho_inc * util_fn + math.sqrt(max(0.0, 1.0 - rho_inc ** 2)) * rng.normal(size=len(m_c_pos))
        r[m_c_pos[np.argsort(-score_fn)[:k_fn]]] = 0
    if k_fp > 0:
        # On I_{cons, Y=0}: changing Y->R=1 shifts Delta_L by +w_i
        target_sign = 1.0 if regime == "equipoise" else -1.0
        util_fp = (target_sign * w[m_c_neg]) / max(float(np.std(w[m_c_neg])), 1e-6)
        score_fp = rho_inc * util_fp + math.sqrt(max(0.0, 1.0 - rho_inc ** 2)) * rng.normal(size=len(m_c_neg))
        r[m_c_neg[np.argsort(-score_fp)[:k_fp]]] = 1

    # Compute exact conditional error rates P(Y != r | T=t, R=r) for population spec
    prev = 0.35
    def _cell_err(se: float, sp: float) -> tuple[float, float]:
        p_r1 = prev * se + (1.0 - prev) * (1.0 - sp)
        p_r0 = 1.0 - p_r1
        r_fn = (prev * (1.0 - se)) / max(p_r0, 1e-9)
        r_fp = ((1.0 - prev) * (1.0 - sp)) / max(p_r1, 1e-9)
        return float(min(1.0, r_fn)), float(min(1.0, r_fp))

    rates = {
        "histo": (0.0, 0.0),
        "follow_up": _cell_err(1.0 - p_fn_fu, 1.0 - p_fp_fu),
        "consensus": _cell_err(1.0 - p_fn_cons, 1.0 - p_fp_cons),
    }
    sesp = {
        "histo": (1.0, 1.0),
        "follow_up": (1.0 - p_fn_fu, 1.0 - p_fp_fu),
        "consensus": (1.0 - p_fn_cons, 1.0 - p_fp_cons),
    }
    return pa, pb, tiers, y, r, rates, sesp


def run_d2(cfg: dict) -> dict:
    print("\n=== [D2] Synthetic Calibration & Incorporation Mirage (1,000 MC reps x 2 regimes) ===", flush=True)
    d2c = cfg["d2_synthetic_incorporation"]
    n = int(d2c["n_sample"])
    n_reps = int(d2c["n_reps"])
    n_boot = int(d2c["n_boot"])
    delta = float(cfg["statistical"]["delta"])
    rng = np.random.default_rng(int(d2c["seed"]))

    # First estimate true population mu_L accurately (N=250,000) per regime
    mu_true_map = {}
    for reg in d2c["regimes"]:
        pa_b, pb_b, _, y_b, _, _, _ = _sample_synthetic_batch(rng, 250_000, 0.0, reg)
        mu_true_map[reg] = paired_loss_diff(pa_b, pb_b, y_b, rule="brier")
        print(f"  True population mu_L ({reg}): {mu_true_map[reg]:+.5f}", flush=True)

    rows = []
    th2_rows = []
    for reg in d2c["regimes"]:
        mu_true = mu_true_map[reg]
        a_truly_wins = mu_true < 0.0
        for rho in d2c["rho_grid"]:
            rho = float(rho)
            # Theorem 2 large-sample closed-form incorporation-bias check
            pa_t, pb_t, t_t, y_t, r_t, _, sesp_t = _sample_synthetic_batch(rng, int(d2c["bias_check_n"]), rho, reg)
            d_t = paired_loss_diff(pa_t, pb_t, y_t, rule="brier")
            rg_t = rogan_gladen_ci_baseline(pa_t, pb_t, t_t, r_t, sesp_t, rule="brier", n_boot=5, seed=1)
            emp_b = rg_t["delta_rg"] - d_t
            theo_b = incorporation_bias_formula(pa_t, pb_t, t_t, y_t, r_t, sesp_t, rule="brier")
            th2_rows.append({
                "regime": reg, "rho_inc": rho, "mu_true": round(mu_true, 6),
                "emp_bias": round(emp_b, 6), "theory_bias": round(theo_b, 6),
                "abs_diff": round(abs(emp_b - theo_b), 7),
            })

            c_naive = c_rg = c_plugin = c_im = c_pac = 0
            fc_rg = fc_im = fc_pac = 0
            widths_im = []
            widths_pac = []
            for rep in range(n_reps):
                pa, pb, tiers, y, r, rates, sesp = _sample_synthetic_batch(rng, n, rho, reg)
                d_sample = paired_loss_diff(pa, pb, y, rule="brier")

                # 1. Rogan-Gladen oracle Se/Sp CI baseline
                rg = rogan_gladen_ci_baseline(pa, pb, tiers, r, sesp, rule="brier", n_boot=n_boot, delta=delta, seed=rep)
                if rg["ci_lo"] <= mu_true <= rg["ci_hi"]:
                    c_rg += 1
                if (a_truly_wins and rg["certified_b_beats_a"]) or ((not a_truly_wins) and rg["certified_a_beats_b"]):
                    fc_rg += 1

                # 2. Plug-in sharp bounds & Imbens-Manski population CI
                im = imbens_manski_alloy_ci(pa, pb, tiers, r, rates, rule="brier", n_boot=n_boot, delta=delta, seed=rep + 5000)
                if im["obs_ci_lo"] <= mu_true <= im["obs_ci_hi"]:
                    c_naive += 1
                if im["delta_lo"] - 1e-12 <= mu_true <= im["delta_hi"] + 1e-12:
                    c_plugin += 1
                if im["im_lo"] <= mu_true <= im["im_hi"]:
                    c_im += 1
                if (a_truly_wins and im["im_cert_b_beats_a"]) or ((not a_truly_wins) and im["im_cert_a_beats_b"]):
                    fc_im += 1
                widths_im.append(im["im_hi"] - im["im_lo"])

                # 3. Finite-sample exact PAC bounds (sample-level target d_sample)
                cc = {
                    t: (int(np.sum((tiers == t) & (r == 0))), int(np.sum((tiers == t) & (r == 1))))
                    for t in np.unique(tiers)
                }
                bd_pac, _ = pac_tier_budgets_from_audit(cc, rates, delta=delta)
                al = exact_alloy_paired_bounds(pa, pb, tiers, r, bd_pac, rule="brier")
                if al["delta_lo"] - 1e-12 <= d_sample <= al["delta_hi"] + 1e-12:
                    c_pac += 1
                if (d_sample < 0 and al["certified_b_beats_a"]) or (d_sample > 0 and al["certified_a_beats_b"]):
                    fc_pac += 1
                widths_pac.append(al["delta_hi"] - al["delta_lo"])

            row = {
                "regime": reg, "rho_inc": rho, "n_reps": n_reps, "mu_true": round(mu_true, 5),
                "cov_naive_pct": round(100.0 * c_naive / n_reps, 1),
                "cov_rg_ci_pct": round(100.0 * c_rg / n_reps, 1),
                "cov_plugin_bounds_pct": round(100.0 * c_plugin / n_reps, 1),
                "cov_im_pct": round(100.0 * c_im / n_reps, 1),
                "cov_alloy_pac_pct": round(100.0 * c_pac / n_reps, 1),
                "false_cert_rg_pct": round(100.0 * fc_rg / n_reps, 1),
                "false_cert_im_pct": round(100.0 * fc_im / n_reps, 1),
                "false_cert_pac_pct": round(100.0 * fc_pac / n_reps, 1),
                "mean_width_im": round(float(np.mean(widths_im)), 4),
                "mean_width_pac": round(float(np.mean(widths_pac)), 4),
            }
            rows.append(row)
            print(f"  [{reg:14s} | rho={rho:.1f}] Naive={row['cov_naive_pct']:5.1f}% | RG-CI={row['cov_rg_ci_pct']:5.1f}% "
                  f"(FC={row['false_cert_rg_pct']:5.1f}%) | PlugIn={row['cov_plugin_bounds_pct']:5.1f}% | IM={row['cov_im_pct']:5.1f}% | PAC={row['cov_alloy_pac_pct']:5.1f}%", flush=True)

    df_d2 = pd.DataFrame(rows)
    df_th2 = pd.DataFrame(th2_rows)
    df_d2.to_csv(TABLES_DIR / "d2_synthetic_incorporation_stress.csv", index=False)
    df_th2.to_csv(TABLES_DIR / "d2_theorem2_bias_check.csv", index=False)

    eq_hi = df_d2[(df_d2["regime"] == "equipoise") & (df_d2["rho_inc"] == 0.9)].iloc[0]
    eq_bd = df_d2[(df_d2["regime"] == "equipoise") & (df_d2["rho_inc"] == 1.0)].iloc[0]
    return {
        "equipoise_rho09_rg_cov_pct": float(eq_hi["cov_rg_ci_pct"]),
        "equipoise_rho09_rg_false_cert_pct": float(eq_hi["false_cert_rg_pct"]),
        "equipoise_rho09_im_cov_pct": float(eq_hi["cov_im_pct"]),
        "equipoise_rho10_plugin_cov_pct": float(eq_bd["cov_plugin_bounds_pct"]),
        "equipoise_rho10_im_cov_pct": float(eq_bd["cov_im_pct"]),
        "min_alloy_pac_cov_pct": float(df_d2["cov_alloy_pac_pct"].min()),
        "min_im_cov_pct": float(df_d2["cov_im_pct"].min()),
        "theorem2_bias_max_abs_diff": float(df_th2["abs_diff"].max()),
    }


def run_d2_boundary_calibration(cfg: dict) -> dict:
    """
    Exact population-quantile upper-boundary calibration check:
    1,000 MC reps, n=1,000, 2 tiers (histo 50%, consensus 50%), exact marginal flip rate r_fn = 0.10.
    Uses a fixed population threshold q* = Q_{1-r_fn}(w | consensus, R=0) computed on M=500,000 draws
    so flips are IID Bernoulli with exact rate r_fn and zero finite-sample order-statistic bias,
    placing mu_true squarely on the super-population upper boundary mu_hi(r_fn).
    Expects: Plug-in sharp bounds ~50%, Imbens-Manski CI ~95%, AlloyPAC >= 95%.
    """
    print("\n=== [D2b] Exact Population-Quantile Boundary Calibration (1,000 MC reps) ===", flush=True)
    delta = float(cfg["statistical"]["delta"])
    n_reps = 1000
    n = 1000
    r_fn = 0.10
    n_boot = 250
    rates = {"histo": (0.0, 0.0), "consensus": (r_fn, 0.0)}
    rng = np.random.default_rng(14029)

    def _draw_base(m: int):
        tiers = rng.choice(["histo", "consensus"], size=m, p=[0.50, 0.50])
        r = (rng.uniform(size=m) < 0.35).astype(np.int64)
        pa = np.clip(expit(1.15 * (r - 0.5) + rng.normal(0, 0.85, m)), 0.01, 0.99)
        pb = np.clip(expit(1.05 * (r - 0.5) + rng.normal(0, 0.85, m)), 0.01, 0.99)
        _, w = savage_paired_weights(pa, pb, rule="brier")
        return pa, pb, tiers, r, w

    # Compute exact population quantile q* on M = 500,000 draws
    pa_p, pb_p, t_p, r_p, w_p = _draw_base(500_000)
    m_c0_p = (t_p == "consensus") & (r_p == 0)
    q_star = max(0.0, float(np.quantile(w_p[m_c0_p], 1.0 - r_fn)))
    y_p = r_p.copy()
    y_p[m_c0_p & (w_p > q_star)] = 1
    emp_rate_big = float(np.mean(y_p[m_c0_p] == 1))
    mu_boundary = paired_loss_diff(pa_p, pb_p, y_p, rule="brier")
    bd_big = exact_alloy_paired_bounds(
        pa_p, pb_p, t_p, r_p,
        {"histo": (0, 0), "consensus": (int(round(r_fn * int(np.sum(m_c0_p)))), 0)},
        rule="brier",
    )

    c_plugin = c_im = c_pac = c_naive = 0
    for rep in range(n_reps):
        pa, pb, tiers, r, w = _draw_base(n)
        y = r.copy()
        y[(tiers == "consensus") & (r == 0) & (w > q_star)] = 1
        d_sample = paired_loss_diff(pa, pb, y, rule="brier")
        im = imbens_manski_alloy_ci(pa, pb, tiers, r, rates, rule="brier", n_boot=n_boot, delta=delta, seed=rep + 9000)
        if im["obs_ci_lo"] <= mu_boundary <= im["obs_ci_hi"]:
            c_naive += 1
        if im["delta_lo"] - 1e-12 <= mu_boundary <= im["delta_hi"] + 1e-12:
            c_plugin += 1
        if im["im_lo"] <= mu_boundary <= im["im_hi"]:
            c_im += 1
        cc = {
            t: (int(np.sum((tiers == t) & (r == 0))), int(np.sum((tiers == t) & (r == 1))))
            for t in ("histo", "consensus")
        }
        bd_pac, _ = pac_tier_budgets_from_audit(cc, rates, delta=delta)
        al = exact_alloy_paired_bounds(pa, pb, tiers, r, bd_pac, rule="brier")
        if al["delta_lo"] - 1e-12 <= d_sample <= al["delta_hi"] + 1e-12:
            c_pac += 1

    out = {
        "n_reps": n_reps,
        "n_sample": n,
        "r_fn_consensus": r_fn,
        "q_star": round(q_star, 6),
        "emp_rate_500k": round(emp_rate_big, 5),
        "mu_boundary_true": round(mu_boundary, 6),
        "mu_hi_large_sample": round(bd_big["delta_hi"], 6),
        "boundary_gap": round(abs(mu_boundary - bd_big["delta_hi"]), 7),
        "cov_naive_pct": round(100.0 * c_naive / n_reps, 1),
        "cov_plugin_bounds_pct": round(100.0 * c_plugin / n_reps, 1),
        "cov_im_pct": round(100.0 * c_im / n_reps, 1),
        "cov_alloy_pac_pct": round(100.0 * c_pac / n_reps, 1),
    }
    pd.DataFrame([out]).to_csv(TABLES_DIR / "d2_boundary_calibration.csv", index=False)
    print(f"  [D2b] q*={out['q_star']:.4f} (emp_r={out['emp_rate_500k']:.4f}) | mu_true={out['mu_boundary_true']:+.5f} (mu_hi={out['mu_hi_large_sample']:+.5f}, gap={out['boundary_gap']:.2e}) | "
          f"Naive={out['cov_naive_pct']:.1f}% | PlugIn={out['cov_plugin_bounds_pct']:.1f}% | "
          f"IM={out['cov_im_pct']:.1f}% | PAC={out['cov_alloy_pac_pct']:.1f}%", flush=True)
    return out


# =============================================================================
# D3: Real Double-Reference Audit WHO/IARC (N=87, 45 pairs x 4 rules)
# =============================================================================
def run_d3(cfg: dict) -> dict:
    print("\n=== [D3] Real Double-Reference WHO/IARC (N=87: 45 pairs x 4 rules) ===", flush=True)
    d3c = cfg["d3_iarc_double_ref"]
    data_dir = os.environ.get("ALLOY_DOM_DATA_DIR") or cfg["project"]["data_dir"]
    p_t = float(cfg["statistical"]["p_thresh_cost"])
    dca = tuple(cfg["statistical"]["dca_range"])
    delta = float(cfg["statistical"]["delta"])

    sub = load_iarc_paired(data_dir, swede_cutoff=float(d3c["swede_cutoff"]))
    r_sw = sub["r_swede"].to_numpy(np.int64)
    y_bio = sub["y_biopsy"].to_numpy(np.int64)
    tiers = sub["tier_alloy"].to_numpy(str)

    n0 = int(np.sum(r_sw == 0))
    n1 = int(np.sum(r_sw == 1))
    u_fn_emp = int(np.sum((r_sw == 0) & (y_bio == 1)))
    u_fp_emp = int(np.sum((r_sw == 1) & (y_bio == 0)))
    se_emp = float(np.mean(r_sw[y_bio == 1] == 1))
    sp_emp = float(np.mean(r_sw[y_bio == 0] == 0))
    bd_emp = {"swede": (u_fn_emp, u_fp_emp)}
    bd_pac, _ = pac_tier_budgets_from_audit({"swede": (n0, n1)}, {"swede": ((u_fn_emp, n0), (u_fp_emp, n1))}, delta=delta)
    sesp = {"swede": (se_emp, sp_emp)}

    rows = []
    tourn_rows = []
    scores_dict = {m.replace("score_", ""): sub[m].to_numpy(float) for m in IARC_MODEL_COLS}

    for rule in d3c["rules"]:
        t_res = run_dominance_tournament(
            scores_dict, tiers, r_sw, bd_pac, rate_dict=None, rule=rule,
            p_thresh=p_t, dca_range=dca, y_oracle=y_bio, delta=delta,
        )
        tourn_rows.append({
            "rule": rule,
            "n_models": t_res["n_models"],
            "n_pairs": t_res["n_pairs"],
            "n_reversals_swede_vs_biopsy": int(t_res["pairs_df"]["naive_reversed_vs_oracle"].sum()),
            "n_edges_pac_certified": t_res["n_edges_pac"],
            "n_hasse_cover_edges": t_res["n_hasse_pac"],
            "pac_contain_oracle_pct": round(100.0 * float(t_res["pairs_df"]["pac_contains_oracle"].mean()), 1),
            "pac_false_certs": int(t_res["pairs_df"]["pac_false_cert"].sum()),
            "valid_strict_partial_order": t_res["strict_partial_order_pac"]["valid_strict_partial_order"],
        })

        for i in range(len(IARC_MODEL_COLS)):
            for j in range(i + 1, len(IARC_MODEL_COLS)):
                ma, mb = IARC_MODEL_COLS[i], IARC_MODEL_COLS[j]
                pa, pb = sub[ma].to_numpy(float), sub[mb].to_numpy(float)
                d_bio = paired_loss_diff(pa, pb, y_bio, rule=rule, p_thresh=p_t, dca_range=dca)
                d_sw = paired_loss_diff(pa, pb, r_sw, rule=rule, p_thresh=p_t, dca_range=dca)
                rev = bool(d_bio * d_sw < -1e-12)
                al_e = exact_alloy_paired_bounds(pa, pb, tiers, r_sw, bd_emp, rule=rule, p_thresh=p_t, dca_range=dca)
                al_p = exact_alloy_paired_bounds(pa, pb, tiers, r_sw, bd_pac, rule=rule, p_thresh=p_t, dca_range=dca)
                rg = rogan_gladen_ci_baseline(pa, pb, tiers, r_sw, sesp, rule=rule, p_thresh=p_t, dca_range=dca,
                                              n_boot=int(d3c["n_boot"]), delta=delta, seed=42)
                rows.append({
                    "model_a": ma.replace("score_", ""),
                    "model_b": mb.replace("score_", ""),
                    "rule": rule,
                    "delta_swede": round(d_sw, 5),
                    "delta_biopsy": round(d_bio, 5),
                    "reversed": rev,
                    "rg_ci_lo": round(rg["ci_lo"], 5),
                    "rg_ci_hi": round(rg["ci_hi"], 5),
                    "rg_contains_bio": bool(rg["ci_lo"] <= d_bio <= rg["ci_hi"]),
                    "rg_false_cert": bool((d_bio > 0 and rg["certified_a_beats_b"]) or (d_bio < 0 and rg["certified_b_beats_a"])),
                    "alloy_emp_lo": round(al_e["delta_lo"], 5),
                    "alloy_emp_hi": round(al_e["delta_hi"], 5),
                    "alloy_emp_contains_bio": bool(al_e["delta_lo"] - 1e-12 <= d_bio <= al_e["delta_hi"] + 1e-12),
                    "alloy_pac_lo": round(al_p["delta_lo"], 5),
                    "alloy_pac_hi": round(al_p["delta_hi"], 5),
                    "alloy_pac_contains_bio": bool(al_p["delta_lo"] - 1e-12 <= d_bio <= al_p["delta_hi"] + 1e-12),
                    "alloy_pac_false_cert": bool((d_bio > 0 and al_p["certified_a_beats_b"]) or (d_bio < 0 and al_p["certified_b_beats_a"])),
                    "calibration_mode": "oracle_in_sample_sanity",
                })

    df_d3 = pd.DataFrame(rows)
    df_t3 = pd.DataFrame(tourn_rows)
    df_d3.to_csv(TABLES_DIR / "d3_iarc_double_ref_real.csv", index=False)
    df_t3.to_csv(TABLES_DIR / "d3_iarc_tournament_summary.csv", index=False)

    # Non-circular disjoint 50/50 split-sample OOS validation (43 audit / 44 target patients)
    n_splits = int(d3c.get("n_split_reps", 50))
    rng_sp = np.random.default_rng(int(d3c["seed"]))
    z_crit = float(norm.ppf(1.0 - delta / 2.0))
    split_rows = []
    score_mat = np.column_stack([sub[m].to_numpy(float) for m in IARC_MODEL_COLS])
    n_models = score_mat.shape[1]
    splits_idx = [rng_sp.permutation(len(sub)) for _ in range(n_splits)]

    for rule in d3c["rules"]:
        n_ev = n_rev = c_pac = fc_pac = cert_pac = c_rg = fc_rg = 0
        for perm in splits_idx:
            tr, te = perm[: len(sub) // 2], perm[len(sub) // 2 :]
            r_tr, y_tr = r_sw[tr], y_bio[tr]
            r_te, y_te = r_sw[te], y_bio[te]
            n0_tr, n1_tr = int(np.sum(r_tr == 0)), int(np.sum(r_tr == 1))
            fn_tr = int(np.sum((r_tr == 0) & (y_tr == 1)))
            fp_tr = int(np.sum((r_tr == 1) & (y_tr == 0)))
            n0_te, n1_te = int(np.sum(r_te == 0)), int(np.sum(r_te == 1))
            bd_oos, _ = pac_tier_budgets_from_audit(
                {"swede": (n0_te, n1_te)},
                {"swede": ((fn_tr, n0_tr), (fp_tr, n1_tr))},
                delta=delta,
            )
            se_tr = float(np.mean(r_tr[y_tr == 1] == 1)) if np.any(y_tr == 1) else 1.0
            sp_tr = float(np.mean(r_tr[y_tr == 0] == 0)) if np.any(y_tr == 0) else 1.0
            denom_rg = max(se_tr + sp_tr - 1.0, 1e-6)
            y_adj_te = (r_te.astype(float) - (1.0 - sp_tr)) / denom_rg
            t_te = np.full(len(te), "swede")

            for i in range(n_models):
                for j in range(i + 1, n_models):
                    pa, pb = score_mat[te, i], score_mat[te, j]
                    c0_ij, w_ij = savage_paired_weights(pa, pb, rule=rule, p_thresh=p_t, dca_range=dca)
                    d_bio_te = float(np.mean(c0_ij + w_ij * y_te))
                    d_sw_te = float(np.mean(c0_ij + w_ij * r_te))
                    n_ev += 1
                    if d_bio_te * d_sw_te < -1e-12:
                        n_rev += 1

                    al_oos = exact_alloy_paired_bounds(pa, pb, t_te, r_te, bd_oos, rule=rule, p_thresh=p_t, dca_range=dca)
                    if al_oos["delta_lo"] - 1e-12 <= d_bio_te <= al_oos["delta_hi"] + 1e-12:
                        c_pac += 1
                    is_cert = bool(al_oos["certified_a_beats_b"] or al_oos["certified_b_beats_a"])
                    if is_cert:
                        cert_pac += 1
                    if (al_oos["certified_a_beats_b"] and d_bio_te >= 0.0) or (al_oos["certified_b_beats_a"] and d_bio_te <= 0.0):
                        fc_pac += 1

                    d_rg_i = c0_ij + w_ij * y_adj_te
                    mu_rg = float(np.mean(d_rg_i))
                    se_rg = float(np.std(d_rg_i, ddof=1) / math.sqrt(len(d_rg_i))) if len(d_rg_i) > 1 else 0.0
                    lo_rg, hi_rg = mu_rg - z_crit * se_rg, mu_rg + z_crit * se_rg
                    if lo_rg <= d_bio_te <= hi_rg:
                        c_rg += 1
                    if (hi_rg < 0.0 and d_bio_te >= 0.0) or (lo_rg > 0.0 and d_bio_te <= 0.0):
                        fc_rg += 1

        split_rows.append({
            "rule": rule,
            "n_splits": n_splits,
            "n_oos_evals": n_ev,
            "n_oos_reversals": n_rev,
            "pac_oos_contain_pct": round(100.0 * c_pac / max(n_ev, 1), 2),
            "pac_oos_false_certs": fc_pac,
            "pac_oos_certified_edges": cert_pac,
            "rg_oos_contain_pct": round(100.0 * c_rg / max(n_ev, 1), 2),
            "rg_oos_false_certs": fc_rg,
        })

    df_sp = pd.DataFrame(split_rows)
    df_sp.to_csv(TABLES_DIR / "d3_iarc_split_sample_validation.csv", index=False)

    tot_ev = int(df_sp["n_oos_evals"].sum())
    tot_cpac = int(round(float((df_sp["pac_oos_contain_pct"] * df_sp["n_oos_evals"] / 100.0).sum())))
    tot_crg = int(round(float((df_sp["rg_oos_contain_pct"] * df_sp["n_oos_evals"] / 100.0).sum())))

    print(f"  [D3 IN-SAMPLE] {len(df_d3)} evals | reversals={int(df_d3['reversed'].sum())} | "
          f"AlloyEmp={100*df_d3['alloy_emp_contains_bio'].mean():.1f}% | "
          f"AlloyPAC={100*df_d3['alloy_pac_contains_bio'].mean():.1f}% | "
          f"RG-CI={100*df_d3['rg_contains_bio'].mean():.1f}%", flush=True)
    print(f"  [D3 OOS SPLIT-SAMPLE ({n_splits} splits 43/44)] evals={tot_ev} | "
          f"PAC contain={100.0*tot_cpac/tot_ev:.2f}%, cert={int(df_sp['pac_oos_certified_edges'].sum())}/{tot_ev}, false_cert={int(df_sp['pac_oos_false_certs'].sum())} | "
          f"RG-Wald contain={100.0*tot_crg/tot_ev:.2f}%, false_cert={int(df_sp['rg_oos_false_certs'].sum())}", flush=True)
    return {
        "n_paired": len(sub),
        "n_evals": len(df_d3),
        "n_reversals": int(df_d3["reversed"].sum()),
        "alloy_emp_contain_pct": round(100.0 * float(df_d3["alloy_emp_contains_bio"].mean()), 1),
        "alloy_pac_contain_pct": round(100.0 * float(df_d3["alloy_pac_contains_bio"].mean()), 1),
        "rg_ci_contain_pct": round(100.0 * float(df_d3["rg_contains_bio"].mean()), 1),
        "alloy_pac_false_certs": int(df_d3["alloy_pac_false_cert"].sum()),
        "rg_false_certs": int(df_d3["rg_false_cert"].sum()),
        "oos_splits": n_splits,
        "oos_evals": tot_ev,
        "oos_pac_contain_pct": round(100.0 * tot_cpac / max(tot_ev, 1), 2),
        "oos_pac_certified_edges": int(df_sp["pac_oos_certified_edges"].sum()),
        "oos_pac_false_certs": int(df_sp["pac_oos_false_certs"].sum()),
        "oos_rg_contain_pct": round(100.0 * tot_crg / max(tot_ev, 1), 2),
        "oos_rg_false_certs": int(df_sp["rg_oos_false_certs"].sum()),
    }


# =============================================================================
# D4: Semi-Synthetic Oracle Containment (HAM10000_Histo & DDI, 4 error regimes)
# =============================================================================
def run_d4(cfg: dict) -> dict:
    print("\n=== [D4] Semi-Synthetic Oracle Containment (4 Error Regimes x 3 Noise Levels) ===", flush=True)
    d4c = cfg["d4_semisynth_oracle"]
    data_dir = os.environ.get("ALLOY_DOM_DATA_DIR") or cfg["project"]["data_dir"]
    delta = float(cfg["statistical"]["delta"])
    n_reps = int(d4c["n_reps"])
    n_boot = int(d4c["n_boot"])
    rng = np.random.default_rng(int(d4c["seed"]))

    ham_h = load_ham10000(data_dir, histo_only=True)
    ddi = load_ddi(data_dir)
    specs = [
        ("HAM10000_Histo", ham_h["score_convnextv2_b"].to_numpy(float), ham_h["score_dinov2_b"].to_numpy(float), ham_h["y_obs"].to_numpy(np.int64)),
        ("Stanford_DDI", ddi["score_convnextv2_b"].to_numpy(float), ddi["score_dinov2_b"].to_numpy(float), ddi["y_true"].to_numpy(np.int64)),
    ]

    rows = []
    for dname, pa, pb, y in specs:
        n = len(y)
        d_true = paired_loss_diff(pa, pb, y, rule="brier")
        _, w = savage_paired_weights(pa, pb, rule="brier")
        prev_y = float(np.mean(y))
        for regime in d4c["regimes"]:
            for eps in d4c["noise_levels"]:
                eps = float(eps)
                c_rg = c_al = 0
                for rep in range(n_reps):
                    tiers = rng.choice(["histo", "consensus"], size=n, p=[0.50, 0.50])
                    r = y.copy()
                    idx_pos = np.flatnonzero((tiers == "consensus") & (y == 1))
                    idx_neg = np.flatnonzero((tiers == "consensus") & (y == 0))
                    k_fn = int(rng.binomial(len(idx_pos), eps)) if len(idx_pos) > 0 else 0
                    k_fp = (int(rng.binomial(len(idx_neg), 0.5 * eps)) if len(idx_neg) > 0 else 0) if regime == "asymmetric_fp_fn" else 0

                    if k_fn > 0:
                        if regime == "independent":
                            flip = rng.choice(idx_pos, size=k_fn, replace=False)
                        elif regime == "difficulty_correlated":
                            sc = -pa[idx_pos] + rng.normal(0, 0.10, size=len(idx_pos))
                            flip = idx_pos[np.argsort(-sc)[:k_fn]]
                        elif regime == "incorporation_biased":
                            # Flip positives where A looks better than B (-w_i largest -> pushes Delta_L positive)
                            sc = -w[idx_pos] + rng.normal(0, 0.05, size=len(idx_pos))
                            flip = idx_pos[np.argsort(-sc)[:k_fn]]
                        else:  # asymmetric_fp_fn
                            sc = -pa[idx_pos] + rng.normal(0, 0.08, size=len(idx_pos))
                            flip = idx_pos[np.argsort(-sc)[:k_fn]]
                        r[flip] = 0

                    if k_fp > 0:
                        sc_fp = pb[idx_neg] + rng.normal(0, 0.08, size=len(idx_neg))
                        r[idx_neg[np.argsort(-sc_fp)[:k_fp]]] = 1

                    se_c = float(np.mean(r[(tiers == "consensus") & (y == 1)] == 1))
                    sp_c = float(np.mean(r[(tiers == "consensus") & (y == 0)] == 0))
                    sesp = {"histo": (1.0, 1.0), "consensus": (se_c, sp_c)}
                    rg = rogan_gladen_ci_baseline(pa, pb, tiers, r, sesp, rule="brier", n_boot=n_boot, delta=delta, seed=rep)
                    if rg["ci_lo"] <= d_true <= rg["ci_hi"]:
                        c_rg += 1

                    p_r1 = prev_y * (1.0 - eps) + (1.0 - prev_y) * (0.5 * eps if regime == "asymmetric_fp_fn" else 0.0)
                    p_r0 = 1.0 - p_r1
                    r_fn = min(1.0, (eps * prev_y) / max(p_r0, 1e-9))
                    r_fp = min(1.0, (0.5 * eps * (1.0 - prev_y)) / max(p_r1, 1e-9)) if regime == "asymmetric_fp_fn" else 0.0
                    cc = {
                        "histo": (int(np.sum((tiers == "histo") & (r == 0))), int(np.sum((tiers == "histo") & (r == 1)))),
                        "consensus": (int(np.sum((tiers == "consensus") & (r == 0))), int(np.sum((tiers == "consensus") & (r == 1)))),
                    }
                    bd_p, _ = pac_tier_budgets_from_audit(cc, {"histo": (0.0, 0.0), "consensus": (r_fn, r_fp)}, delta=delta)
                    al = exact_alloy_paired_bounds(pa, pb, tiers, r, bd_p, rule="brier")
                    if al["delta_lo"] - 1e-12 <= d_true <= al["delta_hi"] + 1e-12:
                        c_al += 1

                row = {
                    "dataset": dname, "n": n, "regime": regime, "eps": eps,
                    "delta_true_brier": round(d_true, 5),
                    "cov_rg_ci_pct": round(100.0 * c_rg / n_reps, 1),
                    "cov_alloy_pac_pct": round(100.0 * c_al / n_reps, 1),
                }
                rows.append(row)
                print(f"  [{dname:14s} | {regime:21s} | eps={eps:.2f}] RG-CI={row['cov_rg_ci_pct']:5.1f}% | AlloyPAC={row['cov_alloy_pac_pct']:5.1f}%", flush=True)

    df_d4 = pd.DataFrame(rows)
    df_d4.to_csv(TABLES_DIR / "d4_semisynth_oracle_containment.csv", index=False)
    return {
        "n_cells": len(df_d4),
        "min_alloy_pac_cov_pct": float(df_d4["cov_alloy_pac_pct"].min()),
        "min_rg_ci_cov_pct": float(df_d4["cov_rg_ci_pct"].min()),
    }


# =============================================================================
# D5: Multi-Cohort Real Audit (5 Cohorts, 4 Rules) + 2D Breakdown Frontiers
# =============================================================================
def run_d5(cfg: dict) -> dict:
    print("\n=== [D5] Multi-Cohort Real Audit (5 Cohorts x 4 Rules) + 2D Breakdown Frontiers ===", flush=True)
    d5c = cfg["d5_real_5cohorts"]
    data_dir = os.environ.get("ALLOY_DOM_DATA_DIR") or cfg["project"]["data_dir"]
    p_t = float(cfg["statistical"]["p_thresh_cost"])
    dca = tuple(cfg["statistical"]["dca_range"])
    delta = float(cfg["statistical"]["delta"])
    n_boot = int(d5c["n_boot"])
    rules = cfg["statistical"]["rules_audit"]

    def _to_pairs(d: dict) -> dict:
        return {k: (float(v[0]), float(v[1])) for k, v in d.items()}

    ham_rates = _to_pairs(d5c["ham_rates"])
    ham_tw = _to_pairs(d5c["ham_tier_weights"])
    pad_rates = _to_pairs(d5c["pad_rates"])
    pad_tw = _to_pairs(d5c["pad_tier_weights"])
    ib_audit = _parse_audit_specs(d5c["iarc_buet_audit_counts"])
    ib_tw = _to_pairs(d5c["iarc_buet_tier_weights"])

    rows = []

    def _audit(cname, df, tiers, r_obs, audit_specs, tw, pairs, cluster_ids=None, note=""):
        if cluster_ids is not None:
            bd_pac = cluster_pac_tier_budgets(tiers, r_obs, cluster_ids, audit_specs, delta=delta)
            upper_rates = audit_specs
        else:
            cc = {
                t: (int(np.sum((tiers == t) & (r_obs == 0))), int(np.sum((tiers == t) & (r_obs == 1))))
                for t in np.unique(tiers)
            }
            bd_pac, upper_rates = pac_tier_budgets_from_audit(cc, audit_specs, delta=delta)

        for ma, mb in pairs:
            pa = df[ma].to_numpy(float)
            pb = df[mb].to_numpy(float)
            for rule in rules:
                im = imbens_manski_alloy_ci(
                    pa, pb, tiers, r_obs, upper_rates, rule=rule, p_thresh=p_t, dca_range=dca,
                    n_boot=n_boot, cluster_ids=cluster_ids, delta=delta, seed=42,
                )
                al_p = exact_alloy_paired_bounds(
                    pa, pb, tiers, r_obs, bd_pac, rule=rule, p_thresh=p_t, dca_range=dca
                )
                eps_s = compute_breakdown_epsilon(
                    pa, pb, tiers, r_obs, tw, rule=rule, p_thresh=p_t, dca_range=dca, cap_at_unit=True
                )
                tw_unif = {t: (0.0, 0.0) if (tw.get(t, (0.0, 0.0))[0] == 0.0 and tw.get(t, (0.0, 0.0))[1] == 0.0)
                           else (1.0 if tw.get(t, (0.0, 0.0))[0] > 0.0 else 0.0,
                                 1.0 if tw.get(t, (0.0, 0.0))[1] > 0.0 else 0.0)
                           for t in np.unique(tiers)}
                eps_u = compute_breakdown_epsilon(
                    pa, pb, tiers, r_obs, tw_unif, rule=rule, p_thresh=p_t, dca_range=dca, cap_at_unit=True
                )
                status = (
                    "ALLOY_PROOF" if im["im_cert_either"]
                    else ("FRAGILE_REVERSIBLE" if im["naive_sig_p05"] else "INCONCLUSIVE_NAIVE")
                )
                rows.append({
                    "cohort": cname, "n": len(df),
                    "pair": f"{ma.replace('score_','')} vs {mb.replace('score_','')}",
                    "rule": rule,
                    "delta_obs": round(im["delta_obs"], 5),
                    "obs_ci_lo": round(im["obs_ci_lo"], 5),
                    "obs_ci_hi": round(im["obs_ci_hi"], 5),
                    "naive_sig_p05": im["naive_sig_p05"],
                    "alloy_lo": round(im["delta_lo"], 5),
                    "alloy_hi": round(im["delta_hi"], 5),
                    "im_lo": round(im["im_lo"], 5),
                    "im_hi": round(im["im_hi"], 5),
                    "c_bar_im": round(im["c_bar_im"], 4),
                    "pac_sample_lo": round(al_p["delta_lo"], 5),
                    "pac_sample_hi": round(al_p["delta_hi"], 5),
                    "pac_sample_cert": bool(al_p["certified_a_beats_b"] or al_p["certified_b_beats_a"]),
                    "alloy_proof_im": im["im_cert_either"],
                    "eps_star": round(eps_s, 4) if math.isfinite(eps_s) else float("inf"),
                    "eps_star_uniform": round(eps_u, 4) if math.isfinite(eps_u) else float("inf"),
                    "status": status,
                    "note": note,
                })

    df_ham = load_ham10000(data_dir)
    _audit("HAM10000", df_ham, df_ham["dx_type"].to_numpy(str), df_ham["y_proxy_all"].to_numpy(np.int64),
           ham_rates, ham_tw, [("score_convnextv2_b", "score_dinov2_b")], note="dx_type 4 tiers (clinical sensitivity priors)")

    df_isic = load_isic2018(data_dir)
    _audit("ISIC2018", df_isic, df_isic["dx_type"].to_numpy(str), df_isic["y_proxy_all"].to_numpy(np.int64),
           ham_rates, ham_tw, [
               ("score_natmed_crowd", "score_natmed_ai"),
               ("score_natmed_ai", "score_ham_convnextv2_b"),
               ("score_natmed_crowd", "score_ham_convnextv2_b"),
               ("score_ham_convnextv2_b", "score_ham_dinov2_b"),
           ], note="dx_type 4 tiers (clinical sensitivity priors)")

    df_pad = load_pad_ufes(data_dir)
    _audit("PAD_UFES_20", df_pad, df_pad["tier_alloy"].to_numpy(str), df_pad["y_proxy_all"].to_numpy(np.int64),
           pad_rates, pad_tw, [
               ("score_clinical_tab", "score_convnextv2_b"),
               ("score_clinical_tab", "score_dinov2_b"),
               ("score_convnextv2_b", "score_dinov2_b"),
           ], cluster_ids=df_pad["patient_id"].to_numpy(str), note="patient-clustered (clinical sensitivity prior)")

    df_iarc = load_iarc_150(data_dir)
    _audit("IARC_150", df_iarc, df_iarc["tier_alloy"].to_numpy(str), df_iarc["r_alloy"].to_numpy(np.int64),
           ib_audit, ib_tw, [
               ("score_ensemble_rrcbm", "score_convnextv2_b"),
               ("score_ensemble_rrcbm", "score_baseline_softmax_mil_dinov2"),
               ("score_dinov2_b_lora_rrcbm", "score_ablation_unrouted_cbm"),
           ], note="histo + swede_only (IARC N=87 Clopper-Pearson audit)")

    df_buet = load_buet(data_dir)
    _audit("BUET_766", df_buet, df_buet["tier_alloy"].to_numpy(str), df_buet["y_true"].to_numpy(np.int64),
           ib_audit, ib_tw, [
               ("score_ensemble_rrcbm", "score_baseline_softmax_mil_dinov2"),
               ("score_ensemble_rrcbm", "score_convnextv2_b"),
               ("score_dinov2_b_lora_rrcbm", "score_ablation_unrouted_cbm"),
               ("score_convnextv2_b", "score_dinov2_b"),
           ], note="100% Swede proxy (IARC N=87 Clopper-Pearson audit)")

    df_d5 = pd.DataFrame(rows)
    df_d5.to_csv(TABLES_DIR / "d5_real_5cohorts_audit.csv", index=False)

    # 2D Breakdown Frontiers (eps_FN_follow_up vs eps_FN_consensus) for Brier
    grid_fu = np.linspace(0.0, 0.15, int(d5c["frontier_grid_points"]))
    f_rows = []
    frontier_cases = [
        ("HAM10000", df_ham, "score_convnextv2_b", "score_dinov2_b", "FRAGILE"),
        ("ISIC2018", df_isic, "score_natmed_ai", "score_ham_convnextv2_b", "ALLOY_PROOF"),
        ("ISIC2018", df_isic, "score_natmed_crowd", "score_ham_convnextv2_b", "ALLOY_PROOF"),
        ("ISIC2018", df_isic, "score_ham_convnextv2_b", "score_ham_dinov2_b", "INCONCLUSIVE"),
    ]
    for cname, d_c, ma, mb, tag in frontier_cases:
        fr = compute_2d_breakdown_frontier(
            d_c[ma].to_numpy(float), d_c[mb].to_numpy(float),
            d_c["dx_type"].to_numpy(str), d_c["y_proxy_all"].to_numpy(np.int64),
            tier_x="follow_up", tier_y="consensus", flip_x="fn", flip_y="fn",
            grid_x=grid_fu, rule="brier",
        )
        for ex, ey, ab in zip(fr["eps_x"], fr["eps_y_star"], fr["already_broken"]):
            f_rows.append({
                "cohort": cname,
                "pair": f"{ma.replace('score_','')} vs {mb.replace('score_','')}",
                "tag": tag,
                "eps_fn_followup": round(float(ex), 5),
                "eps_fn_consensus_star": round(float(ey), 5) if math.isfinite(ey) else float("inf"),
                "already_broken": bool(ab),
            })
    df_fr = pd.DataFrame(f_rows)
    df_fr.to_csv(TABLES_DIR / "d5_2d_breakdown_frontiers.csv", index=False)

    u_proof = int(df_d5.loc[df_d5["alloy_proof_im"], ["cohort", "pair"]].drop_duplicates().shape[0])
    u_frag = int(df_d5.loc[df_d5["status"] == "FRAGILE_REVERSIBLE", ["cohort", "pair"]].drop_duplicates().shape[0])
    print(f"  [D5 SUMMARY] {len(df_d5)} rows | Unique Alloy-Proof={u_proof} | Unique Fragile={u_frag}", flush=True)
    return {
        "n_rows": len(df_d5),
        "unique_alloy_proof_pairs": u_proof,
        "unique_fragile_pairs": u_frag,
        "n_alloy_proof_rows": int(df_d5["alloy_proof_im"].sum()),
        "n_fragile_rows": int((df_d5["status"] == "FRAGILE_REVERSIBLE").sum()),
    }


# =============================================================================
# D6: Multi-Model Tournament Certification (Theorem 5 — Hasse DAG)
# =============================================================================
def run_d6(cfg: dict) -> dict:
    print("\n=== [D6] Multi-Model Tournament Certification (Theorem 5 — Zero-Multiplicity DAG) ===", flush=True)
    d6c = cfg["d6_tournament"]
    d5c = cfg["d5_real_5cohorts"]
    data_dir = os.environ.get("ALLOY_DOM_DATA_DIR") or cfg["project"]["data_dir"]
    p_t = float(cfg["statistical"]["p_thresh_cost"])
    dca = tuple(cfg["statistical"]["dca_range"])
    delta = float(cfg["statistical"]["delta"])
    n_boot = int(d6c["n_boot"])

    def _to_pairs(d: dict) -> dict:
        return {k: (float(v[0]), float(v[1])) for k, v in d.items()}

    cohorts = [
        ("ISIC2018", load_isic2018(data_dir), "dx_type", "y_proxy_all", _to_pairs(d5c["ham_rates"]),
         ["score_natmed_ai", "score_natmed_crowd", "score_ham_convnextv2_b", "score_ham_dinov2_b"]),
        ("IARC_150", load_iarc_150(data_dir), "tier_alloy", "r_alloy", _parse_audit_specs(d5c["iarc_buet_audit_counts"]), IARC_MODEL_COLS),
        ("BUET_766", load_buet(data_dir), "tier_alloy", "y_true", _parse_audit_specs(d5c["iarc_buet_audit_counts"]), IARC_MODEL_COLS),
    ]

    rows = []
    for cname, df_c, tcol, rcol, audit_specs, mcols in cohorts:
        tiers = df_c[tcol].to_numpy(str)
        r_obs = df_c[rcol].to_numpy(np.int64)
        cc = {t: (int(np.sum((tiers == t) & (r_obs == 0))), int(np.sum((tiers == t) & (r_obs == 1)))) for t in np.unique(tiers)}
        bd_pac, upper_rates = pac_tier_budgets_from_audit(cc, audit_specs, delta=delta)
        scores_dict = {m.replace("score_", ""): df_c[m].to_numpy(float) for m in mcols}

        for rule in d6c["rules"]:
            t_res = run_dominance_tournament(
                scores_dict, tiers, r_obs, bd_pac, rate_dict=upper_rates,
                rule=rule, p_thresh=p_t, dca_range=dca,
                n_boot=n_boot, delta=delta, seed=int(d6c["seed"]),
            )
            spo_im = check_strict_partial_order(t_res["edges_im_holm"], list(scores_dict.keys()))
            rows.append({
                "cohort": cname, "n": len(df_c), "rule": rule,
                "n_models": t_res["n_models"], "n_pairs": t_res["n_pairs"],
                "n_edges_naive": t_res["n_edges_naive"],
                "n_edges_pac_sample": t_res["n_edges_pac"],
                "n_hasse_pac": t_res["n_hasse_pac"],
                "survival_pac_pct": round(100.0 * t_res["survival_rate_pac"], 1),
                "n_edges_im_holm": t_res["n_edges_im_holm"],
                "survival_im_holm_pct": round(100.0 * t_res["survival_rate_im_holm"], 1),
                "valid_strict_partial_order": t_res["strict_partial_order_pac"]["valid_strict_partial_order"],
                "transitive_violations": t_res["strict_partial_order_pac"]["transitive_violations"],
                "valid_strict_partial_order_im_holm": spo_im["valid_strict_partial_order"],
                "transitive_violations_im_holm": spo_im["transitive_violations"],
            })
            rr = rows[-1]
            print(f"  [{cname:8s} | {rule:15s}] pairs={rr['n_pairs']:2d} | PAC={rr['n_edges_pac_sample']:2d} "
                  f"({rr['survival_pac_pct']:5.1f}%) | IM+Holm={rr['n_edges_im_holm']:2d} ({rr['survival_im_holm_pct']:5.1f}%) | "
                  f"Hasse={rr['n_hasse_pac']:2d} | DAG={rr['valid_strict_partial_order']} | IM-DAG={rr['valid_strict_partial_order_im_holm']}", flush=True)

    df_d6 = pd.DataFrame(rows)
    df_d6.to_csv(TABLES_DIR / "d6_tournament_certification.csv", index=False)
    return {
        "n_tournaments": len(df_d6),
        "all_valid_dag": bool(df_d6["valid_strict_partial_order"].all()),
        "all_valid_dag_im_holm": bool(df_d6["valid_strict_partial_order_im_holm"].all()),
        "total_transitive_violations": int(df_d6["transitive_violations"].sum()),
        "total_transitive_violations_im_holm": int(df_d6["transitive_violations_im_holm"].sum()),
    }


def write_manifest_hashes() -> dict:
    files = [
        CFG_PATH,
        ROOT / "THEORY_PROOFS.md",
    ]
    addendum = ROOT / "PROTOCOL_ADDENDUM.md"
    if addendum.exists():
        files.append(addendum)
    files += sorted(TABLES_DIR.glob("*.csv"))
    fig_dir = ROOT / "outputs" / "figures"
    if fig_dir.exists():
        files += sorted(fig_dir.glob("*"))
    manifest = {str(p.relative_to(ROOT)).replace("\\", "/"): _sha256(p) for p in files if p.is_file()}
    out_p = ROOT / "outputs" / "manifest_hashes.json"
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    import sys
    t0 = time.perf_counter()
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    sum_path = ROOT / "outputs" / "campaign_summary.json"
    if "--only-polish" in sys.argv and sum_path.exists():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        summary["d2_boundary"] = run_d2_boundary_calibration(cfg)
        summary["d5"] = run_d5(cfg)
        summary["polish_elapsed_cpu_sec"] = round(time.perf_counter() - t0, 2)
    else:
        summary = {
            "campaign_version": cfg["project"]["version"],
            "gpu_cost_eur": 0.0,
            "d1": run_d1(cfg),
            "d2": run_d2(cfg),
            "d2_boundary": run_d2_boundary_calibration(cfg),
            "d3": run_d3(cfg),
            "d4": run_d4(cfg),
            "d5": run_d5(cfg),
            "d6": run_d6(cfg),
        }
        summary["elapsed_cpu_sec"] = round(time.perf_counter() - t0, 2)
    sum_path.write_text(json.dumps(_json_sanitize(summary), indent=2, allow_nan=False), encoding="utf-8")
    manifest = write_manifest_hashes()
    print(f"\n=== CAMPAIGN COMPLETE in {time.perf_counter() - t0:.2f} s CPU | {len(manifest)} hashed files ===", flush=True)


if __name__ == "__main__":
    main()
