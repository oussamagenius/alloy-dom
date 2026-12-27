"""
Comprehensive pytest suite for AlloyDom (Theorems 1-5, CLI, and data loaders).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm

from alloy_dom import (
    check_strict_partial_order,
    cluster_pac_tier_budgets,
    compute_2d_breakdown_frontier,
    compute_breakdown_epsilon,
    exact_alloy_paired_bounds,
    exact_alloy_sesp_bounds,
    hasse_reduction,
    imbens_manski_alloy_ci,
    imbens_manski_critical_value,
    milp_reference_solver,
    pac_tier_budgets_from_audit,
    paired_loss_diff,
    rogan_gladen_ci_baseline,
    run_dominance_tournament,
    savage_paired_weights,
    theorem3_bias_formula,
    wsr_cluster_upper_budget,
)
from alloy_dom.cli import main as cli_main
from alloy_dom.exact_savage import VALID_RULES


def _direct_loss(p: np.ndarray, y: np.ndarray, rule: str, p_thresh: float = 0.20, eps_clip: float = 1e-4) -> np.ndarray:
    if rule == "brier":
        return (p - y) ** 2
    if rule == "logloss":
        pc = np.clip(p, eps_clip, 1.0 - eps_clip)
        return -y * np.log(pc) - (1.0 - y) * np.log(1.0 - pc)
    if rule == "spherical":
        pc = np.clip(p, 0.0, 1.0)
        r = np.sqrt(pc ** 2 + (1.0 - pc) ** 2)
        return -(y * pc + (1.0 - y) * (1.0 - pc)) / r
    if rule == "cost":
        d = (p >= p_thresh).astype(float)
        return (1.0 - p_thresh) * y * (1.0 - d) + p_thresh * (1.0 - y) * d
    raise ValueError(rule)


@pytest.mark.parametrize("rule", ["brier", "logloss", "spherical", "cost"])
def test_savage_identity_matches_direct_loss(rule: str):
    rng = np.random.default_rng(101)
    pa = rng.uniform(0.005, 0.995, size=200)
    pb = rng.uniform(0.005, 0.995, size=200)
    y = rng.integers(0, 2, size=200).astype(float)
    direct = float(np.mean(_direct_loss(pa, y, rule) - _direct_loss(pb, y, rule)))
    savage = paired_loss_diff(pa, pb, y, rule=rule)
    assert abs(direct - savage) < 1e-13


def test_integrated_schervish_identities():
    rng = np.random.default_rng(102)
    pa = rng.uniform(0.01, 0.99, size=150)
    pb = rng.uniform(0.01, 0.99, size=150)
    y = rng.integers(0, 2, size=150).astype(float)

    # Identity 1: [0, 1] equals 0.5 * Brier identically
    d_full = paired_loss_diff(pa, pb, y, rule="integrated_cost", dca_range=(0.0, 1.0))
    d_brier = paired_loss_diff(pa, pb, y, rule="brier")
    assert abs(d_full - 0.5 * d_brier) < 1e-14

    # Identity 2: Numerical midpoint quadrature on [0.05, 0.40] matches exact closed form
    a, b = 0.05, 0.40
    pts = np.linspace(a, b, 2000, endpoint=False) + 0.5 * (b - a) / 2000.0
    quad = float(np.mean([paired_loss_diff(pa, pb, y, rule="cost", p_thresh=float(t)) for t in pts]))
    exact = paired_loss_diff(pa, pb, y, rule="integrated_cost", dca_range=(a, b))
    assert abs(quad - exact) < 2e-4


def test_invalid_rule_and_dca_range_raise():
    p = np.array([0.2, 0.8])
    with pytest.raises(ValueError):
        savage_paired_weights(p, p, rule="not_a_rule")
    with pytest.raises(ValueError):
        savage_paired_weights(p, p, rule="integrated_cost", dca_range=(0.5, 0.2))


@pytest.mark.parametrize("rule", list(VALID_RULES))
def test_theorem1_exact_vs_milp_all_rules(rule: str):
    rng = np.random.default_rng(202 + VALID_RULES.index(rule))
    tier_names = np.array(["histo", "follow_up", "consensus"])
    for _ in range(6):
        n = 60
        tiers = rng.choice(tier_names, size=n, p=[0.3, 0.4, 0.3])
        y = rng.integers(0, 2, size=n)
        r = y.copy()
        flip = rng.uniform(size=n) < 0.15
        r[(tiers != "histo") & flip] = 1 - r[(tiers != "histo") & flip]
        pa = np.clip(expit(1.0 * (y - 0.5) + rng.normal(0, 0.9, n)), 0.01, 0.99)
        pb = np.clip(expit(0.8 * (y - 0.5) + rng.normal(0, 1.0, n)), 0.01, 0.99)
        budgets = {"histo": (0, 0), "follow_up": (3, 1), "consensus": (4, 3)}
        fast = exact_alloy_paired_bounds(pa, pb, tiers, r, budgets, rule=rule)
        ref = milp_reference_solver(pa, pb, tiers, r, budgets_dict=budgets, rule=rule)
        assert abs(fast["delta_lo"] - ref["delta_lo"]) < 1e-12
        assert abs(fast["delta_hi"] - ref["delta_hi"]) < 1e-12


@pytest.mark.parametrize("rule", list(VALID_RULES))
def test_theorem2a_sesp_sweep_exact_vs_milp_all_rules(rule: str):
    rng = np.random.default_rng(303 + VALID_RULES.index(rule))
    tier_names = np.array(["histo", "follow_up", "consensus"])
    for _ in range(5):
        n = 55
        tiers = rng.choice(tier_names, size=n, p=[0.3, 0.4, 0.3])
        y = rng.integers(0, 2, size=n)
        r = y.copy()
        flip = rng.uniform(size=n) < 0.18
        r[(tiers != "histo") & flip] = 1 - r[(tiers != "histo") & flip]
        pa = np.clip(expit(1.1 * (y - 0.5) + rng.normal(0, 0.8, n)), 0.01, 0.99)
        pb = np.clip(expit(0.7 * (y - 0.5) + rng.normal(0, 1.0, n)), 0.01, 0.99)
        sesp = {
            "histo": (1.0, 1.0),
            "follow_up": (0.80, 0.92),
            "consensus": (0.72, 0.80),
        }
        fast = exact_alloy_sesp_bounds(pa, pb, tiers, r, sesp, rule=rule)
        ref = milp_reference_solver(pa, pb, tiers, r, sesp_dict=sesp, rule=rule)
        assert abs(fast["delta_lo"] - ref["delta_lo"]) < 1e-12
        assert abs(fast["delta_hi"] - ref["delta_hi"]) < 1e-12


def test_breakdown_epsilon_and_2d_frontier_monotone():
    rng = np.random.default_rng(404)
    n = 400
    tiers = rng.choice(["histo", "follow_up", "consensus"], size=n, p=[0.3, 0.4, 0.3])
    y = rng.integers(0, 2, size=n)
    pa = np.clip(expit(1.5 * (y - 0.5) + rng.normal(0, 0.5, n)), 0.01, 0.99)
    pb = np.clip(expit(1.1 * (y - 0.5) + rng.normal(0, 0.7, n)), 0.01, 0.99)
    tw = {"histo": 0.0, "follow_up": 0.25, "consensus": 1.0}
    eps_s = compute_breakdown_epsilon(pa, pb, tiers, y, tw, rule="brier")
    assert math.isfinite(eps_s) and eps_s > 0.0

    def _eval(e: float) -> dict:
        bd = {}
        for t, w_t in tw.items():
            m = tiers == t
            bd[t] = (
                int(math.floor(min(1.0, w_t * e) * int(np.sum(m & (y == 0))) + 1e-12)),
                int(math.floor(min(1.0, w_t * e) * int(np.sum(m & (y == 1))) + 1e-12)),
            )
        return exact_alloy_paired_bounds(pa, pb, tiers, y, bd, rule="brier")

    assert _eval(eps_s + 1e-5)["reversals_possible"]
    assert not _eval(max(0.0, eps_s - 1e-5))["reversals_possible"]

    fr = compute_2d_breakdown_frontier(
        pa, pb, tiers, y, tier_x="follow_up", tier_y="consensus",
        flip_x="fn", flip_y="fn", grid_x=np.linspace(0.0, 0.3, 16), rule="brier",
    )
    ey = fr["eps_y_star"]
    assert all(ey[i + 1] <= ey[i] + 1e-9 for i in range(len(ey) - 1))  # monotonically non-increasing (handles inf)


def test_breakdown_epsilon_cap_at_unit():
    rng = np.random.default_rng(405)
    n = 150
    tiers = np.where(rng.uniform(size=n) < 0.7, "histo", "swede_only")
    y = rng.integers(0, 2, size=n)
    # Large separation so reversal cannot happen inside [0, 1] on weighted ray (0.2, 1.0)
    pa = np.clip(expit(2.5 * (y - 0.5)), 0.01, 0.99)
    pb = np.clip(expit(-0.5 * (y - 0.5)), 0.01, 0.99)
    tw = {"histo": 0.0, "swede_only": (0.2, 1.0)}
    eps_cap = compute_breakdown_epsilon(pa, pb, tiers, y, tw, rule="logloss", cap_at_unit=True)
    assert math.isinf(eps_cap) or (0.0 <= eps_cap <= 1.0)


def test_theorem3_bias_formula_exactness():
    rng = np.random.default_rng(505)
    n = 150_000
    tiers = np.array(["consensus"] * n)
    y = rng.integers(0, 2, size=n)
    pa = np.clip(expit(1.4 * (y - 0.5) + rng.normal(0, 0.8, n)), 0.01, 0.99)
    pb = np.clip(expit(1.25 * (y - 0.5) + rng.normal(0, 0.8, n)), 0.01, 0.99)
    _, w = savage_paired_weights(pa, pb, rule="brier")
    r = y.copy()
    # Incorporation bias correlated with w on Y=1 (flips Y=1 -> R=0 when w is small/negative)
    pos_idx = np.flatnonzero(y == 1)
    prob_fn = expit(-1.7 - 2.5 * w[pos_idx])
    r[pos_idx] = (rng.uniform(size=len(pos_idx)) > prob_fn).astype(int)
    se_emp = float(np.mean(r[y == 1] == 1))
    sp_emp = float(np.mean(r[y == 0] == 0))
    sesp = {"consensus": (se_emp, sp_emp)}

    d_true = paired_loss_diff(pa, pb, y, rule="brier")
    rg = rogan_gladen_ci_baseline(pa, pb, tiers, r, sesp, rule="brier", n_boot=20, seed=1)
    emp_bias = rg["delta_rg"] - d_true
    theo_bias = theorem3_bias_formula(pa, pb, tiers, y, r, sesp, rule="brier")
    assert abs(emp_bias - theo_bias) < 1e-4
    assert abs(theo_bias) > 1e-3  # non-trivial incorporation bias


def test_pac_theorem4a_finite_sample_containment():
    rng = np.random.default_rng(606)
    n_reps = 400
    rate_fn, rate_fp = 0.08, 0.04
    n0, n1 = 200, 100
    covered = 0
    for _ in range(n_reps):
        y0 = (rng.uniform(size=n0) < rate_fn).astype(int)
        y1 = (rng.uniform(size=n1) > rate_fp).astype(int)
        y = np.concatenate([y0, y1])
        r = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        tiers = np.array(["cons"] * (n0 + n1))
        pa = np.clip(expit(1.0 * (y - 0.5) + rng.normal(0, 0.8, n0 + n1)), 0.01, 0.99)
        pb = np.clip(expit(0.9 * (y - 0.5) + rng.normal(0, 0.8, n0 + n1)), 0.01, 0.99)
        bd, _ = pac_tier_budgets_from_audit({"cons": (n0, n1)}, {"cons": (rate_fn, rate_fp)}, delta=0.05)
        res = exact_alloy_paired_bounds(pa, pb, tiers, r, bd, rule="brier")
        d_true = paired_loss_diff(pa, pb, y, rule="brier")
        if res["delta_lo"] - 1e-12 <= d_true <= res["delta_hi"] + 1e-12:
            covered += 1
    assert covered / n_reps >= 0.95


def test_imbens_manski_critical_value_and_ci():
    z1 = float(norm.ppf(0.95))
    z2 = float(norm.ppf(0.975))
    c_point = imbens_manski_critical_value(width=0.0, se_lo=0.01, se_hi=0.01, delta=0.05)
    c_wide = imbens_manski_critical_value(width=1.0, se_lo=0.01, se_hi=0.01, delta=0.05)
    c_mid = imbens_manski_critical_value(width=0.02, se_lo=0.01, se_hi=0.01, delta=0.05)
    assert abs(c_point - z2) < 1e-6
    assert abs(c_wide - z1) < 1e-6
    assert z1 <= c_mid <= z2

    rng = np.random.default_rng(707)
    n = 300
    y = rng.integers(0, 2, size=n)
    pa = np.clip(expit(1.0 * (y - 0.5) + rng.normal(0, 0.7, n)), 0.01, 0.99)
    pb = np.clip(expit(0.7 * (y - 0.5) + rng.normal(0, 0.7, n)), 0.01, 0.99)
    tiers = np.array(["cons"] * n)
    im = imbens_manski_alloy_ci(pa, pb, tiers, y, {"cons": (0.05, 0.0)}, n_boot=120, seed=1)
    assert im["im_lo"] <= im["delta_lo"] <= im["delta_hi"] <= im["im_hi"]
    assert z1 - 1e-6 <= im["c_bar_im"] <= z2 + 1e-6


def test_cluster_bernstein_hoeffding_perfect_intracluster_corr():
    rng = np.random.default_rng(808)
    cluster_sizes = np.array([1] * 400 + [2] * 250 + [3] * 100 + [5] * 20)
    rate = 0.05
    alpha = 0.05
    u_lim = wsr_cluster_upper_budget(cluster_sizes, rate_upper=rate, alpha=alpha)
    # Worst-case perfect intra-patient correlation: entire patient flips together with prob=rate
    exceed = 0
    n_reps = 3000
    for _ in range(n_reps):
        flips_g = (rng.uniform(size=len(cluster_sizes)) < rate).astype(int)
        total_err = int(np.sum(flips_g * cluster_sizes))
        if total_err > u_lim:
            exceed += 1
    assert exceed / n_reps <= alpha + 0.005  # Monte Carlo slack for 3000 reps

    # Also test wrapper returns valid dict
    tiers = np.repeat(["histo", "clinical"], [200, int(np.sum(cluster_sizes))])
    r = np.zeros(len(tiers), dtype=int)
    cids = np.concatenate([
        np.array([f"h_{i}" for i in range(200)]),
        np.repeat([f"p_{g}" for g in range(len(cluster_sizes))], cluster_sizes),
    ])
    bd = cluster_pac_tier_budgets(tiers, r, cids, {"histo": (0.0, 0.0), "clinical": (0.05, 0.0)}, delta=0.05)
    assert bd["histo"] == (0, 0)
    assert bd["clinical"][0] == u_lim


def test_tournament_strict_partial_order_and_hasse():
    rng = np.random.default_rng(909)
    n = 400
    y = rng.integers(0, 2, size=n)
    tiers = rng.choice(["histo", "consensus"], size=n, p=[0.6, 0.4])
    r = y.copy()
    scores = {
        "m_best": np.clip(expit(2.4 * (y - 0.5) + rng.normal(0, 0.4, n)), 0.01, 0.99),
        "m_mid": np.clip(expit(1.2 * (y - 0.5) + rng.normal(0, 0.6, n)), 0.01, 0.99),
        "m_weak": np.clip(expit(0.2 * (y - 0.5) + rng.normal(0, 0.9, n)), 0.01, 0.99),
        "m_weak2": np.clip(expit(0.15 * (y - 0.5) + rng.normal(0, 0.9, n)), 0.01, 0.99),
    }
    bd = {"histo": (0, 0), "consensus": (10, 5)}
    res = run_dominance_tournament(
        scores, tiers, r, bd, rate_dict={"histo": (0.0, 0.0), "consensus": (0.05, 0.03)},
        rule="brier", y_oracle=y, n_boot=100, seed=11,
    )
    spo = res["strict_partial_order_pac"]
    assert spo["valid_strict_partial_order"] is True
    assert spo["transitive_violations"] == 0
    assert spo["is_dag"] is True
    assert ("m_best", "m_mid") in res["edges_pac"]
    assert ("m_mid", "m_weak") in res["edges_pac"]
    assert ("m_best", "m_weak") in res["edges_pac"]
    # Hasse reduction removes redundant transitive edge (m_best, m_weak)
    assert ("m_best", "m_weak") not in res["hasse_pac"]
    assert int(res["pairs_df"]["pac_false_cert"].sum()) == 0
    # Sanity check direct helpers on synthetic cycle
    cyc = check_strict_partial_order({("a", "b"), ("b", "c"), ("c", "a")}, ["a", "b", "c"])
    assert cyc["is_dag"] is False
    assert cyc["valid_strict_partial_order"] is False
    assert hasse_reduction({("a", "b"), ("b", "c"), ("a", "c")}, ["a", "b", "c"]) == {("a", "b"), ("b", "c")}


def test_cli_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(1010)
    n = 120
    y = rng.integers(0, 2, size=n)
    df = pd.DataFrame({
        "p_a": np.clip(expit(1.8 * (y - 0.5) + rng.normal(0, 0.5, n)), 0.01, 0.99),
        "p_b": np.clip(expit(0.5 * (y - 0.5) + rng.normal(0, 0.8, n)), 0.01, 0.99),
        "tier": rng.choice(["histo", "consensus"], size=n, p=[0.6, 0.4]),
        "r_obs": y,
        "patient_id": [f"P{i // 2}" for i in range(n)],
    })
    csv_in = tmp_path / "toy.csv"
    out_json = tmp_path / "audit.json"
    df.to_csv(csv_in, index=False)

    rc = cli_main([
        "--input", str(csv_in),
        "--score-a", "p_a",
        "--score-b", "p_b",
        "--tier-col", "tier",
        "--obs-col", "r_obs",
        "--cluster-col", "patient_id",
        "--rule", "integrated_cost",
        "--rates-json", '{"histo":[0,0],"consensus":[0.05,0]}',
        "--weights-json", '{"histo":[0,0],"consensus":[1,0]}',
        "--n-boot", "60",
        "--out-json", str(out_json),
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n"] == n
    assert payload["clustered"] is True
    assert payload["status_sample_pac"] == "CERTIFIED_A_BEATS_B"
    assert "population_imbens_manski" in payload


def test_iarc_clopper_pearson_audit_upper_rates():
    bd, up = pac_tier_budgets_from_audit(
        {"histo": (30, 30), "swede_only": (20, 70)},
        {"histo": (0.0, 0.0), "swede_only": ((0, 20), (19, 67))},
        delta=0.05,
    )
    assert bd["histo"] == (0, 0)
    r_fn_hi, r_fp_hi = up["swede_only"]
    assert 0.19 < r_fn_hi < 0.21  # strictly above point estimate 0.0 / 0.05
    assert 0.41 < r_fp_hi < 0.44  # strictly above point estimate 19/67 = 0.2836


def test_d3_disjoint_split_sample_no_false_certs():
    root = Path(__file__).resolve().parent.parent
    sp_path = root / "outputs" / "tables" / "d3_iarc_split_sample_validation.csv"
    if not sp_path.exists():
        pytest.skip("D3 split-sample validation output not yet generated.")
    df_sp = pd.read_csv(sp_path)
    assert len(df_sp) == 4
    assert (df_sp["pac_oos_contain_pct"] >= 95.0).all()
    assert int(df_sp["pac_oos_false_certs"].sum()) == 0


def test_campaign_outputs_strict_json_hashes_and_dags():
    import hashlib
    root = Path(__file__).resolve().parent.parent
    sum_path = root / "outputs" / "campaign_summary.json"
    man_path = root / "outputs" / "manifest_hashes.json"
    d6_path = root / "outputs" / "tables" / "d6_tournament_certification.csv"
    if not (sum_path.exists() and man_path.exists() and d6_path.exists()):
        pytest.skip("Campaign outputs not yet generated.")

    def _reject_const(val: str):
        raise ValueError(f"Non-standard JSON constant found: {val}")

    json.loads(sum_path.read_text(encoding="utf-8"), parse_constant=_reject_const)

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    for rel, expected_sha in manifest.items():
        p = root / rel
        assert p.exists(), f"Missing hashed file: {rel}"
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch on {rel}"

    d6 = pd.read_csv(d6_path)
    assert d6["valid_strict_partial_order"].all()
    assert d6["valid_strict_partial_order_im_holm"].all()

