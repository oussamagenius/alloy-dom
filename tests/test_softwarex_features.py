"""
Test suite for AlloyDom v1.0.0 SoftwareX features:
  - Defensive input validation & strict RFC 8259 JSON sanitization
  - High-level AlloyAuditor facade, PairAuditResult, TournamentAuditResult
  - Bundled zero-download synthetic dataset generators
  - Backend-safe Matplotlib plotting & self-contained HTML5 reporting
  - Upgraded multi-subcommand CLI (`pair`, `tournament`, `demo`)
  - Portable data_loader error handling & runnable example scripts
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alloy_dom import (
    AlloyAuditor,
    PairAuditResult,
    TournamentAuditResult,
    __version__,
    audit_pair,
    audit_tournament,
    exact_alloy_paired_bounds,
    incorporation_bias_formula,
    load_ham10000,
    make_incorporation_bias_cohort,
    make_multimodel_alloy_cohort,
    paired_loss_diff,
    plot_2d_breakdown_frontier,
    plot_dominance_forest,
    plot_tournament_hasse,
    render_html_audit_report,
    rogan_gladen_ci_baseline,
    theorem3_bias_formula,
)
from alloy_dom.cli import main as cli_main
from alloy_dom.validation import (
    sanitize_json,
    validate_binary_labels,
    validate_delta,
    validate_probabilities,
    validate_rate_pair,
    validate_sesp_pair,
)


def _reject_json_constants(val: str):
    raise ValueError(f"Non-standard JSON constant found: {val}")


def test_version_and_bias_alias():
    assert __version__ == "1.0.0"
    assert incorporation_bias_formula is theorem3_bias_formula


@pytest.mark.parametrize(
    "bad_probs",
    [
        [],
        [0.2, np.nan],
        [0.2, np.inf],
        [-0.01, 0.5],
        [0.5, 1.05],
        [[0.2, 0.8]],
    ],
)
def test_validate_probabilities_rejects_bad_inputs(bad_probs):
    with pytest.raises(ValueError):
        validate_probabilities(bad_probs)


@pytest.mark.parametrize(
    "bad_labels",
    [
        [],
        [0, 2],
        [-1, 1],
        [0.0, 0.5, 1.0],
        [0.0, np.nan],
        [[0, 1]],
        ["0", "1"],
    ],
)
def test_validate_binary_labels_rejects_bad_inputs(bad_labels):
    with pytest.raises(ValueError):
        validate_binary_labels(bad_labels)


def test_validate_binary_labels_accepts_bool_and_float_01():
    assert np.array_equal(validate_binary_labels([True, False, True]), np.array([1, 0, 1]))
    assert np.array_equal(validate_binary_labels([0.0, 1.0, 0.0]), np.array([0, 1, 0]))


@pytest.mark.parametrize("bad_delta", [0.0, 1.0, -0.1, 1.2, np.nan, np.inf])
def test_validate_delta_rejects_out_of_range(bad_delta):
    with pytest.raises(ValueError):
        validate_delta(bad_delta)


def test_validate_rate_and_sesp_pairs():
    assert validate_rate_pair((0.0, 0.1), "t") == (0.0, 0.1)
    assert validate_sesp_pair((0.9, 0.85), "t") == (0.9, 0.85)
    for bad in [(0.1,), (-0.1, 0.2), (0.2, 1.5), (np.nan, 0.1)]:
        with pytest.raises(ValueError):
            validate_rate_pair(bad, "t")
        with pytest.raises(ValueError):
            validate_sesp_pair(bad, "t")


def test_exact_bounds_rejects_invalid_inputs():
    p = np.array([0.2, 0.8])
    t = np.array(["a", "b"])
    r = np.array([0, 1])
    with pytest.raises(ValueError):
        exact_alloy_paired_bounds(np.array([0.2, 1.5]), p, t, r, {})
    with pytest.raises(ValueError):
        exact_alloy_paired_bounds(p, p, t, np.array([0, 2]), {})
    with pytest.raises(ValueError):
        exact_alloy_paired_bounds(p, np.array([0.2]), t, r, {})


def test_sanitize_json_strict_rfc8259():
    payload = {
        "a": np.float64(float("inf")),
        "b": float("-inf"),
        "c": float("nan"),
        "d": np.int64(7),
        "e": np.bool_(True),
        "f": np.array([1.0, float("inf")]),
        "g": {("x", "y")},
    }
    clean = sanitize_json(payload)
    txt = json.dumps(clean, allow_nan=False)
    loaded = json.loads(txt, parse_constant=_reject_json_constants)
    assert loaded["a"] is None
    assert loaded["b"] is None
    assert loaded["c"] is None
    assert loaded["d"] == 7
    assert loaded["e"] is True
    assert loaded["f"] == [1.0, None]


def test_make_incorporation_bias_cohort_demonstrates_mirage():
    df, meta = make_incorporation_bias_cohort(n=3000, rho_inc=0.9, seed=7, clustered=True)
    assert {"p_model_a", "p_model_b", "tier", "r_obs", "y_true", "patient_id"}.issubset(df.columns)
    pa = df["p_model_a"].to_numpy()
    pb = df["p_model_b"].to_numpy()
    tiers = df["tier"].to_numpy()
    r = df["r_obs"].to_numpy()
    y = df["y_true"].to_numpy()

    d_true = paired_loss_diff(pa, pb, y, rule="brier")
    # Check exact algebraic identity using unrounded empirical (Se, Sp)
    sesp_exact = {}
    for t in np.unique(tiers):
        mt = tiers == t
        sesp_exact[t] = (
            float(np.mean(r[mt & (y == 1)] == 1)),
            float(np.mean(r[mt & (y == 0)] == 0)),
        )
    rg_exact = rogan_gladen_ci_baseline(pa, pb, tiers, r, sesp_exact, rule="brier", n_boot=50, seed=1)
    bias_exact = incorporation_bias_formula(pa, pb, tiers, y, r, sesp_exact, rule="brier")
    assert abs((rg_exact["delta_rg"] - d_true) - bias_exact) < 1e-12

    rg = rogan_gladen_ci_baseline(pa, pb, tiers, r, meta["sesp"], rule="brier", n_boot=100, seed=1)
    bias_formula = incorporation_bias_formula(pa, pb, tiers, y, r, meta["sesp"], rule="brier")
    assert abs((rg["delta_rg"] - d_true) - bias_formula) < 1e-5
    assert abs(bias_formula) > 1e-3  # non-trivial incorporation bias

    res = audit_pair(
        pa, pb, tiers, r,
        rates=meta["rates"], cluster_ids=df["patient_id"], n_boot=80, seed=1,
    )
    pac = res.rules_results["brier"]["sample_pac_bounds"]
    assert pac["delta_lo"] - 1e-12 <= d_true <= pac["delta_hi"] + 1e-12


def test_auditor_modes_and_strict_json(tmp_path: Path):
    df, meta = make_multimodel_alloy_cohort(n=500, seed=12)
    pa = df["ensemble_ai"].to_numpy()
    pb = df["baseline_linear"].to_numpy()

    # 1. Clopper-Pearson double-reference audit (IID)
    aud_iid = AlloyAuditor(
        df["tier"], df["r_obs"], audit_counts=meta["audit_counts"], delta=0.05, n_boot=60, seed=1
    )
    assert aud_iid.budget_mode == "audit_clopper_pearson_iid"
    r1 = aud_iid.compare(
        pa, pb, name_a="ens", name_b="base", rules="all", weights=meta["weights"]
    )
    assert isinstance(r1, PairAuditResult)
    assert len(r1.to_dataframe()) == 5
    j1 = r1.to_json(tmp_path / "pair_iid.json")
    json.loads(j1.read_text(encoding="utf-8"), parse_constant=_reject_json_constants)
    assert "AlloyDom Pair Audit" in r1.summary()

    # 2. Clopper-Pearson double-reference audit (cluster-robust)
    aud_cl = AlloyAuditor(
        df["tier"], df["r_obs"], audit_counts=meta["audit_counts"],
        cluster_ids=df["patient_id"], delta=0.05, n_boot=60, seed=2,
    )
    assert aud_cl.budget_mode == "audit_clopper_pearson_cluster"

    # 3. Fixed budgets + Se/Sp bounds
    aud_fix = AlloyAuditor(
        df["tier"], df["r_obs"],
        budgets={"histo": (0, 0), "follow_up": (2, 1), "consensus": (3, 2)},
        sesp={"histo": (1.0, 1.0), "follow_up": (0.90, 0.95), "consensus": (0.85, 0.90)},
        n_boot=60, seed=3,
    )
    r_fix = aud_fix.compare(pa, pb, rules=["brier"], include_sesp=True, weights=meta["weights"])
    assert "sesp_bounds" in r_fix.rules_results["brier"]

    # 4. Tournament convenience wrapper
    scores = {c: df[c].to_numpy() for c in meta["model_cols"]}
    t_res = audit_tournament(
        scores, df["tier"], df["r_obs"],
        rates=meta["rates"], cluster_ids=df["patient_id"], rule="brier", n_boot=60, seed=4,
    )
    assert isinstance(t_res, TournamentAuditResult)
    assert t_res.strict_partial_order_pac["valid_strict_partial_order"] is True
    assert t_res.n_pairs == 10
    j_t = t_res.to_json(tmp_path / "tourn.json")
    json.loads(j_t.read_text(encoding="utf-8"), parse_constant=_reject_json_constants)
    assert "AlloyDom Tournament" in t_res.summary()


def test_plotting_and_html_report(tmp_path: Path):
    df, meta = make_multimodel_alloy_cohort(n=450, seed=21)
    aud = AlloyAuditor(
        df["tier"], df["r_obs"], rates=meta["rates"],
        cluster_ids=df["patient_id"], n_boot=60, seed=21,
    )
    pair_res = aud.compare(
        df["cnn_backbone"], df["vit_backbone"],
        name_a="cnn", name_b="vit", rules=["brier", "logloss", "integrated_cost"],
        weights=meta["weights"],
    )
    frontier = aud.frontier_2d(
        df["ensemble_ai"], df["baseline_linear"],
        tier_x="follow_up", tier_y="consensus",
        grid_x=np.linspace(0.0, 0.2, 11),
    )
    scores = {c: df[c].to_numpy() for c in meta["model_cols"]}
    t_res = aud.tournament(scores, rule="brier")

    p_forest = tmp_path / "forest.png"
    p_front = tmp_path / "frontier.png"
    p_hasse = tmp_path / "hasse.png"
    p_html = tmp_path / "report.html"

    plot_dominance_forest(pair_res, out_path=p_forest)
    plot_2d_breakdown_frontier(
        frontier, "follow_up", "consensus", operating_point=(0.04, 0.10), out_path=p_front
    )
    plot_tournament_hasse(t_res.nodes, t_res.hasse_pac, edges_naive=t_res.edges_naive, out_path=p_hasse)
    html_str = render_html_audit_report(
        pair_result=pair_res,
        tournament_result=t_res,
        frontier_res=frontier,
        tier_x="follow_up",
        tier_y="consensus",
        operating_point=(0.04, 0.10),
        out_path=p_html,
    )

    for p in (p_forest, p_front, p_hasse, p_html):
        assert p.exists() and p.stat().st_size > 1000
    assert "data:image/png;base64," in html_str
    assert "TRIPOD+AI" in html_str


def test_cli_subcommands_pair_tournament_demo(tmp_path: Path):
    df, meta = make_multimodel_alloy_cohort(n=300, seed=55)
    csv_in = tmp_path / "cohort.csv"
    df.to_csv(csv_in, index=False)

    # pair subcommand with audit-json
    pair_json = tmp_path / "pair.json"
    pair_png = tmp_path / "pair.png"
    pair_html = tmp_path / "pair.html"
    rc1 = cli_main([
        "pair",
        "--input", str(csv_in),
        "--score-a", "ensemble_ai",
        "--score-b", "baseline_linear",
        "--tier-col", "tier",
        "--obs-col", "r_obs",
        "--cluster-col", "patient_id",
        "--rules", "brier,logloss,cost",
        "--audit-json", '{"histo":[0,0],"follow_up":[[2,80],[2,120]],"consensus":[[5,60],[4,80]]}',
        "--weights-json", '{"histo":[0,0],"follow_up":[0.4,0.2],"consensus":[1.0,0.6]}',
        "--n-boot", "40",
        "--out-json", str(pair_json),
        "--out-plot", str(pair_png),
        "--out-html", str(pair_html),
    ])
    assert rc1 == 0
    for p in (pair_json, pair_png, pair_html):
        assert p.exists() and p.stat().st_size > 200
    json.loads(pair_json.read_text(encoding="utf-8"), parse_constant=_reject_json_constants)

    # tournament subcommand
    t_json = tmp_path / "t.json"
    t_csv = tmp_path / "t.csv"
    t_png = tmp_path / "t.png"
    rc2 = cli_main([
        "tournament",
        "--input", str(csv_in),
        "--score-cols", ",".join(meta["model_cols"]),
        "--tier-col", "tier",
        "--obs-col", "r_obs",
        "--cluster-col", "patient_id",
        "--rule", "brier",
        "--rates-json", '{"histo":[0,0],"follow_up":[0.04,0.02],"consensus":[0.10,0.06]}',
        "--n-boot", "40",
        "--out-json", str(t_json),
        "--out-csv", str(t_csv),
        "--out-dag-plot", str(t_png),
    ])
    assert rc2 == 0
    assert t_json.exists() and t_csv.exists() and t_png.exists()

    # demo subcommand
    demo_dir = tmp_path / "demo_out"
    rc3 = cli_main(["demo", "--out-dir", str(demo_dir), "--n", "300", "--n-boot", "40", "--seed", "9"])
    assert rc3 == 0
    for fname in [
        "demo_cohort.csv",
        "demo_pair_audit.json",
        "demo_tournament.json",
        "demo_forest.png",
        "demo_frontier.png",
        "demo_hasse.png",
        "demo_report.html",
    ]:
        fpath = demo_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 200, f"Missing demo artifact: {fname}"


def test_data_loader_missing_dir_error_message(tmp_path: Path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="ALLOY_DOM_DATA_DIR"):
        load_ham10000(data_dir=missing)


@pytest.mark.parametrize(
    "script_name",
    [
        "examples/01_quickstart_pairwise_audit.py",
        "examples/02_multimodel_tournament_hasse.py",
        "examples/03_double_reference_and_2d_frontier.py",
    ],
)
def test_example_scripts_run_cleanly(script_name: str, tmp_path: Path):
    root = Path(__file__).resolve().parent.parent
    script_path = root / script_name
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"{script_name} failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
