"""
Command-line interface: ``alloy-dom-audit``.

Supports three modern subcommands plus full backward compatibility with the
legacy flat invocation (``alloy-dom-audit --input ...``):

  - ``alloy-dom-audit pair ...``       Multi-rule paired audit + optional plots & HTML report
  - ``alloy-dom-audit tournament ...`` K-model zero-multiplicity tournament + Hasse DAG
  - ``alloy-dom-audit demo ...``       Zero-download reproducible demo on bundled synthetic cohort
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .auditor import AlloyAuditor
from .datasets import make_multimodel_alloy_cohort
from .exact_savage import VALID_RULES, compute_breakdown_epsilon, exact_alloy_paired_bounds
from .pac_inference import (
    cluster_pac_tier_budgets,
    imbens_manski_alloy_ci,
    pac_tier_budgets_from_audit,
)
from .plotting import (
    plot_2d_breakdown_frontier,
    plot_dominance_forest,
    plot_tournament_hasse,
)
from .reporting import render_html_audit_report
from .validation import sanitize_json

SUBCOMMANDS = ("pair", "tournament", "demo")


def _parse_json_pairs(raw: str | None) -> dict[str, tuple[float, float]]:
    if not raw:
        return {}
    obj = json.loads(raw)
    out: dict[str, tuple[float, float]] = {}
    for k, v in obj.items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            out[str(k)] = (float(v[0]), float(v[1]))
        else:
            out[str(k)] = (float(v), float(v))
    return out


def _parse_audit_json(raw: str | None) -> dict[str, Any]:
    """Parse audit JSON mapping tier -> [[k_fn, m_fn], [k_fp, m_fp]] or [rate_fn, rate_fp]."""
    if not raw:
        return {}
    obj = json.loads(raw)
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            raise ValueError(f"Invalid audit entry for tier '{k}': expected 2-element list.")
        parsed_pair: list[Any] = []
        for elem in v:
            if isinstance(elem, (list, tuple)) and len(elem) == 2:
                parsed_pair.append((int(elem[0]), int(elem[1])))
            else:
                parsed_pair.append(float(elem))
        out[str(k)] = (parsed_pair[0], parsed_pair[1])
    return out


def _build_legacy_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="alloy-dom-audit",
        description="Exact AlloyDom paired dominance audit under multi-tier imperfect reference standards.",
    )
    p.add_argument("--input", required=True, help="Path to input CSV file.")
    p.add_argument("--score-a", required=True, help="Column name for Model A probabilities.")
    p.add_argument("--score-b", required=True, help="Column name for Model B probabilities.")
    p.add_argument("--tier-col", required=True, help="Column name for reference tier.")
    p.add_argument("--obs-col", required=True, help="Column name for observed binary reference (0/1).")
    p.add_argument("--cluster-col", default=None, help="Optional patient/cluster ID column.")
    p.add_argument("--rule", default="brier", choices=list(VALID_RULES), help="Proper scoring rule.")
    p.add_argument("--p-thresh", type=float, default=0.20, help="Threshold for cost rule.")
    p.add_argument("--rates-json", default=None, help='JSON mapping tier -> [rate_fn, rate_fp].')
    p.add_argument("--budgets-json", default=None, help='JSON mapping tier -> [u_fn, u_fp] integer budgets.')
    p.add_argument("--weights-json", default=None, help='JSON mapping tier -> [w_fn, w_fp] for breakdown eps*.')
    p.add_argument("--delta", type=float, default=0.05, help="Significance / failure probability level.")
    p.add_argument("--n-boot", type=int, default=400, help="Bootstrap replicates for Imbens-Manski CI.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--out-json", default=None, help="Optional output JSON report path.")
    return p


def _run_legacy(argv: list[str]) -> int:
    args = _build_legacy_parser().parse_args(argv)
    df = pd.read_csv(args.input)
    pa = df[args.score_a].to_numpy(dtype=np.float64)
    pb = df[args.score_b].to_numpy(dtype=np.float64)
    tiers = df[args.tier_col].to_numpy(dtype=str)
    r_obs = df[args.obs_col].to_numpy(dtype=np.int64)
    cids = df[args.cluster_col].to_numpy(dtype=str) if args.cluster_col else None

    rates = _parse_json_pairs(args.rates_json)
    budgets_raw = _parse_json_pairs(args.budgets_json)
    weights = _parse_json_pairs(args.weights_json)

    if budgets_raw:
        budgets = {k: (int(v[0]), int(v[1])) for k, v in budgets_raw.items()}
    elif rates:
        if cids is not None:
            budgets = cluster_pac_tier_budgets(tiers, r_obs, cids, rates, delta=args.delta)
        else:
            cc = {
                t: (int(np.sum((tiers == t) & (r_obs == 0))), int(np.sum((tiers == t) & (r_obs == 1))))
                for t in np.unique(tiers)
            }
            budgets, _ = pac_tier_budgets_from_audit(cc, rates, delta=args.delta)
    else:
        budgets = {t: (0, 0) for t in np.unique(tiers)}

    bd_pac = exact_alloy_paired_bounds(
        pa, pb, tiers, r_obs, budgets, rule=args.rule, p_thresh=args.p_thresh
    )
    report: dict[str, Any] = {
        "input": str(args.input),
        "n": int(len(df)),
        "clustered": bool(cids is not None),
        "score_a": args.score_a,
        "score_b": args.score_b,
        "rule": args.rule,
        "delta": args.delta,
        "budgets_used": {str(k): [int(v[0]), int(v[1])] for k, v in budgets.items()},
        "sample_pac_bounds": bd_pac,
    }

    if rates:
        im = imbens_manski_alloy_ci(
            pa, pb, tiers, r_obs, rates, rule=args.rule, p_thresh=args.p_thresh,
            n_boot=args.n_boot, cluster_ids=cids, delta=args.delta, seed=args.seed,
        )
        report["population_imbens_manski"] = im

    if weights:
        eps_s = compute_breakdown_epsilon(
            pa, pb, tiers, r_obs, weights, rule=args.rule, p_thresh=args.p_thresh
        )
        report["breakdown_eps_star"] = float(eps_s) if math.isfinite(eps_s) else None
        report["breakdown_unbreakable"] = bool(not math.isfinite(eps_s))

    status = (
        "CERTIFIED_A_BEATS_B" if bd_pac["certified_a_beats_b"]
        else ("CERTIFIED_B_BEATS_A" if bd_pac["certified_b_beats_a"] else "REVERSIBLE_INCONCLUSIVE")
    )
    report["status_sample_pac"] = status

    print(
        f"[AlloyDom] n={len(df)} | rule={args.rule} | "
        f"delta_obs={bd_pac['delta_obs']:+.5f} | "
        f"PAC=[{bd_pac['delta_lo']:+.5f}, {bd_pac['delta_hi']:+.5f}] | {status}"
    )
    if "breakdown_eps_star" in report:
        ev = "inf" if report["breakdown_unbreakable"] else f"{report['breakdown_eps_star']:.4f}"
        print(f"[AlloyDom] breakdown eps* = {ev}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(sanitize_json(report), indent=2, allow_nan=False), encoding="utf-8")
    return 0


def _build_subcommand_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alloy-dom-audit",
        description="AlloyDom v1.0.0: Exact paired dominance auditing under multi-tier imperfect references.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pair subcommand
    pp = sub.add_parser("pair", help="Audit paired dominance between two models across one or more rules.")
    pp.add_argument("--input", required=True, help="Path to input CSV file.")
    pp.add_argument("--score-a", required=True, help="Column name for Model A probabilities.")
    pp.add_argument("--score-b", required=True, help="Column name for Model B probabilities.")
    pp.add_argument("--tier-col", required=True, help="Column name for reference tier.")
    pp.add_argument("--obs-col", required=True, help="Column name for observed binary reference (0/1).")
    pp.add_argument("--cluster-col", default=None, help="Optional patient/cluster ID column.")
    pp.add_argument("--rules", default="brier", help="Comma-separated rules or 'all'.")
    pp.add_argument("--p-thresh", type=float, default=0.20, help="Threshold for cost rule.")
    pp.add_argument("--rates-json", default=None, help='JSON mapping tier -> [rate_fn, rate_fp].')
    pp.add_argument("--audit-json", default=None, help='JSON mapping tier -> [[k_fn,m_fn],[k_fp,m_fp]] or [r_fn,r_fp].')
    pp.add_argument("--budgets-json", default=None, help='JSON mapping tier -> [u_fn, u_fp] integer budgets.')
    pp.add_argument("--sesp-json", default=None, help='JSON mapping tier -> [se_min, sp_min].')
    pp.add_argument("--weights-json", default=None, help='JSON mapping tier -> [w_fn, w_fp] for breakdown eps*.')
    pp.add_argument("--delta", type=float, default=0.05, help="Significance / failure probability level.")
    pp.add_argument("--n-boot", type=int, default=400, help="Bootstrap replicates for Imbens-Manski CI.")
    pp.add_argument("--seed", type=int, default=42, help="Random seed.")
    pp.add_argument("--out-json", default=None, help="Optional output JSON report path.")
    pp.add_argument("--out-plot", default=None, help="Optional output forest plot path (.png/.pdf).")
    pp.add_argument("--out-html", default=None, help="Optional self-contained HTML report path.")

    # tournament subcommand
    pt = sub.add_parser("tournament", help="Run zero-multiplicity K-model dominance tournament (Hasse DAG).")
    pt.add_argument("--input", required=True, help="Path to input CSV file.")
    pt.add_argument("--score-cols", required=True, help="Comma-separated model probability columns.")
    pt.add_argument("--tier-col", required=True, help="Column name for reference tier.")
    pt.add_argument("--obs-col", required=True, help="Column name for observed binary reference (0/1).")
    pt.add_argument("--cluster-col", default=None, help="Optional patient/cluster ID column.")
    pt.add_argument("--rule", default="brier", choices=list(VALID_RULES), help="Proper scoring rule.")
    pt.add_argument("--p-thresh", type=float, default=0.20, help="Threshold for cost rule.")
    pt.add_argument("--rates-json", default=None, help='JSON mapping tier -> [rate_fn, rate_fp].')
    pt.add_argument("--audit-json", default=None, help='JSON mapping tier -> [[k_fn,m_fn],[k_fp,m_fp]] or [r_fn,r_fp].')
    pt.add_argument("--budgets-json", default=None, help='JSON mapping tier -> [u_fn, u_fp] integer budgets.')
    pt.add_argument("--delta", type=float, default=0.05, help="Significance / failure probability level.")
    pt.add_argument("--n-boot", type=int, default=400, help="Bootstrap replicates for Imbens-Manski CI.")
    pt.add_argument("--seed", type=int, default=42, help="Random seed.")
    pt.add_argument("--out-json", default=None, help="Optional output JSON report path.")
    pt.add_argument("--out-csv", default=None, help="Optional output pairwise CSV path.")
    pt.add_argument("--out-dag-plot", default=None, help="Optional output Hasse DAG plot path (.png/.pdf).")
    pt.add_argument("--out-html", default=None, help="Optional self-contained HTML report path.")

    # demo subcommand
    pdemo = sub.add_parser("demo", help="Run zero-download end-to-end demo on bundled synthetic cohort.")
    pdemo.add_argument("--out-dir", default="alloy_dom_demo_output", help="Output directory for demo artifacts.")
    pdemo.add_argument("--n", type=int, default=800, help="Synthetic cohort size.")
    pdemo.add_argument("--seed", type=int, default=42, help="Random seed.")
    pdemo.add_argument("--n-boot", type=int, default=200, help="Bootstrap replicates for Imbens-Manski CI.")

    return parser


def _run_pair(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    tiers = df[args.tier_col].to_numpy(dtype=str)
    r_obs = df[args.obs_col].to_numpy()
    cids = df[args.cluster_col].to_numpy(dtype=str) if args.cluster_col else None
    pa = df[args.score_a].to_numpy(dtype=np.float64)
    pb = df[args.score_b].to_numpy(dtype=np.float64)

    rates = _parse_json_pairs(args.rates_json) if args.rates_json else None
    audits = _parse_audit_json(args.audit_json) if args.audit_json else None
    budgets_raw = _parse_json_pairs(args.budgets_json) if args.budgets_json else None
    budgets = {k: (int(v[0]), int(v[1])) for k, v in budgets_raw.items()} if budgets_raw else None
    sesp = _parse_json_pairs(args.sesp_json) if args.sesp_json else None
    weights = _parse_json_pairs(args.weights_json) if args.weights_json else None

    auditor = AlloyAuditor(
        tiers, r_obs,
        rates=rates, audit_counts=audits, budgets=budgets, sesp=sesp,
        cluster_ids=cids, delta=args.delta, n_boot=args.n_boot, seed=args.seed,
    )
    res = auditor.compare(
        pa, pb,
        name_a=args.score_a, name_b=args.score_b,
        rules=args.rules, p_thresh=args.p_thresh,
        weights=weights, include_sesp=(sesp is not None),
    )
    print(res.summary())
    if args.out_json:
        res.to_json(args.out_json)
    if args.out_plot:
        plot_dominance_forest(res, out_path=args.out_plot)
    if args.out_html:
        render_html_audit_report(pair_result=res, out_path=args.out_html)
    return 0


def _run_tournament(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    tiers = df[args.tier_col].to_numpy(dtype=str)
    r_obs = df[args.obs_col].to_numpy()
    cids = df[args.cluster_col].to_numpy(dtype=str) if args.cluster_col else None
    cols = [c.strip() for c in args.score_cols.split(",") if c.strip()]
    scores = {c: df[c].to_numpy(dtype=np.float64) for c in cols}

    rates = _parse_json_pairs(args.rates_json) if args.rates_json else None
    audits = _parse_audit_json(args.audit_json) if args.audit_json else None
    budgets_raw = _parse_json_pairs(args.budgets_json) if args.budgets_json else None
    budgets = {k: (int(v[0]), int(v[1])) for k, v in budgets_raw.items()} if budgets_raw else None

    auditor = AlloyAuditor(
        tiers, r_obs,
        rates=rates, audit_counts=audits, budgets=budgets,
        cluster_ids=cids, delta=args.delta, n_boot=args.n_boot, seed=args.seed,
    )
    res = auditor.tournament(scores, rule=args.rule, p_thresh=args.p_thresh)
    print(res.summary())
    if args.out_json:
        res.to_json(args.out_json)
    if args.out_csv:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        res.pairs_df.to_csv(out_p, index=False)
    if args.out_dag_plot:
        plot_tournament_hasse(
            res.nodes, res.hasse_pac, edges_naive=res.edges_naive, out_path=args.out_dag_plot
        )
    if args.out_html:
        render_html_audit_report(tournament_result=res, out_path=args.out_html)
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, meta = make_multimodel_alloy_cohort(n=args.n, seed=args.seed)
    cohort_csv = out_dir / "demo_cohort.csv"
    df.to_csv(cohort_csv, index=False)

    auditor = AlloyAuditor(
        df["tier"],
        df["r_obs"],
        rates=meta["rates"],
        cluster_ids=df["patient_id"],
        delta=0.05,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    pair_res = auditor.compare(
        df["cnn_backbone"],
        df["vit_backbone"],
        name_a="cnn_backbone",
        name_b="vit_backbone",
        rules="all",
        weights=meta["weights"],
    )
    pair_res.to_json(out_dir / "demo_pair_audit.json")
    plot_dominance_forest(pair_res, out_path=out_dir / "demo_forest.png")

    frontier_res = auditor.frontier_2d(
        df["ensemble_ai"],
        df["baseline_linear"],
        tier_x="follow_up",
        tier_y="consensus",
        flip_x="fn",
        flip_y="fn",
        grid_x=np.linspace(0.0, 0.25, 26),
        rule="brier",
    )
    op = (meta["rates"]["follow_up"][0], meta["rates"]["consensus"][0])
    plot_2d_breakdown_frontier(
        frontier_res,
        tier_x="follow_up",
        tier_y="consensus",
        operating_point=op,
        out_path=out_dir / "demo_frontier.png",
        title="2D Breakdown Frontier: ensemble_ai vs baseline_linear",
    )

    scores = {col: df[col].to_numpy(dtype=np.float64) for col in meta["model_cols"]}
    tourn_res = auditor.tournament(scores, rule="brier")
    tourn_res.to_json(out_dir / "demo_tournament.json")
    plot_tournament_hasse(
        tourn_res.nodes,
        tourn_res.hasse_pac,
        edges_naive=tourn_res.edges_naive,
        out_path=out_dir / "demo_hasse.png",
    )

    render_html_audit_report(
        pair_result=pair_res,
        tournament_result=tourn_res,
        frontier_res=frontier_res,
        tier_x="follow_up",
        tier_y="consensus",
        operating_point=op,
        title="AlloyDom v1.0.0 Reproducible Demo Report",
        out_path=out_dir / "demo_report.html",
    )

    print(pair_res.summary())
    print()
    print(tourn_res.summary())
    print(f"\n[AlloyDom Demo] Wrote artifacts to: {out_dir.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``alloy-dom-audit`` console script."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in SUBCOMMANDS:
        args = _build_subcommand_parser().parse_args(raw_argv)
        if args.command == "pair":
            return _run_pair(args)
        if args.command == "tournament":
            return _run_tournament(args)
        if args.command == "demo":
            return _run_demo(args)
    return _run_legacy(raw_argv)


if __name__ == "__main__":
    raise SystemExit(main())
