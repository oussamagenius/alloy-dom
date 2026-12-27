"""
Example 02: Zero-multiplicity K-model dominance tournament and Hasse DAG.

Uses the bundled 5-model patient-clustered alloyed cohort to demonstrate
Corollary 1: simultaneous certification of all K*(K-1)/2 pairs with zero
Bonferroni penalty on sample-level PAC bounds, transitive Hasse reduction,
and self-contained HTML5 report export.

Run with zero external data downloads:
    python examples/02_multimodel_tournament_hasse.py
"""

from __future__ import annotations

from pathlib import Path

from alloy_dom import (
    AlloyAuditor,
    make_multimodel_alloy_cohort,
    plot_tournament_hasse,
    render_html_audit_report,
)


def main() -> None:
    df, meta = make_multimodel_alloy_cohort(n=800, seed=42)
    scores = {col: df[col].to_numpy() for col in meta["model_cols"]}

    auditor = AlloyAuditor(
        df["tier"],
        df["r_obs"],
        rates=meta["rates"],
        cluster_ids=df["patient_id"],
        delta=0.05,
        n_boot=250,
        seed=42,
    )
    t_res = auditor.tournament(scores, rule="brier", y_oracle=df["y_true"])
    print(t_res.summary())
    print("\nHasse cover edges (u beats v):")
    for u, v in sorted(t_res.hasse_pac):
        print(f"  {u} -> {v}")

    out_dir = Path("alloy_dom_demo_output") / "example02"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_tournament_hasse(
        t_res.nodes, t_res.hasse_pac, edges_naive=t_res.edges_naive,
        out_path=out_dir / "hasse_dag.png",
    )
    t_res.to_json(out_dir / "tournament.json")
    render_html_audit_report(tournament_result=t_res, out_path=out_dir / "report.html")
    print(f"\nSaved Hasse diagram, JSON, and HTML report to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
