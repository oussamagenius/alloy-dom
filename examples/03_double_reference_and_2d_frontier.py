"""
Example 03: Clopper-Pearson double-reference audit & exact 2D breakdown frontier.

Shows how finite-sample internal validation counts ((k_fn, m_fn), (k_fp, m_fp))
are propagated into AlloyDom PAC flip budgets (Theorem 3a) and how the exact
2D breakdown frontier (Proposition 1) maps winner reversals across two tiers.

Run with zero external data downloads:
    python examples/03_double_reference_and_2d_frontier.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alloy_dom import (
    AlloyAuditor,
    make_multimodel_alloy_cohort,
    plot_2d_breakdown_frontier,
    plot_dominance_forest,
)


def main() -> None:
    df, meta = make_multimodel_alloy_cohort(n=800, seed=42)

    auditor = AlloyAuditor(
        df["tier"],
        df["r_obs"],
        audit_counts=meta["audit_counts"],  # Clopper-Pearson double-reference counts
        delta=0.05,
        n_boot=250,
        seed=42,
    )
    print(f"Budget mode: {auditor.budget_mode}")
    print(f"Clopper-Pearson upper rates: {auditor.effective_rates}")
    print(f"Integer PAC budgets:         {auditor.budgets_pac}\n")

    pair_res = auditor.compare(
        df["ensemble_ai"],
        df["clinical_score"],
        name_a="ensemble_ai",
        name_b="clinical_score",
        rules=["brier", "logloss", "spherical", "cost", "integrated_cost"],
        weights=meta["weights"],
    )
    print(pair_res.summary())

    frontier = auditor.frontier_2d(
        df["ensemble_ai"],
        df["clinical_score"],
        tier_x="follow_up",
        tier_y="consensus",
        flip_x="fn",
        flip_y="fn",
        grid_x=np.linspace(0.0, 0.25, 26),
        rule="brier",
    )

    out_dir = Path("alloy_dom_demo_output") / "example03"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dominance_forest(pair_res, out_path=out_dir / "forest.png")
    plot_2d_breakdown_frontier(
        frontier,
        tier_x="follow_up",
        tier_y="consensus",
        operating_point=(meta["rates"]["follow_up"][0], meta["rates"]["consensus"][0]),
        out_path=out_dir / "frontier_2d.png",
    )
    print(f"\nSaved forest and 2D breakdown frontier plots to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
