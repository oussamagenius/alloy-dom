"""
AlloyDom: Exact O(n log n) paired model-dominance bounds, breakdown frontiers,
and certified tournament DAGs under multi-tier imperfect reference standards.
"""

from .auditor import (
    AlloyAuditor,
    PairAuditResult,
    TournamentAuditResult,
    audit_pair,
    audit_tournament,
)
from .data_loader import (
    DEFAULT_DATA_DIR,
    IARC_MODEL_COLS,
    load_buet,
    load_ddi,
    load_ham10000,
    load_iarc_150,
    load_iarc_paired,
    load_isic2018,
    load_pad_ufes,
)
from .datasets import (
    make_incorporation_bias_cohort,
    make_multimodel_alloy_cohort,
)
from .exact_savage import (
    VALID_RULES,
    compute_2d_breakdown_frontier,
    compute_breakdown_epsilon,
    exact_alloy_paired_bounds,
    exact_alloy_sesp_bounds,
    milp_reference_solver,
    paired_loss_diff,
    savage_paired_weights,
)
from .pac_inference import (
    cluster_pac_tier_budgets,
    imbens_manski_alloy_ci,
    imbens_manski_critical_value,
    incorporation_bias_formula,
    pac_tier_budgets_from_audit,
    paired_bootstrap_alloy_ci,
    rogan_gladen_ci_baseline,
    theorem3_bias_formula,
    wsr_cluster_upper_budget,
)
from .plotting import (
    plot_2d_breakdown_frontier,
    plot_dominance_forest,
    plot_tournament_hasse,
)
from .reporting import render_html_audit_report
from .tournament import (
    check_strict_partial_order,
    hasse_reduction,
    run_dominance_tournament,
)

__version__ = "1.0.0"

__all__ = [
    # High-level facade API
    "AlloyAuditor",
    "PairAuditResult",
    "TournamentAuditResult",
    "audit_pair",
    "audit_tournament",
    # Core Savage engine
    "VALID_RULES",
    "savage_paired_weights",
    "paired_loss_diff",
    "exact_alloy_paired_bounds",
    "exact_alloy_sesp_bounds",
    "compute_breakdown_epsilon",
    "compute_2d_breakdown_frontier",
    "milp_reference_solver",
    # PAC, Imbens-Manski, cluster bounds, and bias formula
    "pac_tier_budgets_from_audit",
    "wsr_cluster_upper_budget",
    "cluster_pac_tier_budgets",
    "imbens_manski_critical_value",
    "imbens_manski_alloy_ci",
    "paired_bootstrap_alloy_ci",
    "rogan_gladen_ci_baseline",
    "theorem3_bias_formula",
    "incorporation_bias_formula",
    # Tournament & Hasse DAG
    "check_strict_partial_order",
    "hasse_reduction",
    "run_dominance_tournament",
    # Bundled synthetic cohorts
    "make_incorporation_bias_cohort",
    "make_multimodel_alloy_cohort",
    # Visualization & HTML reporting
    "plot_dominance_forest",
    "plot_2d_breakdown_frontier",
    "plot_tournament_hasse",
    "render_html_audit_report",
    # External cohort loaders
    "DEFAULT_DATA_DIR",
    "load_ham10000",
    "load_isic2018",
    "load_pad_ufes",
    "load_iarc_paired",
    "load_iarc_150",
    "load_buet",
    "load_ddi",
    "IARC_MODEL_COLS",
]
