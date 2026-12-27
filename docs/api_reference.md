# AlloyDom API Reference (`v1.0.0`)

## High-Level Facade (`alloy_dom.auditor`)

### `AlloyAuditor(tiers, r_obs, *, rates=None, audit_counts=None, budgets=None, sesp=None, cluster_ids=None, delta=0.05, n_boot=400, seed=42)`
Reusable cohort-level auditor bound to observed `(tiers, r_obs)` and optional patient cluster IDs.

- **Budget resolution priority:** `budgets` → `audit_counts` (Clopper–Pearson double-reference audit) → `rates` (IID Binomial or cluster Bernstein/Hoeffding) → zero budgets.
- `.compare(p_a, p_b, *, name_a="Model A", name_b="Model B", rules=("brier",), p_thresh=0.20, dca_range=(0.05, 0.40), weights=None, include_im=True, include_sesp=False)` → `PairAuditResult`
- `.frontier_2d(p_a, p_b, tier_x, tier_y, *, flip_x="fn", flip_y="fn", grid_x=None, rule="brier", p_thresh=0.20, dca_range=(0.05, 0.40), fixed_budgets=None)` → `dict`
- `.tournament(scores_dict, *, rule="brier", p_thresh=0.20, dca_range=(0.05, 0.40), include_im=True, y_oracle=None)` → `TournamentAuditResult`

### Convenience Wrappers
- `audit_pair(...)` → `PairAuditResult`
- `audit_tournament(...)` → `TournamentAuditResult`

### Result Objects
- **`PairAuditResult`**: `.summary()`, `.to_dataframe()`, `.to_dict()`, `.to_json(path)`
- **`TournamentAuditResult`**: `.summary()`, `.to_dict()`, `.to_json(path)`, `.pairs_df`, `.edges_naive`, `.edges_pac`, `.edges_im_holm`, `.hasse_pac`, `.strict_partial_order_pac`

## Core Exact Engine (`alloy_dom.exact_savage` — Theorem 1 & Proposition 1)

- `VALID_RULES = ("brier", "logloss", "spherical", "cost", "integrated_cost")`
- `savage_paired_weights(p_a, p_b, rule="brier", ...)` → `(c0, w)` such that $L(p_A, Y) - L(p_B, Y) = c_0 + w Y$.
- `paired_loss_diff(p_a, p_b, y, rule="brier", ...)` → `float`
- `exact_alloy_paired_bounds(p_a, p_b, tiers, r_obs, budgets_dict, rule="brier", ...)` → `dict`
- `exact_alloy_sesp_bounds(p_a, p_b, tiers, r_obs, sesp_dict, rule="brier", ...)` → `dict`
- `compute_breakdown_epsilon(p_a, p_b, tiers, r_obs, tier_weights, rule="brier", ...)` → `float`
- `compute_2d_breakdown_frontier(p_a, p_b, tiers, r_obs, tier_x, tier_y, ...)` → `dict`
- `milp_reference_solver(p_a, p_b, tiers, r_obs, budgets_dict=None, sesp_dict=None, ...)` → `dict` (HiGHS verification oracle)

## Inference & Bias Diagnostics (`alloy_dom.pac_inference` — Theorems 2 & 3)

- `pac_tier_budgets_from_audit(cell_counts, audit_specs, delta=0.05)` → `(budgets, upper_rates)`
- `wsr_cluster_upper_budget(cluster_sizes, rate_upper, alpha=0.05)` → `int`
- `cluster_pac_tier_budgets(tiers, r_obs, cluster_ids, rate_dict, delta=0.05)` → `dict`
- `imbens_manski_critical_value(width, se_lo, se_hi, delta=0.05)` → `float`
- `imbens_manski_alloy_ci(p_a, p_b, tiers, r_obs, rate_dict, ...)` → `dict`
- `paired_bootstrap_alloy_ci(p_a, p_b, tiers, r_obs, rate_dict, ...)` → `dict`
- `rogan_gladen_ci_baseline(p_a, p_b, tiers, r_obs, sesp_dict, ...)` → `dict`
- `incorporation_bias_formula(...)` (legacy alias: `theorem3_bias_formula`) → `float`

## Tournaments (`alloy_dom.tournament` — Corollary 1)

- `check_strict_partial_order(edges, nodes)` → `dict`
- `hasse_reduction(edges, nodes)` → `set[tuple[str, str]]`
- `run_dominance_tournament(scores_dict, tiers, r_obs, budgets_pac, ...)` → `dict`

## Datasets, Visualization & Reporting

- `alloy_dom.datasets`: `make_incorporation_bias_cohort(...)`, `make_multimodel_alloy_cohort(...)`
- `alloy_dom.plotting`: `plot_dominance_forest(...)`, `plot_2d_breakdown_frontier(...)`, `plot_tournament_hasse(...)`
- `alloy_dom.reporting`: `render_html_audit_report(...)`
