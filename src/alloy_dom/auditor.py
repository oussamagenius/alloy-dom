"""
High-level ergonomic facade API for AlloyDom (v1.0.0).

Provides :class:`AlloyAuditor`, structured result dataclasses
(:class:`PairAuditResult`, :class:`TournamentAuditResult`), and convenience
functions :func:`audit_pair` and :func:`audit_tournament`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .exact_savage import (
    VALID_RULES,
    compute_2d_breakdown_frontier,
    compute_breakdown_epsilon,
    exact_alloy_paired_bounds,
    exact_alloy_sesp_bounds,
)
from .pac_inference import (
    cluster_pac_tier_budgets,
    imbens_manski_alloy_ci,
    pac_tier_budgets_from_audit,
)
from .tournament import run_dominance_tournament
from .validation import (
    sanitize_json,
    validate_1d_array,
    validate_binary_labels,
    validate_delta,
    validate_probabilities,
    validate_rate_pair,
    validate_sesp_pair,
)


def _normalize_rules(rules: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(rules, str):
        if rules.lower() == "all":
            return VALID_RULES
        parts = tuple(r.strip() for r in rules.split(",") if r.strip())
    else:
        parts = tuple(str(r).strip() for r in rules if str(r).strip())
    if not parts:
        raise ValueError("At least one scoring rule must be specified.")
    for r in parts:
        if r not in VALID_RULES:
            raise ValueError(f"Unknown rule '{r}'. Expected one of {VALID_RULES}.")
    return parts


@dataclass
class PairAuditResult:
    """Structured result of a paired model-dominance audit across one or more scoring rules."""

    name_a: str
    name_b: str
    n: int
    clustered: bool
    delta: float
    budget_mode: str
    cell_counts: dict[str, tuple[int, int]]
    budgets_pac: dict[str, tuple[int, int]]
    effective_rates: dict[str, tuple[float, float]]
    rules_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a strict RFC 8259 JSON-serializable dictionary."""
        return sanitize_json(
            {
                "name_a": self.name_a,
                "name_b": self.name_b,
                "n": self.n,
                "clustered": self.clustered,
                "delta": self.delta,
                "budget_mode": self.budget_mode,
                "cell_counts": {k: [int(v[0]), int(v[1])] for k, v in self.cell_counts.items()},
                "budgets_pac": {k: [int(v[0]), int(v[1])] for k, v in self.budgets_pac.items()},
                "effective_rates": {
                    k: [float(v[0]), float(v[1])] for k, v in self.effective_rates.items()
                },
                "rules": self.rules_results,
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten per-rule results into a tidy pandas DataFrame."""
        rows: list[dict[str, Any]] = []
        for rule, res in self.rules_results.items():
            pac = res["sample_pac_bounds"]
            row: dict[str, Any] = {
                "model_a": self.name_a,
                "model_b": self.name_b,
                "rule": rule,
                "delta_obs": pac["delta_obs"],
                "pac_lo": pac["delta_lo"],
                "pac_hi": pac["delta_hi"],
                "status_sample_pac": res["status_sample_pac"],
            }
            if "population_imbens_manski" in res:
                im = res["population_imbens_manski"]
                row["im_lo"] = im["im_lo"]
                row["im_hi"] = im["im_hi"]
                row["c_bar_im"] = im["c_bar_im"]
                row["p_im_two_sided"] = im["p_im_two_sided"]
                row["im_cert_either"] = im["im_cert_either"]
            if "sesp_bounds" in res:
                sb = res["sesp_bounds"]
                row["sesp_lo"] = sb["delta_lo"]
                row["sesp_hi"] = sb["delta_hi"]
            if "breakdown_eps_star" in res:
                row["breakdown_eps_star"] = res["breakdown_eps_star"]
                row["breakdown_unbreakable"] = res["breakdown_unbreakable"]
            rows.append(row)
        return pd.DataFrame(rows)

    def to_json(self, path: str | Path, indent: int = 2) -> Path:
        """Write strict RFC 8259 JSON report to disk."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(self.to_dict(), indent=indent, allow_nan=False), encoding="utf-8")
        return out_p

    def summary(self) -> str:
        """Return a concise human-readable audit summary."""
        lines = [
            f"AlloyDom Pair Audit: {self.name_a} vs {self.name_b} "
            f"(n={self.n}, clustered={self.clustered}, delta={self.delta}, mode={self.budget_mode})"
        ]
        for rule, res in self.rules_results.items():
            pac = res["sample_pac_bounds"]
            seg = (
                f"  [{rule:<15}] d_obs={pac['delta_obs']:+.5f}  "
                f"PAC=[{pac['delta_lo']:+.5f}, {pac['delta_hi']:+.5f}]  "
                f"{res['status_sample_pac']}"
            )
            if "population_imbens_manski" in res:
                im = res["population_imbens_manski"]
                seg += f"  IM=[{im['im_lo']:+.5f}, {im['im_hi']:+.5f}]"
            if "breakdown_eps_star" in res:
                ev = "inf" if res["breakdown_unbreakable"] else f"{res['breakdown_eps_star']:.4f}"
                seg += f"  eps*={ev}"
            lines.append(seg)
        return "\n".join(lines)


@dataclass
class TournamentAuditResult:
    """Structured result of a zero-multiplicity K-model dominance tournament (Corollary 1)."""

    rule: str
    n: int
    n_models: int
    n_pairs: int
    clustered: bool
    delta: float
    budget_mode: str
    nodes: list[str]
    pairs_df: pd.DataFrame
    edges_naive: set[tuple[str, str]]
    edges_pac: set[tuple[str, str]]
    edges_im_holm: set[tuple[str, str]]
    hasse_pac: set[tuple[str, str]]
    strict_partial_order_pac: dict[str, Any]
    survival_rate_pac: float
    survival_rate_im_holm: float
    cell_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    budgets_pac: dict[str, tuple[int, int]] = field(default_factory=dict)
    effective_rates: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a strict RFC 8259 JSON-serializable dictionary."""
        return sanitize_json(
            {
                "rule": self.rule,
                "n": self.n,
                "n_models": self.n_models,
                "n_pairs": self.n_pairs,
                "clustered": self.clustered,
                "delta": self.delta,
                "budget_mode": self.budget_mode,
                "nodes": self.nodes,
                "cell_counts": {k: [int(v[0]), int(v[1])] for k, v in self.cell_counts.items()},
                "budgets_pac": {k: [int(v[0]), int(v[1])] for k, v in self.budgets_pac.items()},
                "effective_rates": {
                    k: [float(v[0]), float(v[1])] for k, v in self.effective_rates.items()
                },
                "edges_naive": [[u, v] for u, v in sorted(self.edges_naive)],
                "edges_pac": [[u, v] for u, v in sorted(self.edges_pac)],
                "edges_im_holm": [[u, v] for u, v in sorted(self.edges_im_holm)],
                "hasse_pac": [[u, v] for u, v in sorted(self.hasse_pac)],
                "n_edges_naive": len(self.edges_naive),
                "n_edges_pac": len(self.edges_pac),
                "n_edges_im_holm": len(self.edges_im_holm),
                "n_hasse_pac": len(self.hasse_pac),
                "survival_rate_pac": self.survival_rate_pac,
                "survival_rate_im_holm": self.survival_rate_im_holm,
                "strict_partial_order_pac": self.strict_partial_order_pac,
                "pairs": self.pairs_df.to_dict(orient="records"),
            }
        )

    def to_json(self, path: str | Path, indent: int = 2) -> Path:
        """Write strict RFC 8259 JSON report to disk."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(self.to_dict(), indent=indent, allow_nan=False), encoding="utf-8")
        return out_p

    def summary(self) -> str:
        """Return a concise human-readable tournament summary."""
        spo = self.strict_partial_order_pac
        lines = [
            f"AlloyDom Tournament ({self.rule}): K={self.n_models} models, "
            f"{self.n_pairs} pairs, n={self.n}, clustered={self.clustered}, delta={self.delta}",
            f"  Naive edges: {len(self.edges_naive)}/{self.n_pairs} | "
            f"PAC certified: {len(self.edges_pac)}/{self.n_pairs} ({100*self.survival_rate_pac:.1f}%) | "
            f"Hasse cover edges: {len(self.hasse_pac)}",
            f"  IM+Holm certified: {len(self.edges_im_holm)}/{self.n_pairs} ({100*self.survival_rate_im_holm:.1f}%)",
            f"  Strict partial order valid: {spo['valid_strict_partial_order']} "
            f"(is_dag={spo['is_dag']}, transitive_violations={spo['transitive_violations']})",
        ]
        return "\n".join(lines)


class AlloyAuditor:
    """
    Reusable auditor bound to a cohort's reference structure ``(tiers, r_obs)``
    and optional patient cluster IDs and tier error specifications.

    Because the sample-level PAC event depends only on ``(tiers, r_obs)`` and
    NOT on any candidate model pair or scoring rule (Corollary 1), a single
    :class:`AlloyAuditor` instance can run arbitrarily many pairwise checks
    and multi-model tournaments at simultaneous level ``1 - delta`` with zero
    multiplicity penalty.
    """

    def __init__(
        self,
        tiers: Any,
        r_obs: Any,
        *,
        rates: dict[Any, tuple[float, float]] | None = None,
        audit_counts: dict[Any, Any] | None = None,
        budgets: dict[Any, tuple[int, int]] | None = None,
        sesp: dict[Any, tuple[float, float]] | None = None,
        cluster_ids: Any | None = None,
        delta: float = 0.05,
        n_boot: int = 400,
        seed: int = 42,
    ) -> None:
        self.tiers = validate_1d_array(tiers, name="tiers")
        self.r_obs = validate_binary_labels(r_obs, name="r_obs")
        if self.tiers.size != self.r_obs.size:
            raise ValueError(
                f"Input length mismatch: len(tiers)={self.tiers.size} vs len(r_obs)={self.r_obs.size}."
            )
        self.cluster_ids: np.ndarray | None = None
        if cluster_ids is not None:
            self.cluster_ids = validate_1d_array(cluster_ids, name="cluster_ids")
            if self.cluster_ids.size != self.r_obs.size:
                raise ValueError(
                    f"Input length mismatch: len(cluster_ids)={self.cluster_ids.size} "
                    f"vs expected {self.r_obs.size}."
                )
        self.delta = validate_delta(delta)
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.n = int(self.r_obs.size)
        self.unique_tiers = [str(t) for t in np.unique(self.tiers)]

        self.cell_counts: dict[str, tuple[int, int]] = {}
        raw_cell_counts: dict[Any, tuple[int, int]] = {}
        for t in np.unique(self.tiers):
            m_t = self.tiers == t
            cnt = (int(np.sum(m_t & (self.r_obs == 0))), int(np.sum(m_t & (self.r_obs == 1))))
            raw_cell_counts[t] = cnt
            self.cell_counts[str(t)] = cnt

        self.sesp: dict[Any, tuple[float, float]] | None = None
        if sesp is not None:
            self.sesp = {k: validate_sesp_pair(v, tier=k) for k, v in sesp.items()}

        # Resolve PAC flip budgets and effective upper error rates
        self.budgets_pac: dict[Any, tuple[int, int]]
        self.effective_rates: dict[Any, tuple[float, float]]
        self.budget_mode: str

        if budgets is not None:
            self.budgets_pac = {k: (int(v[0]), int(v[1])) for k, v in budgets.items()}
            self.effective_rates = {}
            for t in np.unique(self.tiers):
                u0, u1 = self.budgets_pac.get(t, (0, 0))
                n0, n1 = raw_cell_counts[t]
                self.effective_rates[t] = (
                    float(u0 / n0) if n0 > 0 else 0.0,
                    float(u1 / n1) if n1 > 0 else 0.0,
                )
            self.budget_mode = "fixed_budgets"
        elif audit_counts is not None:
            raw_bd, up_rates = pac_tier_budgets_from_audit(
                raw_cell_counts, audit_counts, delta=self.delta
            )
            if self.cluster_ids is not None:
                self.budgets_pac = cluster_pac_tier_budgets(
                    self.tiers, self.r_obs, self.cluster_ids, up_rates, delta=self.delta
                )
                self.budget_mode = "audit_clopper_pearson_cluster"
            else:
                self.budgets_pac = raw_bd
                self.budget_mode = "audit_clopper_pearson_iid"
            self.effective_rates = up_rates
        elif rates is not None:
            val_rates = {k: validate_rate_pair(v, tier=k) for k, v in rates.items()}
            if self.cluster_ids is not None:
                self.budgets_pac = cluster_pac_tier_budgets(
                    self.tiers, self.r_obs, self.cluster_ids, val_rates, delta=self.delta
                )
                self.budget_mode = "rates_cluster_bernstein_hoeffding"
            else:
                self.budgets_pac, _ = pac_tier_budgets_from_audit(
                    raw_cell_counts, val_rates, delta=self.delta
                )
                self.budget_mode = "rates_iid_binomial"
            self.effective_rates = val_rates
        else:
            self.budgets_pac = {t: (0, 0) for t in np.unique(self.tiers)}
            self.effective_rates = {t: (0.0, 0.0) for t in np.unique(self.tiers)}
            self.budget_mode = "gold_standard_zero_budget"

    def compare(
        self,
        p_a: Any,
        p_b: Any,
        *,
        name_a: str = "Model A",
        name_b: str = "Model B",
        rules: str | Sequence[str] = ("brier",),
        p_thresh: float = 0.20,
        dca_range: tuple[float, float] = (0.05, 0.40),
        weights: dict[Any, Any] | None = None,
        include_im: bool = True,
        include_sesp: bool = False,
        eps_clip: float = 1e-4,
    ) -> PairAuditResult:
        """Audit paired dominance of Model A vs Model B across one or more scoring rules."""
        pa = validate_probabilities(p_a, name="p_a")
        pb = validate_probabilities(p_b, name="p_b")
        if pa.size != self.n or pb.size != self.n:
            raise ValueError(
                f"Input length mismatch: len(p_a)={pa.size}, len(p_b)={pb.size}, expected {self.n}."
            )
        rule_list = _normalize_rules(rules)
        rules_out: dict[str, dict[str, Any]] = {}

        for idx, rule in enumerate(rule_list):
            bd_pac = exact_alloy_paired_bounds(
                pa, pb, self.tiers, self.r_obs, self.budgets_pac,
                rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip,
            )
            status = (
                "CERTIFIED_A_BEATS_B"
                if bd_pac["certified_a_beats_b"]
                else ("CERTIFIED_B_BEATS_A" if bd_pac["certified_b_beats_a"] else "REVERSIBLE_INCONCLUSIVE")
            )
            entry: dict[str, Any] = {
                "sample_pac_bounds": bd_pac,
                "status_sample_pac": status,
            }

            if include_im and self.budget_mode != "gold_standard_zero_budget":
                im = imbens_manski_alloy_ci(
                    pa, pb, self.tiers, self.r_obs, self.effective_rates,
                    rule=rule, p_thresh=p_thresh, dca_range=dca_range,
                    n_boot=self.n_boot, cluster_ids=self.cluster_ids,
                    delta=self.delta, seed=self.seed + idx, eps_clip=eps_clip,
                )
                entry["population_imbens_manski"] = im

            if include_sesp and self.sesp is not None:
                entry["sesp_bounds"] = exact_alloy_sesp_bounds(
                    pa, pb, self.tiers, self.r_obs, self.sesp,
                    rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip,
                )

            if weights is not None:
                eps_s = compute_breakdown_epsilon(
                    pa, pb, self.tiers, self.r_obs, weights,
                    rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip,
                )
                entry["breakdown_eps_star"] = float(eps_s) if math.isfinite(eps_s) else None
                entry["breakdown_unbreakable"] = bool(not math.isfinite(eps_s))

            rules_out[rule] = entry

        return PairAuditResult(
            name_a=name_a,
            name_b=name_b,
            n=self.n,
            clustered=bool(self.cluster_ids is not None),
            delta=self.delta,
            budget_mode=self.budget_mode,
            cell_counts=dict(self.cell_counts),
            budgets_pac={str(k): (int(v[0]), int(v[1])) for k, v in self.budgets_pac.items()},
            effective_rates={str(k): (float(v[0]), float(v[1])) for k, v in self.effective_rates.items()},
            rules_results=rules_out,
        )

    def frontier_2d(
        self,
        p_a: Any,
        p_b: Any,
        tier_x: str,
        tier_y: str,
        *,
        flip_x: str = "fn",
        flip_y: str = "fn",
        grid_x: np.ndarray | None = None,
        rule: str = "brier",
        p_thresh: float = 0.20,
        dca_range: tuple[float, float] = (0.05, 0.40),
        fixed_budgets: dict | None = None,
        eps_clip: float = 1e-4,
    ) -> dict[str, Any]:
        """Compute the exact 2D monotonically non-increasing breakdown frontier (Proposition 1)."""
        return compute_2d_breakdown_frontier(
            p_a, p_b, self.tiers, self.r_obs, tier_x, tier_y,
            flip_x=flip_x, flip_y=flip_y, grid_x=grid_x,
            fixed_budgets=fixed_budgets, rule=rule, p_thresh=p_thresh,
            dca_range=dca_range, eps_clip=eps_clip,
        )

    def tournament(
        self,
        scores_dict: dict[str, Any],
        *,
        rule: str = "brier",
        p_thresh: float = 0.20,
        dca_range: tuple[float, float] = (0.05, 0.40),
        include_im: bool = True,
        y_oracle: Any | None = None,
        eps_clip: float = 1e-4,
    ) -> TournamentAuditResult:
        """Run a zero-multiplicity K-model dominance tournament (Corollary 1)."""
        rate_arg = (
            self.effective_rates
            if (include_im and self.budget_mode != "gold_standard_zero_budget")
            else None
        )
        res = run_dominance_tournament(
            scores_dict, self.tiers, self.r_obs, self.budgets_pac,
            rate_dict=rate_arg, rule=rule, p_thresh=p_thresh,
            dca_range=dca_range, y_oracle=y_oracle,
            cluster_ids=self.cluster_ids, n_boot=self.n_boot,
            delta=self.delta, seed=self.seed, eps_clip=eps_clip,
        )
        return TournamentAuditResult(
            rule=rule,
            n=self.n,
            n_models=res["n_models"],
            n_pairs=res["n_pairs"],
            clustered=bool(self.cluster_ids is not None),
            delta=self.delta,
            budget_mode=self.budget_mode,
            nodes=list(scores_dict.keys()),
            pairs_df=res["pairs_df"],
            edges_naive=res["edges_naive"],
            edges_pac=res["edges_pac"],
            edges_im_holm=res["edges_im_holm"],
            hasse_pac=res["hasse_pac"],
            strict_partial_order_pac=res["strict_partial_order_pac"],
            survival_rate_pac=res["survival_rate_pac"],
            survival_rate_im_holm=res["survival_rate_im_holm"],
            cell_counts=dict(self.cell_counts),
            budgets_pac={str(k): (int(v[0]), int(v[1])) for k, v in self.budgets_pac.items()},
            effective_rates={str(k): (float(v[0]), float(v[1])) for k, v in self.effective_rates.items()},
        )


def audit_pair(
    p_a: Any,
    p_b: Any,
    tiers: Any,
    r_obs: Any,
    *,
    name_a: str = "Model A",
    name_b: str = "Model B",
    rules: str | Sequence[str] = ("brier",),
    rates: dict[Any, tuple[float, float]] | None = None,
    audit_counts: dict[Any, Any] | None = None,
    budgets: dict[Any, tuple[int, int]] | None = None,
    sesp: dict[Any, tuple[float, float]] | None = None,
    weights: dict[Any, Any] | None = None,
    cluster_ids: Any | None = None,
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    delta: float = 0.05,
    n_boot: int = 400,
    seed: int = 42,
    include_im: bool = True,
    include_sesp: bool = False,
) -> PairAuditResult:
    """One-call convenience wrapper for a paired AlloyDom dominance audit."""
    auditor = AlloyAuditor(
        tiers, r_obs,
        rates=rates, audit_counts=audit_counts, budgets=budgets, sesp=sesp,
        cluster_ids=cluster_ids, delta=delta, n_boot=n_boot, seed=seed,
    )
    return auditor.compare(
        p_a, p_b,
        name_a=name_a, name_b=name_b, rules=rules,
        p_thresh=p_thresh, dca_range=dca_range, weights=weights,
        include_im=include_im, include_sesp=include_sesp,
    )


def audit_tournament(
    scores_dict: dict[str, Any],
    tiers: Any,
    r_obs: Any,
    *,
    rule: str = "brier",
    rates: dict[Any, tuple[float, float]] | None = None,
    audit_counts: dict[Any, Any] | None = None,
    budgets: dict[Any, tuple[int, int]] | None = None,
    cluster_ids: Any | None = None,
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    delta: float = 0.05,
    n_boot: int = 400,
    seed: int = 42,
    include_im: bool = True,
    y_oracle: Any | None = None,
) -> TournamentAuditResult:
    """One-call convenience wrapper for a K-model AlloyDom tournament."""
    auditor = AlloyAuditor(
        tiers, r_obs,
        rates=rates, audit_counts=audit_counts, budgets=budgets,
        cluster_ids=cluster_ids, delta=delta, n_boot=n_boot, seed=seed,
    )
    return auditor.tournament(
        scores_dict, rule=rule, p_thresh=p_thresh, dca_range=dca_range,
        include_im=include_im, y_oracle=y_oracle,
    )
