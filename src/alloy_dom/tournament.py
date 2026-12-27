"""
Multi-Model Dominance Tournament & Strict Partial Order Hasse DAG (Corollary 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .exact_savage import exact_alloy_paired_bounds, paired_loss_diff
from .pac_inference import imbens_manski_alloy_ci
from .validation import validate_delta, validate_probabilities


def _holm_bonferroni(p_vals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Step-down Holm-Bonferroni rejection indicators at FWER level alpha."""
    p = np.asarray(p_vals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    rejected = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(order):
        if p[idx] <= alpha / float(m - rank):
            rejected[idx] = True
        else:
            break
    return rejected


def check_strict_partial_order(edges: set[tuple[str, str]], nodes: list[str]) -> dict:
    """
    Verify irreflexivity, asymmetry, transitivity, and acyclicity of directed dominance edges
    (u, v) meaning u strictly beats v.
    """
    irreflexive = all((u, u) not in edges for u in nodes)
    asymmetric = all((v, u) not in edges for (u, v) in edges)
    transitive_violations = 0
    for u, v in edges:
        for w in nodes:
            if (v, w) in edges and (u, w) not in edges:
                transitive_violations += 1
    # Topological cycle check via Kahn's algorithm
    indeg = {u: 0 for u in nodes}
    adj = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    queue = [u for u in nodes if indeg[u] == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    is_dag = visited == len(nodes)
    return {
        "irreflexive": irreflexive,
        "asymmetric": asymmetric,
        "transitive": transitive_violations == 0,
        "transitive_violations": transitive_violations,
        "is_dag": is_dag,
        "valid_strict_partial_order": bool(irreflexive and asymmetric and transitive_violations == 0 and is_dag),
    }


def hasse_reduction(edges: set[tuple[str, str]], nodes: list[str]) -> set[tuple[str, str]]:
    """Transitive reduction (Hasse cover edges) of a strict partial order DAG."""
    cover = set(edges)
    for u, w in list(edges):
        for v in nodes:
            if v != u and v != w and (u, v) in edges and (v, w) in edges:
                cover.discard((u, w))
                break
    return cover


def run_dominance_tournament(
    scores_dict: dict[str, np.ndarray],
    tiers: np.ndarray,
    r_obs: np.ndarray,
    budgets_pac: dict,
    rate_dict: dict | None = None,
    rule: str = "brier",
    p_thresh: float = 0.20,
    dca_range: tuple[float, float] = (0.05, 0.40),
    y_oracle: np.ndarray | None = None,
    cluster_ids: np.ndarray | None = None,
    n_boot: int = 400,
    delta: float = 0.05,
    seed: int = 42,
    eps_clip: float = 1e-4,
) -> dict:
    """
    Corollary 1: Run pairwise tournament across K models on a shared alloyed dataset.
    Returns pairwise DataFrame, edge sets (naive, sample-PAC zero-multiplicity, population IM+Holm),
    strict partial order checks, Hasse cover edges, and optional oracle reversal counts.
    """
    delta = validate_delta(delta)
    if len(scores_dict) < 2:
        raise ValueError(f"scores_dict must contain at least 2 models, got {len(scores_dict)}.")
    names = list(scores_dict.keys())
    for nm in names:
        validate_probabilities(scores_dict[nm], name=f"scores_dict['{nm}']")
    k_models = len(names)
    rows = []
    edges_naive: set[tuple[str, str]] = set()
    edges_pac: set[tuple[str, str]] = set()
    p_vals_im = []

    for i in range(k_models):
        for j in range(i + 1, k_models):
            ma, mb = names[i], names[j]
            pa = np.asarray(scores_dict[ma], dtype=np.float64)
            pb = np.asarray(scores_dict[mb], dtype=np.float64)
            bd_pac = exact_alloy_paired_bounds(
                pa, pb, tiers, r_obs, budgets_pac,
                rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip,
            )
            d_obs = bd_pac["delta_obs"]
            if d_obs < 0.0:
                edges_naive.add((ma, mb))
            elif d_obs > 0.0:
                edges_naive.add((mb, ma))

            if bd_pac["certified_a_beats_b"]:
                edges_pac.add((ma, mb))
            elif bd_pac["certified_b_beats_a"]:
                edges_pac.add((mb, ma))

            row = {
                "model_a": ma,
                "model_b": mb,
                "rule": rule,
                "delta_obs": d_obs,
                "pac_lo": bd_pac["delta_lo"],
                "pac_hi": bd_pac["delta_hi"],
                "pac_certified": bool(bd_pac["certified_a_beats_b"] or bd_pac["certified_b_beats_a"]),
                "pac_winner": ma if bd_pac["certified_a_beats_b"] else (mb if bd_pac["certified_b_beats_a"] else "UNRESOLVED"),
            }

            if rate_dict is not None:
                im = imbens_manski_alloy_ci(
                    pa, pb, tiers, r_obs, rate_dict, rule=rule, p_thresh=p_thresh,
                    dca_range=dca_range, n_boot=n_boot, cluster_ids=cluster_ids,
                    delta=delta, seed=seed + 31 * i + j, eps_clip=eps_clip,
                )
                row["im_lo"] = im["im_lo"]
                row["im_hi"] = im["im_hi"]
                row["p_im_two_sided"] = im["p_im_two_sided"]
                row["im_winner_raw"] = ma if im["im_cert_a_beats_b"] else (mb if im["im_cert_b_beats_a"] else "UNRESOLVED")
                p_vals_im.append(im["p_im_two_sided"])

            if y_oracle is not None:
                d_ora = paired_loss_diff(
                    pa, pb, y_oracle, rule=rule, p_thresh=p_thresh, dca_range=dca_range, eps_clip=eps_clip
                )
                row["delta_oracle"] = d_ora
                row["naive_reversed_vs_oracle"] = bool(d_obs * d_ora < -1e-12)
                row["pac_contains_oracle"] = bool(bd_pac["delta_lo"] - 1e-12 <= d_ora <= bd_pac["delta_hi"] + 1e-12)
                row["pac_false_cert"] = bool(
                    (bd_pac["certified_a_beats_b"] and d_ora >= 0.0)
                    or (bd_pac["certified_b_beats_a"] and d_ora <= 0.0)
                )

            rows.append(row)

    df_pairs = pd.DataFrame(rows)
    edges_im_holm: set[tuple[str, str]] = set()
    if rate_dict is not None and len(p_vals_im) > 0:
        rej = _holm_bonferroni(np.asarray(p_vals_im), alpha=delta)
        df_pairs["im_holm_certified"] = rej
        for r_idx, row in df_pairs.iterrows():
            if bool(rej[r_idx]):
                if row["delta_obs"] < 0.0:
                    edges_im_holm.add((row["model_a"], row["model_b"]))
                elif row["delta_obs"] > 0.0:
                    edges_im_holm.add((row["model_b"], row["model_a"]))

    spo_pac = check_strict_partial_order(edges_pac, names)
    hasse_pac = hasse_reduction(edges_pac, names)
    n_pairs = len(df_pairs)

    return {
        "n_models": k_models,
        "n_pairs": n_pairs,
        "rule": rule,
        "pairs_df": df_pairs,
        "edges_naive": edges_naive,
        "edges_pac": edges_pac,
        "edges_im_holm": edges_im_holm,
        "hasse_pac": hasse_pac,
        "n_edges_naive": len(edges_naive),
        "n_edges_pac": len(edges_pac),
        "n_edges_im_holm": len(edges_im_holm),
        "n_hasse_pac": len(hasse_pac),
        "survival_rate_pac": float(len(edges_pac) / n_pairs) if n_pairs > 0 else 0.0,
        "survival_rate_im_holm": float(len(edges_im_holm) / n_pairs) if n_pairs > 0 else 0.0,
        "strict_partial_order_pac": spo_pac,
    }
