"""
Publication-ready, backend-safe Matplotlib visualizations for AlloyDom.

Uses the object-oriented ``Figure`` + ``FigureCanvasAgg`` API exclusively so
plots render reliably on headless servers, CI runners, Windows, and Linux
without mutating Matplotlib's global pyplot state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Colorblind-safe palette
_COL_CERT = "#0B7A75"   # teal
_COL_REV = "#C84B31"    # vermilion
_COL_IM = "#2B5B84"     # steel blue
_COL_OBS = "#1F2937"    # dark slate
_COL_MUTED = "#6B7280"  # gray


def _save_if_requested(fig: Figure, out_path: str | Path | None, dpi: int = 220) -> None:
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")


def plot_dominance_forest(
    pair_result: Any,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> Figure:
    """
    Horizontal interval forest plot across scoring rules comparing observed
    ``Delta_L(R)``, sample-level AlloyDom PAC bounds, and population
    Imbens-Manski confidence intervals.
    """
    rules_dict = pair_result.rules_results
    rules = list(rules_dict.keys())
    k = len(rules)
    fig = Figure(figsize=(8.6, max(2.8, 0.85 * k + 1.5)), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    y_pos = np.arange(k)[::-1]
    all_vals: list[float] = [0.0]

    for yi, rule in zip(y_pos, rules):
        entry = rules_dict[rule]
        pac = entry["sample_pac_bounds"]
        d_obs = float(pac["delta_obs"])
        p_lo, p_hi = float(pac["delta_lo"]), float(pac["delta_hi"])
        is_cert = bool(pac["certified_a_beats_b"] or pac["certified_b_beats_a"])
        col = _COL_CERT if is_cert else _COL_REV
        all_vals.extend([d_obs, p_lo, p_hi])

        # Population Imbens-Manski CI (wider thin bar behind PAC)
        if "population_imbens_manski" in entry:
            im = entry["population_imbens_manski"]
            im_lo, im_hi = float(im["im_lo"]), float(im["im_hi"])
            all_vals.extend([im_lo, im_hi])
            ax.plot(
                [im_lo, im_hi], [yi - 0.14, yi - 0.14],
                color=_COL_IM, linewidth=2.2, solid_capstyle="round",
                label="Imbens-Manski CI (pop.)" if yi == y_pos[0] else None,
            )
            ax.plot([im_lo, im_hi], [yi - 0.14, yi - 0.14], "|", color=_COL_IM, markersize=8)

        # Sample PAC interval
        ax.plot(
            [p_lo, p_hi], [yi + 0.08, yi + 0.08],
            color=col, linewidth=4.2, solid_capstyle="round",
            label="AlloyDom PAC (Alloy-Proof)" if (is_cert and yi == y_pos[0]) else None,
        )
        # Observed point estimate
        ax.scatter(
            [d_obs], [yi + 0.08], color=_COL_OBS, s=46, zorder=5,
            label=r"Observed $\Delta\widehat{L}(R)$" if yi == y_pos[0] else None,
        )

    # Legend fallback ensuring both cert/rev colors are clear when mixed
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=_COL_OBS, markersize=6.5, label=r"Observed $\Delta\widehat{L}(R)$"),
        Line2D([0], [0], color=_COL_CERT, lw=4, label="PAC bound (Alloy-Proof)"),
        Line2D([0], [0], color=_COL_REV, lw=4, label="PAC bound (Reversible)"),
    ]
    if any("population_imbens_manski" in rules_dict[r] for r in rules):
        handles.append(Line2D([0], [0], color=_COL_IM, lw=2.2, label="Imbens-Manski 95% CI"))

    xmin, xmax = min(all_vals), max(all_vals)
    pad = max(0.01, 0.16 * (xmax - xmin))
    ax.set_xlim(xmin - pad, xmax + pad * 1.45)
    ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.2, zorder=1)

    for yi, rule in zip(y_pos, rules):
        entry = rules_dict[rule]
        pac = entry["sample_pac_bounds"]
        is_cert = bool(pac["certified_a_beats_b"] or pac["certified_b_beats_a"])
        tag = "Alloy-Proof" if is_cert else "Reversible"
        if "breakdown_eps_star" in entry:
            ev = "inf" if entry["breakdown_unbreakable"] else f"{entry['breakdown_eps_star']:.3f}"
            tag = f"{tag} (eps*={ev})"
        ax.text(
            xmax + pad * 0.12, yi, tag, va="center", ha="left",
            fontsize=8.2, fontweight="bold",
            color=_COL_CERT if is_cert else _COL_REV,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r.replace("_", "\n") for r in rules], fontsize=9)
    ax.set_xlabel(rf"Paired loss difference $\Delta L = L({pair_result.name_a}) - L({pair_result.name_b})$   (< 0 favors {pair_result.name_a})", fontsize=9.5)
    ax.set_title(
        title or f"AlloyDom Paired Dominance Audit: {pair_result.name_a} vs {pair_result.name_b}",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=8)

    fig.tight_layout()
    _save_if_requested(fig, out_path)
    return fig


def plot_2d_breakdown_frontier(
    frontier_res: dict[str, Any],
    tier_x: str,
    tier_y: str,
    *,
    operating_point: tuple[float, float] | None = None,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> Figure:
    """
    Plot the exact 2D monotonically non-increasing breakdown frontier (Proposition 1),
    shading the certified (winner-preserving) region below the curve and the
    reversible region above it.
    """
    ex = np.asarray(frontier_res["eps_x"], dtype=np.float64)
    ey = np.asarray(frontier_res["eps_y_star"], dtype=np.float64)
    finite_mask = np.isfinite(ey)

    fig = Figure(figsize=(6.4, 4.6), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    y_cap = float(np.max(ey[finite_mask])) * 1.15 if np.any(finite_mask) else 0.30
    y_cap = max(0.10, min(1.0, y_cap))
    if operating_point is not None:
        y_cap = max(y_cap, float(operating_point[1]) * 1.25)
    ey_plot = np.where(finite_mask, np.minimum(ey, y_cap), y_cap)

    ax.fill_between(ex, 0.0, ey_plot, color=_COL_CERT, alpha=0.18, label="Certified (no reversal)")
    ax.fill_between(ex, ey_plot, y_cap, color=_COL_REV, alpha=0.14, label="Reversal possible")
    ax.step(ex, ey_plot, where="post", color=_COL_OBS, linewidth=2.2, label=r"Exact frontier $\partial\mathcal{F}^*$")

    if operating_point is not None:
        ox, oy = float(operating_point[0]), float(operating_point[1])
        ax.scatter(
            [ox], [oy], color="#D97706", edgecolor="black", s=95, marker="*", zorder=6,
            label=f"Assumed ({ox:.3f}, {oy:.3f})",
        )

    ax.set_xlim(float(ex[0]), float(ex[-1]))
    ax.set_ylim(0.0, y_cap)
    ax.set_xlabel(f"Cell error rate in tier '{tier_x}'", fontsize=9.5)
    ax.set_ylabel(f"Breakdown error rate in tier '{tier_y}'", fontsize=9.5)
    ax.set_title(
        title or f"Exact 2D Breakdown Frontier ({tier_x} vs {tier_y})",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.2)

    fig.tight_layout()
    _save_if_requested(fig, out_path)
    return fig


def _compute_dag_layers(nodes: Sequence[str], edges: set[tuple[str, str]]) -> dict[str, int]:
    """Longest-path topological layer assignment (layer 0 = undominated top models)."""
    indeg = {u: 0 for u in nodes}
    children: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        if u in children and v in indeg:
            children[u].append(v)
            indeg[v] += 1

    depth = {u: 0 for u in nodes}
    queue = [u for u in nodes if indeg[u] == 0]
    visited = 0
    while queue:
        cur = queue.pop(0)
        visited += 1
        for nxt in children[cur]:
            if depth[nxt] < depth[cur] + 1:
                depth[nxt] = depth[cur] + 1
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if visited < len(nodes):
        # Fallback if caller accidentally supplies a non-DAG
        return {u: i for i, u in enumerate(nodes)}
    return depth


def plot_tournament_hasse(
    nodes: Sequence[str],
    hasse_edges: set[tuple[str, str]],
    *,
    edges_naive: set[tuple[str, str]] | None = None,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> Figure:
    """
    Render a layered Hasse diagram (transitive reduction of the certified
    strict partial order DAG from Corollary 1) without external graph libraries.
    """
    node_list = list(nodes)
    layers = _compute_dag_layers(node_list, hasse_edges)
    max_layer = max(layers.values()) if layers else 0

    grouped: dict[int, list[str]] = {lv: [] for lv in range(max_layer + 1)}
    for u in node_list:
        grouped[layers[u]].append(u)

    coords: dict[str, tuple[float, float]] = {}
    max_width = max((len(v) for v in grouped.values()), default=1)
    for lv, grp in grouped.items():
        grp_sorted = sorted(grp)
        m = len(grp_sorted)
        xs = np.linspace(-(m - 1) * 0.9, (m - 1) * 0.9, m) if m > 1 else np.array([0.0])
        y = float(max_layer - lv) * 1.15
        for x, nm in zip(xs, grp_sorted):
            coords[nm] = (float(x), y)

    fig_w = max(5.6, 2.3 * max_width + 1.4)
    fig_h = max(3.4, 1.35 * (max_layer + 1) + 1.1)
    fig = Figure(figsize=(fig_w, fig_h), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    # Draw certified Hasse cover edges (top -> bottom: u beats v)
    for u, v in sorted(hasse_edges):
        if u not in coords or v not in coords:
            continue
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        arrow = FancyArrowPatch(
            (x1, y1 - 0.22), (x2, y2 + 0.22),
            arrowstyle="-|>", mutation_scale=13, linewidth=2.0,
            color=_COL_CERT, shrinkA=2, shrinkB=2, zorder=2,
        )
        ax.add_patch(arrow)

    # Draw node boxes
    box_w = 1.45
    box_h = 0.42
    for nm, (x, y) in coords.items():
        label = nm.replace("_", "\n") if len(nm) > 16 else nm
        rect = FancyBboxPatch(
            (x - box_w / 2.0, y - box_h / 2.0), box_w, box_h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="#F0FDFA", edgecolor=_COL_CERT, linewidth=1.6, zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#111827", zorder=4)

    all_x = [c[0] for c in coords.values()]
    all_y = [c[1] for c in coords.values()]
    ax.set_xlim(min(all_x) - 1.15, max(all_x) + 1.15)
    ax.set_ylim(min(all_y) - 0.65, max(all_y) + 0.65)
    ax.axis("off")

    subtitle = f"Certified Hasse cover edges: {len(hasse_edges)}"
    if edges_naive is not None:
        subtitle += f"  (vs {len(edges_naive)} naive observed edges)"
    ax.set_title(title or "AlloyDom Certified Hasse Dominance DAG", fontsize=11, fontweight="bold", pad=12)
    fig.text(0.5, 0.02, subtitle, ha="center", fontsize=8.5, color=_COL_MUTED)

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save_if_requested(fig, out_path)
    return fig
