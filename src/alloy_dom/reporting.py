"""
Self-contained single-file HTML5 audit report generator for AlloyDom.

Embeds inline CSS, tabular summaries, base64-encoded vector-crisp PNG figures,
and a strict RFC 8259 JSON appendix with zero external CDN dependencies.
Suitable for attaching directly to TRIPOD+AI / STARD regulatory audit packages.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from .plotting import (
    plot_2d_breakdown_frontier,
    plot_dominance_forest,
    plot_tournament_hasse,
)
from .validation import sanitize_json


def _fig_to_data_uri(fig: Figure, dpi: int = 180) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _esc(val: Any) -> str:
    return html.escape(str(val))


def render_html_audit_report(
    pair_result: Any | None = None,
    tournament_result: Any | None = None,
    frontier_res: dict[str, Any] | None = None,
    *,
    tier_x: str | None = None,
    tier_y: str | None = None,
    operating_point: tuple[float, float] | None = None,
    title: str = "AlloyDom Dominance Audit Report",
    out_path: str | Path | None = None,
) -> str:
    """
    Build a self-contained HTML5 report combining any combination of
    :class:`PairAuditResult`, :class:`TournamentAuditResult`, and 2D breakdown frontier.
    """
    sections: list[str] = []
    json_appendix: dict[str, Any] = {}

    ref_obj = pair_result if pair_result is not None else tournament_result
    if ref_obj is not None:
        tier_rows = []
        for t in sorted(ref_obj.cell_counts.keys()):
            n0, n1 = ref_obj.cell_counts[t]
            u0, u1 = ref_obj.budgets_pac.get(t, (0, 0))
            r0, r1 = ref_obj.effective_rates.get(t, (0.0, 0.0))
            tier_rows.append(
                f"<tr><td><code>{_esc(t)}</code></td>"
                f"<td>{n0}</td><td>{n1}</td>"
                f"<td>{r0:.4f}</td><td>{r1:.4f}</td>"
                f"<td>{u0}</td><td>{u1}</td></tr>"
            )
        sections.append(
            f"""
            <section class="card">
              <h2>Audit Configuration (TRIPOD+AI / STARD Summary)</h2>
              <div class="meta-grid">
                <div><strong>Sample size (n):</strong> {ref_obj.n}</div>
                <div><strong>Clustered:</strong> {ref_obj.clustered}</div>
                <div><strong>Significance &delta;:</strong> {ref_obj.delta}</div>
                <div><strong>Budget mode:</strong> <code>{_esc(ref_obj.budget_mode)}</code></div>
              </div>
              <table>
                <thead>
                  <tr><th>Tier</th><th>n(R=0)</th><th>n(R=1)</th>
                  <th>r<sub>FN</sub> upper</th><th>r<sub>FP</sub> upper</th>
                  <th>u<sub>FN</sub> budget</th><th>u<sub>FP</sub> budget</th></tr>
                </thead>
                <tbody>{''.join(tier_rows)}</tbody>
              </table>
            </section>
            """
        )

    if pair_result is not None:
        json_appendix["pair_audit"] = pair_result.to_dict()
        df_p = pair_result.to_dataframe()
        rows_html = []
        for _, r in df_p.iterrows():
            status = str(r["status_sample_pac"])
            badge_cls = "badge-ok" if "CERTIFIED" in status else "badge-warn"
            im_txt = (
                f"[{r['im_lo']:+.5f}, {r['im_hi']:+.5f}]"
                if "im_lo" in df_p.columns
                else "n/a"
            )
            eps_txt = "n/a"
            if "breakdown_eps_star" in df_p.columns:
                eps_txt = "inf" if bool(r["breakdown_unbreakable"]) else f"{r['breakdown_eps_star']:.4f}"
            rows_html.append(
                f"<tr><td><code>{_esc(r['rule'])}</code></td>"
                f"<td>{r['delta_obs']:+.5f}</td>"
                f"<td>[{r['pac_lo']:+.5f}, {r['pac_hi']:+.5f}]</td>"
                f"<td>{_esc(im_txt)}</td>"
                f"<td>{_esc(eps_txt)}</td>"
                f"<td><span class='badge {badge_cls}'>{_esc(status)}</span></td></tr>"
            )
        fig_f = plot_dominance_forest(pair_result)
        uri_f = _fig_to_data_uri(fig_f)
        sections.append(
            f"""
            <section class="card">
              <h2>Pairwise Dominance: {_esc(pair_result.name_a)} vs {_esc(pair_result.name_b)}</h2>
              <p class="note">Negative &Delta;L favors <strong>{_esc(pair_result.name_a)}</strong>.</p>
              <table>
                <thead>
                  <tr><th>Rule</th><th>Observed &Delta;L(R)</th><th>Sample PAC Bounds</th>
                  <th>Imbens&ndash;Manski CI</th><th>Breakdown &epsilon;*</th><th>Status</th></tr>
                </thead>
                <tbody>{''.join(rows_html)}</tbody>
              </table>
              <figure><img src="{uri_f}" alt="Dominance forest plot"/></figure>
            </section>
            """
        )

    if frontier_res is not None and tier_x and tier_y:
        fig_fr = plot_2d_breakdown_frontier(
            frontier_res, tier_x=tier_x, tier_y=tier_y, operating_point=operating_point
        )
        uri_fr = _fig_to_data_uri(fig_fr)
        sections.append(
            f"""
            <section class="card">
              <h2>Exact 2D Breakdown Frontier ({_esc(tier_x)} vs {_esc(tier_y)})</h2>
              <figure><img src="{uri_fr}" alt="2D breakdown frontier"/></figure>
            </section>
            """
        )

    if tournament_result is not None:
        json_appendix["tournament_audit"] = tournament_result.to_dict()
        spo = tournament_result.strict_partial_order_pac
        fig_h = plot_tournament_hasse(
            tournament_result.nodes,
            tournament_result.hasse_pac,
            edges_naive=tournament_result.edges_naive,
        )
        uri_h = _fig_to_data_uri(fig_h)
        t_rows = []
        for _, r in tournament_result.pairs_df.iterrows():
            cert = bool(r["pac_certified"])
            badge = "<span class='badge badge-ok'>PAC Certified</span>" if cert else "<span class='badge badge-warn'>Unresolved</span>"
            t_rows.append(
                f"<tr><td>{_esc(r['model_a'])}</td><td>{_esc(r['model_b'])}</td>"
                f"<td>{r['delta_obs']:+.5f}</td>"
                f"<td>[{r['pac_lo']:+.5f}, {r['pac_hi']:+.5f}]</td>"
                f"<td>{_esc(r['pac_winner'])}</td><td>{badge}</td></tr>"
            )
        sections.append(
            f"""
            <section class="card">
              <h2>Zero-Multiplicity Dominance Tournament ({_esc(tournament_result.rule)})</h2>
              <div class="meta-grid">
                <div><strong>Models (K):</strong> {tournament_result.n_models}</div>
                <div><strong>Pairs:</strong> {tournament_result.n_pairs}</div>
                <div><strong>PAC edges:</strong> {len(tournament_result.edges_pac)} ({100*tournament_result.survival_rate_pac:.1f}%)</div>
                <div><strong>Valid DAG:</strong> {spo['valid_strict_partial_order']} (violations: {spo['transitive_violations']})</div>
              </div>
              <figure><img src="{uri_h}" alt="Certified Hasse DAG"/></figure>
              <table>
                <thead>
                  <tr><th>Model A</th><th>Model B</th><th>Observed &Delta;L</th>
                  <th>PAC Bounds</th><th>Winner</th><th>Status</th></tr>
                </thead>
                <tbody>{''.join(t_rows)}</tbody>
              </table>
            </section>
            """
        )

    json_txt = html.escape(json.dumps(sanitize_json(json_appendix), indent=2, allow_nan=False))
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{_esc(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; line-height: 1.5; }}
    .wrap {{ max-width: 980px; margin: 0 auto; }}
    header {{ margin-bottom: 20px; border-bottom: 2px solid #0b7a75; padding-bottom: 10px; }}
    header h1 {{ margin: 0; font-size: 1.6rem; color: #0f172a; }}
    header p {{ margin: 4px 0 0; color: #475569; font-size: 0.92rem; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
             padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
    h2 {{ margin-top: 0; font-size: 1.15rem; color: #0b7a75; }}
    .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                  gap: 10px; margin-bottom: 12px; font-size: 0.92rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 10px; }}
    th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    figure {{ margin: 16px 0 4px; text-align: center; }}
    figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
    .badge-ok {{ background: #ccfbf1; color: #115e59; }}
    .badge-warn {{ background: #fee2e2; color: #991b1b; }}
    .note {{ font-size: 0.88rem; color: #475569; margin: 4px 0 8px; }}
    details summary {{ cursor: pointer; font-weight: 600; color: #334155; }}
    pre {{ background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px;
           overflow-x: auto; font-size: 0.78rem; max-height: 360px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>{_esc(title)}</h1>
      <p>Generated by <strong>AlloyDom v1.0.0</strong> &mdash; Exact paired dominance bounds under multi-tier imperfect reference standards (no conditional-independence assumption).</p>
    </header>
    {''.join(sections)}
    <section class="card">
      <details>
        <summary>Machine-Readable Audit Appendix (Strict RFC 8259 JSON)</summary>
        <pre>{json_txt}</pre>
      </details>
    </section>
  </div>
</body>
</html>
"""
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc, encoding="utf-8")
    return doc
