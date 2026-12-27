"""
Generate all 5 empirical validation figures (vector PDF + 300 dpi PNG) for AlloyDom
and refresh outputs/manifest_hashes.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_incorporation_mirage() -> None:
    df = pd.read_csv(TABLES / "d2_synthetic_incorporation_stress.csv")
    th2 = pd.read_csv(TABLES / "d2_theorem2_bias_check.csv")

    eq = df[df["regime"] == "equipoise"]
    eq_th2 = th2[th2["regime"] == "equipoise"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    ax = axes[0]
    ax.plot(eq["rho_inc"], eq["cov_alloy_pac_pct"], "o-", lw=2.3, color="#1b7837", label="AlloyDom PAC (sample)")
    ax.plot(eq["rho_inc"], eq["cov_im_pct"], "D-", lw=2.1, color="#2166ac", label="AlloyDom IM (population)")
    if "cov_plugin_bounds_pct" in eq.columns:
        ax.plot(eq["rho_inc"], eq["cov_plugin_bounds_pct"], "v:", lw=1.9, color="#762a83", label="Plug-in sharp bounds")
    ax.plot(eq["rho_inc"], eq["cov_rg_ci_pct"], "s-", lw=2.3, color="#b2182b", label="Rogan-Gladen CI (oracle Se/Sp)")
    ax.plot(eq["rho_inc"], eq["cov_naive_pct"], "^--", lw=1.7, color="#737373", label="Naive R bootstrap")
    ax.axhline(95.0, ls=":", lw=1.0, color="#2166ac")
    ax.set_xlabel(r"Incorporation Correlation $\rho_{\mathrm{inc}}$")
    ax.set_ylabel("Coverage (%)")
    ax.set_title("A. Coverage Under Equipoise (1,000 reps)")
    ax.set_ylim(-4, 108)
    ax.legend(fontsize=7.8, loc="center right", bbox_to_anchor=(0.99, 0.56))
    bc_path = TABLES / "d2_boundary_calibration.csv"
    if bc_path.exists():
        bc = pd.read_csv(bc_path).iloc[0]
        ax.text(
            0.98, 0.24,
            f"Exact boundary check (1k reps):\nPlug-in {bc['cov_plugin_bounds_pct']:.1f}% | IM {bc['cov_im_pct']:.1f}% | PAC {bc['cov_alloy_pac_pct']:.1f}%",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#bdbdbd", lw=0.7),
        )

    ax = axes[1]
    ax.plot(eq["rho_inc"], eq["false_cert_rg_pct"], "s-", lw=2.3, color="#b2182b", label="Rogan-Gladen CI")
    ax.plot(eq["rho_inc"], eq["false_cert_im_pct"], "D-", lw=2.1, color="#2166ac", label="AlloyDom IM")
    ax.plot(eq["rho_inc"], eq["false_cert_pac_pct"], "o--", lw=1.9, color="#1b7837", label="AlloyDom PAC")
    ax.set_xlabel(r"Incorporation Correlation $\rho_{\mathrm{inc}}$")
    ax.set_ylabel("False Dominance Certification (%)")
    ax.set_title("B. Wrong-Winner Certification Rate")
    ax.set_ylim(-4, 108)
    ax.legend(fontsize=8.2, loc="upper left")

    ax = axes[2]
    ax.plot(eq_th2["rho_inc"], eq_th2["emp_bias"], "o", ms=8, color="#2166ac", label="Empirical RG bias (N=200k)")
    ax.plot(eq_th2["rho_inc"], eq_th2["theory_bias"], "-", lw=2.1, color="#d6604d", label="Theorem 2 exact formula")
    ax.axhline(abs(float(eq_th2["mu_true"].iloc[0])), ls="--", lw=1.2, color="#111111", label=r"$|\mu_{\mathrm{true}}|$ reversal threshold")
    ax.set_xlabel(r"Incorporation Correlation $\rho_{\mathrm{inc}}$")
    ax.set_ylabel(r"Bias $\mathbb{E}[\hat{\Delta}_{\mathrm{RG}} - \Delta_L(Y)]$")
    ax.set_title("C. Theorem 2 Exact Bias Validation")
    ax.legend(fontsize=7.8, loc="upper left")

    plt.tight_layout()
    _save(fig, "fig1_incorporation_mirage")


def fig2_iarc_double_ref_reversals() -> None:
    df = pd.read_csv(TABLES / "d3_iarc_double_ref_real.csv")
    sb = df[df["rule"] == "brier"].copy()
    sc = df[df["rule"] == "cost"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for ax, sub, title in [
        (axes[0], sb, r"A. WHO/IARC (N=87): Brier $\Delta_{\mathrm{Swede}}$ vs $\Delta_{\mathrm{Biopsy}}$"),
        (axes[1], sc, r"B. WHO/IARC (N=87): Cost ($p_t=0.20$) Reversals & AlloyPAC"),
    ]:
        nonrev = sub[~sub["reversed"]]
        rev = sub[sub["reversed"]]
        ax.scatter(nonrev["delta_swede"], nonrev["delta_biopsy"], s=34, alpha=0.58, color="#2166ac", label=f"Same sign (n={len(nonrev)})")
        if len(rev) > 0:
            # Show vertical AlloyPAC error bar for reversed pairs
            y_mid = 0.5 * (rev["alloy_pac_lo"] + rev["alloy_pac_hi"])
            y_err = np.vstack([y_mid - rev["alloy_pac_lo"], rev["alloy_pac_hi"] - y_mid])
            ax.errorbar(rev["delta_swede"], y_mid, yerr=y_err, fmt="none", ecolor="#b2182b", alpha=0.35, lw=1.0, zorder=1)
            ax.scatter(rev["delta_swede"], rev["delta_biopsy"], s=65, marker="X", color="#b2182b", zorder=3, label=f"REAL reversal (n={len(rev)})")
        lim_x = max(abs(sub["delta_swede"]).max(), 0.02) * 1.15
        lim_y = max(abs(sub["delta_biopsy"]).max(), 0.02) * 1.15
        ax.axhline(0.0, color="black", lw=0.8)
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_xlim(-lim_x, lim_x)
        ax.set_ylim(-lim_y, lim_y)
        ax.set_xlabel(r"Observed $\Delta_L$ on Swede $\geq 5$")
        ax.set_ylabel(r"True $\Delta_L$ on Biopsy Histology")
        ax.set_title(title)
        ax.legend(fontsize=8.2, loc="upper left")

    sp_path = TABLES / "d3_iarc_split_sample_validation.csv"
    if sp_path.exists():
        dsp = pd.read_csv(sp_path)
        n_sp = int(dsp["n_splits"].iloc[0])
        tot_ev = int(dsp["n_oos_evals"].sum())
        tot_fc = int(dsp["pac_oos_false_certs"].sum())
        min_cov = float(dsp["pac_oos_contain_pct"].min())
        axes[1].text(
            0.97, 0.06,
            f"Disjoint OOS ({n_sp} splits 43/44, {tot_ev:,} evals):\n"
            f"PAC contain ≥ {min_cov:.1f}% | false certs = {tot_fc}",
            transform=axes[1].transAxes, ha="right", va="bottom", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#bdbdbd", lw=0.7),
        )

    plt.tight_layout()
    _save(fig, "fig2_iarc_double_ref_reversals")


def fig3_semisynth_regimes() -> None:
    df = pd.read_csv(TABLES / "d4_semisynth_oracle_containment.csv")
    regimes = ["independent", "difficulty_correlated", "incorporation_biased", "asymmetric_fp_fn"]
    r_labels = ["Independent", "Difficulty\ncorrelated", "Incorporation\nbiased", "Asymmetric\nFP + FN"]
    eps_vals = sorted(df["eps"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), sharey=True)
    w = 0.24
    x = np.arange(len(regimes))

    for ax, dname, title in [
        (axes[0], "HAM10000_Histo", "A. HAM10000 Histo (N=3,085, 200 reps/cell)"),
        (axes[1], "Stanford_DDI", "B. Stanford DDI (N=656, 200 reps/cell)"),
    ]:
        sub = df[df["dataset"] == dname]
        colors_rg = ["#fddbc7", "#ef8a62", "#b2182b"]
        for k, eps in enumerate(eps_vals):
            vals_rg = [float(sub[(sub["regime"] == r) & (sub["eps"] == eps)]["cov_rg_ci_pct"].iloc[0]) for r in regimes]
            ax.bar(x + (k - 1) * w, vals_rg, width=w, color=colors_rg[k], edgecolor="#333333", lw=0.4, label=rf"RG-CI ($\epsilon={eps:.2f}$)")
        # AlloyPAC min across eps shown as green horizontal marker
        vals_al = [float(sub[sub["regime"] == r]["cov_alloy_pac_pct"].min()) for r in regimes]
        ax.plot(x, vals_al, "o--", color="#1b7837", lw=2.0, ms=7, label="AlloyDom PAC (min across $\\epsilon$)")
        ax.axhline(95.0, ls=":", color="#1b7837", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels, fontsize=8.5)
        ax.set_ylim(0, 110)
        ax.set_title(title)
        if ax is axes[0]:
            ax.set_ylabel("Oracle Containment (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.4, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    _save(fig, "fig3_semisynth_regimes")


def fig4_2d_breakdown_frontier() -> None:
    df = pd.read_csv(TABLES / "d5_2d_breakdown_frontiers.csv")
    fig, ax = plt.subplots(figsize=(7.6, 5.1))

    palette = {
        ("HAM10000", "convnextv2_b vs dinov2_b"): ("#b2182b", "-", "HAM10000: ConvNeXt vs DINOv2 (Fragile)"),
        ("ISIC2018", "ham_convnextv2_b vs ham_dinov2_b"): ("#ef8a62", "--", "ISIC2018: ConvNeXt vs DINOv2 (Inconclusive)"),
        ("ISIC2018", "natmed_ai vs ham_convnextv2_b"): ("#1b7837", "-", "ISIC2018: NatMed AI vs ConvNeXt (Alloy-Proof)"),
        ("ISIC2018", "natmed_crowd vs ham_convnextv2_b"): ("#2166ac", "-.", "ISIC2018: NatMed Crowd vs ConvNeXt (Alloy-Proof)"),
    }
    for (coh, pair), (col, ls, lbl) in palette.items():
        sub = df[(df["cohort"] == coh) & (df["pair"] == pair)].sort_values("eps_fn_followup")
        ey = np.where(np.isinf(sub["eps_fn_consensus_star"]), 0.45, np.minimum(sub["eps_fn_consensus_star"], 0.45))
        ax.step(sub["eps_fn_followup"], ey, where="post", color=col, ls=ls, lw=2.3, label=lbl)

    # Plausibility box (clinical literature prior)
    rect = plt.Rectangle((0.0, 0.0), 0.015, 0.08, facecolor="#1b7837", alpha=0.14, edgecolor="#1b7837", lw=1.2, ls=":")
    ax.add_patch(rect)
    ax.annotate(
        "Clinical plausibility\nregion (FU ≤ 1.5%, Cons ≤ 8%)",
        xy=(0.013, 0.072), xytext=(0.022, 0.165),
        fontsize=8.0, color="#1b7837",
        arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.0),
    )

    ax.set_xlim(0.0, 0.15)
    ax.set_ylim(0.0, 0.46)
    ax.set_xlabel(r"Follow-Up False-Negative Error Rate $\epsilon_{\mathrm{FN,FU}}$")
    ax.set_ylabel(r"Breakdown Consensus FN Rate $\epsilon^*_{\mathrm{FN,cons}}$ (cap 0.45)")
    ax.set_title(r"Exact 2D Breakdown Frontier $\partial\mathcal{F}^*$ (Brier Score)")
    ax.legend(fontsize=8.1, loc="upper right")

    plt.tight_layout()
    _save(fig, "fig4_2d_breakdown_frontier")


def fig5_multi_cohort_tournament() -> None:
    d5 = pd.read_csv(TABLES / "d5_real_5cohorts_audit.csv")
    d6 = pd.read_csv(TABLES / "d6_tournament_certification.csv")

    b_rows = d5[d5["rule"] == "brier"].copy().reset_index(drop=True)
    short = (
        b_rows["cohort"].str.replace("_766", "", regex=False).str.replace("_150", "", regex=False)
        + ": "
        + b_rows["pair"]
        .str.replace("convnextv2_b", "CNX", regex=False)
        .str.replace("dinov2_b", "DINO", regex=False)
        .str.replace("natmed_", "NM_", regex=False)
        .str.replace("baseline_softmax_mil_dinov2", "MIL", regex=False)
        .str.replace("ablation_unrouted_cbm", "Unrt", regex=False)
        .str.replace("ensemble_rrcbm", "RRCBM", regex=False)
        .str.replace("clinical_tab", "ClinTab", regex=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: Forest plot of Imbens-Manski CI vs Observed point estimate (Brier)
    ax = axes[0]
    yp = np.arange(len(b_rows))
    for idx, row in b_rows.iterrows():
        col = "#1b7837" if row["status"] == "ALLOY_PROOF" else ("#b2182b" if row["status"] == "FRAGILE_REVERSIBLE" else "#737373")
        ax.plot([row["im_lo"], row["im_hi"]], [idx, idx], color=col, lw=2.3, alpha=0.88)
        ax.plot(row["delta_obs"], idx, "o", color=col, ms=5.5)
        eps_txt = "∞" if np.isinf(row["eps_star"]) else f"{row['eps_star']:.3f}"
        ax.text(max(b_rows["im_hi"].max(), 0.16) + 0.008, idx, f"ε*={eps_txt}", va="center", fontsize=7.0, color=col)
    ax.axvline(0.0, color="black", lw=0.9, ls="--")
    ax.set_yticks(yp)
    ax.set_yticklabels(short, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(b_rows["im_lo"].min() - 0.02, max(b_rows["im_hi"].max(), 0.16) + 0.065)
    ax.set_xlabel(r"Paired $\Delta_{\mathrm{Brier}}$ (Imbens-Manski 95% CI; < 0 favors left model)")
    ax.set_title("A. Multi-Cohort Paired Dominance (5 Cohorts, Brier)")

    # Panel B: Theorem 5 tournament edge survival
    ax = axes[1]
    labels_t = d6["cohort"].str.replace("_766", "", regex=False).str.replace("_150", "", regex=False) + "\n(" + d6["rule"].str.replace("integrated_cost", "int_cost", regex=False) + ")"
    x = np.arange(len(d6))
    bw = 0.36
    ax.bar(x - bw / 2, d6["survival_pac_pct"], width=bw, color="#1b7837", label="PAC sample-level (0 mult. penalty)")
    ax.bar(x + bw / 2, d6["survival_im_holm_pct"], width=bw, color="#2166ac", label="IM + Holm FWER (population)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_t, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pairwise Edges Surviving (%)")
    ax.set_title("B. Corollary 1 Tournament (IARC/BUET: CP Audit)")
    ax.legend(fontsize=7.6, loc="upper right")

    plt.tight_layout()
    _save(fig, "fig5_multi_cohort_tournament")


def refresh_manifest() -> None:
    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    files = [
        ROOT / "configs" / "campaign_config.yaml",
        ROOT / "THEORY_PROOFS.md",
    ]
    addendum = ROOT / "PROTOCOL_ADDENDUM.md"
    if addendum.exists():
        files.append(addendum)
    files += sorted(TABLES.glob("*.csv")) + sorted(FIGS.glob("*"))
    manifest = {str(p.relative_to(ROOT)).replace("\\", "/"): _sha256(p) for p in files if p.is_file()}
    (ROOT / "outputs" / "manifest_hashes.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated 5 PDF+PNG figures and refreshed manifest_hashes.json ({len(manifest)} entries).")


def main() -> None:
    fig1_incorporation_mirage()
    fig2_iarc_double_ref_reversals()
    fig3_semisynth_regimes()
    fig4_2d_breakdown_frontier()
    fig5_multi_cohort_tournament()
    refresh_manifest()


if __name__ == "__main__":
    main()
