"""
Example 01: Quickstart paired dominance audit under incorporation bias.

Demonstrates how Rogan-Gladen / Natarajan conditional-independence adjustments
can exhibit severe sign bias under incorporation covariance, whereas AlloyDom
maintains valid exact bounds and Imbens-Manski population intervals.

Run with zero external data downloads:
    python examples/01_quickstart_pairwise_audit.py
"""

from __future__ import annotations

from alloy_dom import (
    AlloyAuditor,
    incorporation_bias_formula,
    make_incorporation_bias_cohort,
    paired_loss_diff,
    rogan_gladen_ci_baseline,
)


def main() -> None:
    df, meta = make_incorporation_bias_cohort(n=1200, rho_inc=0.85, seed=42)

    pa = df["p_model_a"].to_numpy()
    pb = df["p_model_b"].to_numpy()
    tiers = df["tier"].to_numpy()
    r_obs = df["r_obs"].to_numpy()
    y_true = df["y_true"].to_numpy()

    d_true = paired_loss_diff(pa, pb, y_true, rule="brier")
    rg = rogan_gladen_ci_baseline(pa, pb, tiers, r_obs, meta["sesp"], rule="brier", n_boot=300)
    bias_th2 = incorporation_bias_formula(pa, pb, tiers, y_true, r_obs, meta["sesp"], rule="brier")

    print(f"True latent Brier diff (A - B): {d_true:+.5f}")
    print(f"Rogan-Gladen point / 95% CI:    {rg['delta_rg']:+.5f}  [{rg['ci_lo']:+.5f}, {rg['ci_hi']:+.5f}]")
    print(f"Theorem 2 bias check:           emp={rg['delta_rg'] - d_true:+.5f} vs formula={bias_th2:+.5f}\n")

    auditor = AlloyAuditor(tiers, r_obs, rates=meta["rates"], delta=0.05, n_boot=300, seed=42)
    res = auditor.compare(
        pa, pb,
        name_a="Model A",
        name_b="Model B",
        rules="all",
        weights=meta["weights"],
    )
    print(res.summary())


if __name__ == "__main__":
    main()
