"""
Self-contained synthetic benchmark generators for zero-download demos,
tutorials, and reproducible verification of AlloyDom.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .exact_savage import savage_paired_weights


def make_incorporation_bias_cohort(
    n: int = 1000,
    rho_inc: float = 0.8,
    seed: int = 42,
    clustered: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Generate an equipoise three-tier clinical cohort (``histo``, ``follow_up``,
    ``consensus``) with controlled incorporation bias in the ``consensus`` tier.

    Under strong ``rho_inc`` (e.g., 0.8), observed reference labels ``R`` in the
    ``consensus`` tier selectively flip true positives ``Y=1 -> R=0`` where
    Model A and Model B disagree (correlated with Savage weight ``w``), causing
    conditional-independence adjustments (Rogan-Gladen / Natarajan) to exhibit
    severe bias while AlloyDom maintains coverage.

    Returns ``(df, metadata)`` where ``df`` contains columns:
    ``p_model_a``, ``p_model_b``, ``tier``, ``r_obs``, ``y_true`` (and ``patient_id``
    when ``clustered=True``), and ``metadata`` contains ``rates``, ``sesp``,
    ``weights``, ``rho_inc``, and ``seed``.
    """
    if n < 30:
        raise ValueError(f"n must be >= 30, got {n}.")
    if not (0.0 <= rho_inc <= 1.0):
        raise ValueError(f"rho_inc must lie in [0, 1], got {rho_inc}.")

    rng = np.random.default_rng(seed)
    y_true = (rng.uniform(size=n) < 0.35).astype(np.int64)
    tiers = rng.choice(["histo", "follow_up", "consensus"], size=n, p=[0.20, 0.25, 0.55])

    # Equipoise models: Model A is slightly better calibrated than Model B on latent Y
    shared = rng.normal(0.0, 0.55, size=n)
    pa = np.clip(expit(1.55 * (y_true - 0.5) + shared + rng.normal(0.0, 0.45, size=n)), 0.01, 0.99)
    pb = np.clip(expit(1.42 * (y_true - 0.5) + shared + rng.normal(0.0, 0.60, size=n)), 0.01, 0.99)

    r_obs = y_true.copy()
    # Mild follow-up false negatives (~3%)
    fu_pos = np.flatnonzero((tiers == "follow_up") & (y_true == 1))
    if fu_pos.size > 0:
        r_obs[fu_pos[rng.uniform(size=fu_pos.size) < 0.03]] = 0

    # Consensus tier: incorporation-biased flips correlated with Savage weight w
    _, w = savage_paired_weights(pa, pb, rule="brier")
    cons_pos = np.flatnonzero((tiers == "consensus") & (y_true == 1))
    cons_neg = np.flatnonzero((tiers == "consensus") & (y_true == 0))

    target_fn = 0.14
    target_fp = 0.05
    if cons_pos.size > 0:
        # Higher flip probability where w is negative (favors Model A if Y=1, so flipping hurts A)
        z = -w[cons_pos]
        z_std = float(np.std(z))
        z_norm = (z - float(np.mean(z))) / (z_std if z_std > 1e-12 else 1.0)
        strength = 3.0 * rho_inc
        prob_fn = expit(np.log(target_fn / (1.0 - target_fn)) + strength * z_norm)
        # Re-center mean flip probability approximately near target_fn
        scale = target_fn / max(float(np.mean(prob_fn)), 1e-6)
        prob_fn = np.clip(prob_fn * scale, 0.0, 0.95)
        r_obs[cons_pos[rng.uniform(size=cons_pos.size) < prob_fn]] = 0

    if cons_neg.size > 0:
        r_obs[cons_neg[rng.uniform(size=cons_neg.size) < target_fp]] = 1

    data: dict[str, np.ndarray] = {
        "p_model_a": pa,
        "p_model_b": pb,
        "tier": tiers,
        "r_obs": r_obs,
        "y_true": y_true,
    }
    if clustered:
        # Simulate patient clusters of size 1..3
        pids: list[str] = []
        g = 0
        while len(pids) < n:
            sz = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
            pids.extend([f"PAT_{g:04d}"] * min(sz, n - len(pids)))
            g += 1
        data["patient_id"] = np.array(pids)

    df = pd.DataFrame(data)

    # Compute empirical tier error rates & (Se, Sp) for reference metadata
    rates: dict[str, tuple[float, float]] = {}
    sesp: dict[str, tuple[float, float]] = {}
    for t in ("histo", "follow_up", "consensus"):
        m_t = tiers == t
        m_r0 = m_t & (r_obs == 0)
        m_r1 = m_t & (r_obs == 1)
        m_y1 = m_t & (y_true == 1)
        m_y0 = m_t & (y_true == 0)
        r_fn = float(np.mean(y_true[m_r0] == 1)) if np.any(m_r0) else 0.0
        r_fp = float(np.mean(y_true[m_r1] == 0)) if np.any(m_r1) else 0.0
        se = float(np.mean(r_obs[m_y1] == 1)) if np.any(m_y1) else 1.0
        sp = float(np.mean(r_obs[m_y0] == 0)) if np.any(m_y0) else 1.0
        if t == "histo":
            rates[t] = (0.0, 0.0)
            sesp[t] = (1.0, 1.0)
        else:
            rates[t] = (round(r_fn, 4), round(r_fp, 4))
            sesp[t] = (round(se, 4), round(sp, 4))

    meta = {
        "rates": rates,
        "sesp": sesp,
        "weights": {"histo": (0.0, 0.0), "follow_up": (0.25, 0.0), "consensus": (1.0, 0.35)},
        "rho_inc": float(rho_inc),
        "seed": int(seed),
    }
    return df, meta


def make_multimodel_alloy_cohort(
    n: int = 800,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Generate a realistic 5-model clinical benchmark across 3 alloyed reference tiers
    (``histo``, ``follow_up``, ``consensus``) with patient clustering.

    Produces both clearly separated (*Alloy-Proof*) model pairs and closely matched
    (*Fragile / Reversible*) pairs, forming a non-trivial multi-layer Hasse DAG.

    Returns ``(df, metadata)`` where ``df`` includes ``patient_id``, ``tier``,
    ``r_obs``, ``y_true``, and the 5 model columns:
    ``ensemble_ai``, ``cnn_backbone``, ``vit_backbone``, ``clinical_score``,
    ``baseline_linear``.
    """
    if n < 60:
        raise ValueError(f"n must be >= 60, got {n}.")

    rng = np.random.default_rng(seed)

    # Create patient clusters (approx 1.4 lesions/patient on average)
    pids: list[str] = []
    g = 0
    while len(pids) < n:
        sz = int(rng.choice([1, 2, 3], p=[0.65, 0.25, 0.10]))
        pids.extend([f"P{g:04d}"] * min(sz, n - len(pids)))
        g += 1
    patient_id = np.array(pids)

    y_true = (rng.uniform(size=n) < 0.36).astype(np.int64)
    tiers = rng.choice(["histo", "follow_up", "consensus"], size=n, p=[0.50, 0.28, 0.22])

    # Latent difficulty + 5 calibrated models with structured separation
    latent = y_true - 0.5
    shared_err = rng.normal(0.0, 0.35, size=n)

    scores = {
        "ensemble_ai": np.clip(expit(3.10 * latent + shared_err + rng.normal(0.0, 0.35, n)), 0.01, 0.99),
        "cnn_backbone": np.clip(expit(2.05 * latent + shared_err + rng.normal(0.0, 0.50, n)), 0.01, 0.99),
        "vit_backbone": np.clip(expit(1.92 * latent + shared_err + rng.normal(0.0, 0.55, n)), 0.01, 0.99),
        "clinical_score": np.clip(expit(1.10 * latent + rng.normal(0.0, 0.65, n)), 0.01, 0.99),
        "baseline_linear": np.clip(expit(0.35 * latent + rng.normal(0.0, 0.75, n)), 0.01, 0.99),
    }

    # Imperfect reference labels in non-histo tiers (realistic rates)
    r_obs = y_true.copy()
    fu_pos = np.flatnonzero((tiers == "follow_up") & (y_true == 1))
    fu_neg = np.flatnonzero((tiers == "follow_up") & (y_true == 0))
    co_pos = np.flatnonzero((tiers == "consensus") & (y_true == 1))
    co_neg = np.flatnonzero((tiers == "consensus") & (y_true == 0))

    if fu_pos.size > 0:
        r_obs[fu_pos[rng.uniform(size=fu_pos.size) < 0.04]] = 0
    if fu_neg.size > 0:
        r_obs[fu_neg[rng.uniform(size=fu_neg.size) < 0.02]] = 1
    if co_pos.size > 0:
        r_obs[co_pos[rng.uniform(size=co_pos.size) < 0.10]] = 0
    if co_neg.size > 0:
        r_obs[co_neg[rng.uniform(size=co_neg.size) < 0.06]] = 1

    data: dict[str, np.ndarray] = {
        "patient_id": patient_id,
        "tier": tiers,
        "r_obs": r_obs,
        "y_true": y_true,
    }
    data.update(scores)
    df = pd.DataFrame(data)

    meta = {
        "model_cols": list(scores.keys()),
        "rates": {
            "histo": (0.0, 0.0),
            "follow_up": (0.04, 0.02),
            "consensus": (0.10, 0.06),
        },
        "audit_counts": {
            "histo": (0.0, 0.0),
            "follow_up": ((2, 80), (2, 120)),
            "consensus": ((5, 60), (4, 80)),
        },
        "weights": {
            "histo": (0.0, 0.0),
            "follow_up": (0.4, 0.2),
            "consensus": (1.0, 0.6),
        },
        "seed": int(seed),
    }
    return df, meta
