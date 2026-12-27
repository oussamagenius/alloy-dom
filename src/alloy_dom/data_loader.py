"""
Read-only loaders for harmonized external clinical cohorts used in the AlloyDom
benchmark campaign. Strictly never modifies source CSV files.

Set the environment variable ``ALLOY_DOM_DATA_DIR`` (or pass ``data_dir=...``)
pointing to the directory containing the cohort CSV files. For zero-download
reproducible workflows, use :mod:`alloy_dom.datasets`.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(os.environ.get("ALLOY_DOM_DATA_DIR", "data"))

IARC_MODEL_COLS = [
    "score_ensemble_rrcbm",
    "score_dinov2_b_lora_rrcbm",
    "score_convnextv2_b_rrcbm",
    "score_baseline_softmax_mil_dinov2",
    "score_convnextv2_b",
    "score_dinov2_b",
    "score_biomedclip",
    "score_qwen25_vl_7b",
    "score_internvl3_8b",
    "score_huatuo_qwen25_7b",
]


def _resolve_dir(data_dir: str | Path | None) -> Path:
    return Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR


def _read_cohort_csv(filename: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    base = _resolve_dir(data_dir)
    path = base / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Cohort CSV not found: '{path}'. "
            "Set the ALLOY_DOM_DATA_DIR environment variable (or pass data_dir=...) "
            "to the directory containing the clinical cohort CSVs. "
            "For zero-download demos and tests, use alloy_dom.datasets "
            "(make_incorporation_bias_cohort / make_multimodel_alloy_cohort) "
            "or run `alloy-dom-audit demo`."
        )
    return pd.read_csv(path)


def load_ham10000(data_dir: str | Path | None = None, histo_only: bool = False) -> pd.DataFrame:
    """Load the harmonized HAM10000 dermatology cohort (optionally restricted to ``B_verified == 1``)."""
    df = _read_cohort_csv("ham10000_partial_verif.csv", data_dir)
    if histo_only:
        df = df[df["B_verified"] == 1].reset_index(drop=True)
    return df


def load_isic2018(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the harmonized ISIC 2018 reader-study dermatology cohort."""
    return _read_cohort_csv("isic2018_natmed_partial_verif.csv", data_dir)


def load_pad_ufes(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the patient-clustered PAD-UFES-20 smartphone dermatology cohort with ``tier_alloy``."""
    df = _read_cohort_csv("pad_ufes_partial_verif.csv", data_dir).copy()
    df["tier_alloy"] = np.where(df["B_verified"].to_numpy(int) == 1, "histo", "clinical")
    return df


def load_iarc_paired(data_dir: str | Path | None = None, swede_cutoff: float = 5.0) -> pd.DataFrame:
    """Load the paired WHO/IARC colposcopy subset having both Swede score and biopsy histology."""
    df = _read_cohort_csv("iarc_real_partial_verif.csv", data_dir)
    sub = df[(df["B_verified"] == 1) & (df["swede_score"] >= 0)].reset_index(drop=True).copy()
    sub["r_swede"] = (sub["swede_score"].to_numpy(float) >= swede_cutoff).astype(np.int64)
    sub["y_biopsy"] = sub["y_obs"].to_numpy(np.int64)
    sub["tier_alloy"] = "swede"
    return sub


def load_iarc_150(data_dir: str | Path | None = None, swede_cutoff: float = 5.0) -> pd.DataFrame:
    """Load the alloyed WHO/IARC colposcopy cohort combining ``histo`` and ``swede_only`` tiers."""
    df = _read_cohort_csv("iarc_real_partial_verif.csv", data_dir)
    sub = df[df["swede_score"] >= 0].reset_index(drop=True).copy()
    sub["tier_alloy"] = np.where(sub["B_verified"].to_numpy(int) == 1, "histo", "swede_only")
    sub["r_alloy"] = np.where(
        sub["B_verified"].to_numpy(int) == 1,
        sub["y_obs"].to_numpy(int),
        (sub["swede_score"].to_numpy(float) >= swede_cutoff).astype(int),
    )
    return sub


def load_buet(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the BUET colposcopy cohort (100% Swede-derived clinical proxy tier ``swede``)."""
    df = _read_cohort_csv("buet_full_histo.csv", data_dir).copy()
    df["tier_alloy"] = "swede"
    return df


def load_ddi(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the biopsy-verified Stanford DDI dermatology cohort."""
    return _read_cohort_csv("ddi_full_histo.csv", data_dir).copy()
