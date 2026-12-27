"""
Defensive input validation and strict JSON serialization utilities for AlloyDom.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def validate_probabilities(p: Any, name: str = "p") -> np.ndarray:
    """Validate a non-empty 1D array of finite probabilities in [0, 1]."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        raise ValueError(
            f"{name} values must lie in [0, 1], got range [{lo:.6g}, {hi:.6g}]."
        )
    return arr


def validate_binary_labels(y: Any, name: str = "r_obs") -> np.ndarray:
    """Validate a non-empty 1D array of binary labels strictly in {0, 1}."""
    raw = np.asarray(y)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {raw.shape}.")
    if raw.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if raw.dtype == np.bool_:
        return raw.astype(np.int64)
    if not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)):
        raise ValueError(f"{name} must be numeric binary (0/1), got dtype {raw.dtype}.")
    arr_f = raw.astype(np.float64)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if not np.all((arr_f == 0.0) | (arr_f == 1.0)):
        uniq = np.unique(arr_f)[:8]
        raise ValueError(f"{name} must contain strictly binary values in {{0, 1}}, got {uniq.tolist()}.")
    return arr_f.astype(np.int64)


def validate_1d_array(x: Any, name: str) -> np.ndarray:
    """Validate a non-empty 1D array (e.g., tier or cluster labels)."""
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return arr


def validate_aligned_inputs(
    p_a: Any,
    p_b: Any,
    tiers: Any,
    r_obs: Any,
    cluster_ids: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and align paired probabilities, tier labels, binary references, and optional clusters."""
    pa = validate_probabilities(p_a, name="p_a")
    pb = validate_probabilities(p_b, name="p_b")
    t_arr = validate_1d_array(tiers, name="tiers")
    r_arr = validate_binary_labels(r_obs, name="r_obs")
    n = pa.size
    if pb.size != n or t_arr.size != n or r_arr.size != n:
        raise ValueError(
            f"Input length mismatch: len(p_a)={n}, len(p_b)={pb.size}, "
            f"len(tiers)={t_arr.size}, len(r_obs)={r_arr.size}."
        )
    c_arr: np.ndarray | None = None
    if cluster_ids is not None:
        c_arr = validate_1d_array(cluster_ids, name="cluster_ids")
        if c_arr.size != n:
            raise ValueError(
                f"Input length mismatch: len(cluster_ids)={c_arr.size} vs expected {n}."
            )
    return pa, pb, t_arr, r_arr, c_arr


def validate_delta(delta: float) -> float:
    """Validate significance / failure probability delta strictly in (0, 1)."""
    val = float(delta)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"delta must be a finite float strictly in (0, 1), got {delta!r}.")
    return val


def validate_rate_pair(pair: Any, tier: Any = "") -> tuple[float, float]:
    """Validate a (rate_fn, rate_fp) pair with finite values in [0, 1]."""
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(
            f"Error rate pair for tier '{tier}' must be a 2-tuple (rate_fn, rate_fp), got {pair!r}."
        )
    r_fn, r_fp = float(pair[0]), float(pair[1])
    if not (math.isfinite(r_fn) and math.isfinite(r_fp)):
        raise ValueError(f"Error rates for tier '{tier}' must be finite, got ({r_fn}, {r_fp}).")
    if not (0.0 <= r_fn <= 1.0 and 0.0 <= r_fp <= 1.0):
        raise ValueError(
            f"Error rates for tier '{tier}' must lie in [0, 1], got ({r_fn}, {r_fp})."
        )
    return r_fn, r_fp


def validate_sesp_pair(pair: Any, tier: Any = "") -> tuple[float, float]:
    """Validate a (Se_min, Sp_min) pair with finite values in [0, 1]."""
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(
            f"(Se, Sp) pair for tier '{tier}' must be a 2-tuple (se_min, sp_min), got {pair!r}."
        )
    se, sp = float(pair[0]), float(pair[1])
    if not (math.isfinite(se) and math.isfinite(sp)):
        raise ValueError(f"(Se, Sp) values for tier '{tier}' must be finite, got ({se}, {sp}).")
    if not (0.0 <= se <= 1.0 and 0.0 <= sp <= 1.0):
        raise ValueError(
            f"(Se, Sp) values for tier '{tier}' must lie in [0, 1], got ({se}, {sp})."
        )
    return se, sp


def sanitize_json(obj: Any) -> Any:
    """
    Recursively convert NumPy types, sets, and non-finite floats into strict RFC 8259
    JSON-serializable Python objects (converting inf/-inf/nan to None).
    """
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, int):
        return obj
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [sanitize_json(x) for x in sorted(obj, key=str)]
    return obj
