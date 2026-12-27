# AlloyDom Quickstart Guide

## Installation

Install directly from the repository root with Python 3.10+:

```bash
pip install -e .
```

To include the test suite dependencies:

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Zero-Download Demo

Run the complete end-to-end demonstration (5-model patient-clustered alloyed cohort, multi-rule audit, 2D breakdown frontier, certified Hasse DAG, JSON reports, and self-contained HTML5 report):

```bash
alloy-dom-audit demo --out-dir alloy_dom_demo_output
```

## Minimal Python Workflow

```python
from alloy_dom import AlloyAuditor, make_multimodel_alloy_cohort

df, meta = make_multimodel_alloy_cohort(n=800, seed=42)

auditor = AlloyAuditor(
    tiers=df["tier"],
    r_obs=df["r_obs"],
    rates=meta["rates"],
    cluster_ids=df["patient_id"],  # Optional: cluster-robust Bernstein/Hoeffding
    delta=0.05,
)

# Compare a pair across all 5 proper/decision-analytic scoring rules
pair_res = auditor.compare(
    df["cnn_backbone"],
    df["vit_backbone"],
    name_a="cnn_backbone",
    name_b="vit_backbone",
    rules="all",
    weights=meta["weights"],
)
print(pair_res.summary())

# Run a zero-multiplicity K-model tournament (Corollary 1)
scores = {col: df[col].to_numpy() for col in meta["model_cols"]}
tourn_res = auditor.tournament(scores, rule="brier")
print(tourn_res.summary())
```

## Core Scoring Rules

| Rule | Formula $L(p, y)$ | Clinical interpretation |
|---|---|---|
| `brier` | $(p - y)^2$ | Calibration + discrimination (default) |
| `logloss` | $-y\log p - (1-y)\log(1-p)$ (clipped) | Strict probability scoring |
| `spherical` | $-(yp + (1-y)(1-p))/\sqrt{p^2+(1-p)^2}$ | Robust bounded proper score |
| `cost` | $p_t \mathbf{1}[p\ge p_t](1-y) + (1-p_t)\mathbf{1}[p<p_t]y$ | Threshold decision utility (DCA) |
| `integrated_cost` | $\frac{1}{b-a}\int_a^b L_{p_t}(p,y)\,dp_t$ | Schervish integrated DCA loss |

Convention: $\Delta L = \mathbb{E}[L(p_A, Y) - L(p_B, Y)]$. Negative values favor **Model A**.

## Using External Clinical Cohort CSVs

`alloy_dom.data_loader` provides read-only loaders for the harmonized cohorts described in the benchmark campaign. Set the `ALLOY_DOM_DATA_DIR` environment variable before calling them:

```bash
export ALLOY_DOM_DATA_DIR=/path/to/harmonized/cohorts
```

On Windows PowerShell:

```powershell
$env:ALLOY_DOM_DATA_DIR = "C:\path\to\harmonized\cohorts"
```
