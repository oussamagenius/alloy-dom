# AlloyDom (`alloy-dom` v1.0.0)

**Exact $O(n \log n)$ paired model-dominance bounds, 2D breakdown frontiers, incorporation-bias diagnostics, and zero-multiplicity Hasse DAG tournaments under multi-tier imperfect clinical reference standards.**

`AlloyDom` checks, within a user-specified label-error budget, whether Model A strictly outperforms Model B on a shared latent binary ground truth $Y \in \{0,1\}^n$ when observed reference labels $R_i$ come from an *alloy* of imperfect tiers $T_i$ (e.g., biopsy histology, longitudinal follow-up, confocal microscopy, expert consensus, or clinical scoring rules) **without** assuming conditional independence $(p^{(A)}, p^{(B)}) \perp R \mid (Y, T)$.

---

## Key Features

- **Exact Savage linearization (`Theorem 1`):** Closed-form affine loss differences across five scoring and decision-analytic criteria (Brier and spherical are strictly proper; log-loss is evaluated on probabilities clipped to [1e-4, 1-1e-4]; threshold cost and the integrated decision-curve loss are proper but not strictly proper) (`brier`, `logloss`, `spherical`, `cost`, and Schervish `integrated_cost` DCA). Global bounds solved in $O(n\log n)$ time — matching integer MILP (HiGHS) to machine precision ($6.94\times 10^{-17}$ fixed-budget; $6.94\times 10^{-16}$ coupled Se/Sp) and running at $N=100{,}000$ in `24.9 ms` in a single process (Intel i7-6700K).
- **Exact breakdown frontiers (`Proposition 1`):** Coupled 2D $(\mathrm{Se}_t, \mathrm{Sp}_t)$ sweeps, scalar breakdown rate $\epsilon^*$, and monotonically non-increasing 2D breakdown frontiers $\partial\mathcal{F}^*(A \prec B)$.
- **Incorporation-bias mirage diagnostics (`Theorem 2`):** Exact closed-form asymptotic bias formula quantifying why Rogan–Gladen / Natarajan adjustments collapse under incorporation covariance.
- **Finite-sample & population inference (`Theorem 3`):** Exact Clopper–Pearson + Binomial tail PAC flip budgets from double-reference audits, Imbens–Manski (2004) population confidence intervals, and distribution-free patient-cluster Bernstein/Hoeffding budgets.
- **Multi-model tournaments (`Corollary 1`):** Simultaneous certification across all $\binom{K}{2}$ pairs of pre-specified models and all five criteria with no Bonferroni penalty on sample-level PAC bounds, yielding strictly transitive Hasse DAG partial orders.
- **Ergonomic tooling:** Reusable `AlloyAuditor` Python facade, strict RFC 8259 JSON export, backend-safe Matplotlib visualizations, self-contained HTML5 audit reports (useful as supporting documentation for `TRIPOD+AI` / `STARD` audits (not a compliance claim)), bundled synthetic cohorts, and multi-subcommand CLI (`alloy-dom-audit`).

---

## Installation

```bash
pip install -e .
```

For development and running the full test suite:

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Requires Python `>=3.10`, `numpy>=1.24`, `scipy>=1.11`, `pandas>=2.0`, `pyyaml>=6.0`, and `matplotlib>=3.8`.

---

## Quickstart

### Zero-download CLI demo

```bash
alloy-dom-audit demo --out-dir alloy_dom_demo_output
```

This generates a patient-clustered 5-model benchmark cohort, multi-rule pairwise JSON, Hasse tournament JSON, three publication-ready plots (forest plot, 2D breakdown frontier, Hasse DAG), and a single-file HTML5 report with zero external data downloads.

### Python API

```python
from alloy_dom import AlloyAuditor, make_multimodel_alloy_cohort

df, meta = make_multimodel_alloy_cohort(n=800, seed=42)

auditor = AlloyAuditor(
    tiers=df["tier"],
    r_obs=df["r_obs"],
    rates=meta["rates"],
    cluster_ids=df["patient_id"],
    delta=0.05,
)

pair_res = auditor.compare(
    df["cnn_backbone"], df["vit_backbone"],
    name_a="cnn_backbone", name_b="vit_backbone",
    rules="all", weights=meta["weights"],
)
print(pair_res.summary())

scores = {col: df[col].to_numpy() for col in meta["model_cols"]}
tourn_res = auditor.tournament(scores, rule="brier")
print(tourn_res.summary())
```

---

## Architecture & Repository Layout

```text
src/alloy_dom/
  validation.py     Defensive input checks & strict RFC 8259 JSON sanitizer
  exact_savage.py   Theorem 1 & Proposition 1 exact O(n log n) engine + HiGHS MILP oracle
  pac_inference.py  Theorems 2 & 3: bias formula, Clopper-Pearson PAC, cluster bounds, IM CI
  tournament.py     Corollary 1: strict partial order verifier, Hasse reduction, tournaments
  auditor.py        High-level AlloyAuditor facade & structured result dataclasses
  datasets.py       Bundled synthetic generators (zero-download demos & stress tests)
  plotting.py       Backend-safe Matplotlib forest, 2D frontier, and Hasse DAG plots
  reporting.py      Self-contained single-file HTML5 TRIPOD+AI/STARD report builder
  cli.py            Multi-subcommand CLI (`pair`, `tournament`, `demo`, + legacy mode)
  data_loader.py    Read-only loaders for external clinical cohort CSVs (ALLOY_DOM_DATA_DIR)
examples/           Three runnable zero-download example scripts
docs/               Quickstart, API reference, and CLI guide
tests/              Pytest suite covering theorems, edge cases, CLI, plots, and SHA-256 hashes
configs/            Campaign YAML configuration for reproducible validation
scripts/            Benchmark campaign and figure-generation scripts
outputs/            Hash-locked verification tables, figures, and SHA-256 manifest
```

## Documentation & Scientific Traceability

- **Guides:** [Quickstart](docs/quickstart.md) · [API Reference](docs/api_reference.md) · [CLI Guide](docs/cli_guide.md)
- **Runnable examples:** `examples/01_quickstart_pairwise_audit.py`, `examples/02_multimodel_tournament_hasse.py`, `examples/03_double_reference_and_2d_frontier.py`
- **Full proofs:** [`THEORY_PROOFS.md`](THEORY_PROOFS.md) (Theorems 1–3, Proposition 1, Corollary 1)
- **Pre-registration & audit trail:** [`PROTOCOL_PREREGISTRATION.md`](PROTOCOL_PREREGISTRATION.md) and [`PROTOCOL_ADDENDUM.md`](PROTOCOL_ADDENDUM.md) (document the initial pre-registered pilot validation and all post-audit extensions alongside SHA-256–verified campaign outputs in `outputs/manifest_hashes.json`).

---

## Citation & License

Released under the [MIT License](LICENSE). Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{ElGarrai2026AlloyDom,
  author  = {El Garrai, Oussama and El Meslouhi, Othmane and Abouelmehdi, Karim},
  title   = {AlloyDom: Exact Paired Dominance Auditing Under Multi-Tier Imperfect Reference Standards},
  version = {1.0.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/oussamagenius/alloy-dom}
}
```
