# Protocol Addendum — `AlloyDom` (`alloy-dom`)

> **Date:** 2026-12-26  
> **Trigger:** Internal code and statistical audit of the consolidated v0.1.0 package  
> **Pre-Registration Record:** [`PROTOCOL_PREREGISTRATION.md`](PROTOCOL_PREREGISTRATION.md) documents the initial pre-registered validation protocol. Early single-file prototype scripts and intermediate pilot outputs were superseded by the modular `v1.0.0` package and archived separately (available from the authors upon request). All public validation results are reproduced by `scripts/run_full_campaign.py` and verified via `outputs/manifest_hashes.json`.

---

## 1. Transparent Disclosure of the Initial Pre-Registered Pilot Verdict

The initial pre-registered CPU pilot validation (archived outside the public software release) returned **`NO_GO_OR_PARTIAL`** (`3/4` gates passed):
- **Gate 1 (Exactness vs MILP HiGHS):** `PASS` (`1.11e-16` / `1.11e-16`, `90/90` $\epsilon^*$)
- **Gate 2 (Layer 1 Synthetic, `distant_prereg`):** **`FAIL`** (`RG-CI max_cov = 95.6%`, `false_cert = 0.0%`, `AlloyPAC min_cov = 100.0%`) — strictly because the initial DGP separated Model A and Model B too widely for Rogan–Gladen bias to cross zero.
- **Gate 3 (Layer 2 Real `IARC N=87` + Semi-Synth `HAM`/`DDI`):** `PASS` (`16/90` real reversals, `AlloyPAC = 100.0%`, `0` false certs)
- **Gate 4 (Layer 3 Multi-Cohort Real Audit):** `PASS` (`6` unique Alloy-Proof, `9` unique Fragile)

---

## 2. Log of All Post-Pre-Registration Deviations & Audit Fixes

| Item | Pre-Registration (`2026-12-25`) | Hardened Package (`2026-12-26`) | Rationale |
|---|---|---|---|
| Scoring rules | `3` rules (`brier`, `logloss`, `cost`) | `5` rules (adds `spherical`, `integrated_cost` Schervish DCA) | Full proper-scoring & clinical-utility coverage |
| `D2` synthetic flips | Deterministic `int(round(p*m))` + single `distant_prereg` regime | **True Binomial flips** + adds realistic `equipoise` regime & closed-form **Theorem 2** check | Removes variance suppression; tests sign-reversal regime honestly |
| `D2b` exact boundary calibration | Not pre-registered | **Fixed population-quantile threshold** $q^* = Q_{1-r}(w \mid \text{cons}, R=0)$ on $M=500{,}000$ draws | Zero finite-sample order-statistic bias when verifying Imbens–Manski coverage at the upper boundary |
| `D3` `IARC N=87` validation | Single in-sample `N=87` evaluation (circular for `bd_pac`) | In-sample flagged as `oracle_in_sample_sanity` **+** **50 disjoint 50/50 split-sample OOS evaluations** (`43` audit / `44` target, `9,000` pair-rule checks) | Eliminates calibration-vs-evaluation circularity |
| `D4` semi-synthetic flips | Deterministic `int(round(eps*m))`, 1 noise regime | **True Binomial flips**, 4 error regimes (`independent`, `difficulty_correlated`, `incorporation_biased`, `asymmetric_fp_fn`) | Realistic sampling uncertainty |
| `D5` & `D6` `IARC_150` / `BUET_766` Swede rates | Point estimates `(0.05, 0.2836)` from `IARC N=87` | **Exact Clopper–Pearson double-reference audit** `((0, 20), (19, 67))` $\implies$ upper rates **`(0.1968, 0.4241)`** at $\delta=0.05$ | Properly propagates finite-sample uncertainty of `IARC N=87` (`0/20` FN, `19/67` FP) into `IARC_150` and `BUET_766` |
| `D6` multi-model tournament | Not pre-registered | Zero-multiplicity sample-level PAC DAG **+** population `IM+Holm` strict partial order checks on `ISIC2018`, `IARC_150`, `BUET_766` | Tests Corollary 1 transitivity & FWER behavior end-to-end |
| Theory labels | "Theorems 1–5" | **Theorems 1–3 + Proposition 1 + Corollary 1** | Honest mathematical calibration |
| Data path portability | Hardcoded Windows path | `ALLOY_DOM_DATA_DIR` env var override | Reproducible on external machines |

---

## 3. Data Provenance Notes

- **`HAM10000` (`N=7,470`) & `ISIC2018` (`N=1,150`):** `0` overlapping `lesion_id`s verified.
- **`BUET_766` (`N=766`):** `y_true == (swede_score >= 5)` at `100.0%` — strictly a **100% Swede clinical proxy**, never histopathology ground truth.
- **`PAD-UFES-20` (`N=1,891`):** Patient-clustered (`1,373` patients) using cluster-robust Bernstein/Hoeffding budgets and cluster bootstrap.
