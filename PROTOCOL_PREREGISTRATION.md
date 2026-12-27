# Pre-Registered Validation Protocol — `AlloyDom` (`alloy-dom`)

> **Freeze Date:** December 25, 2026 (prior to execution on real clinical cohorts)  
> **Compute Budget:** `0 EUR` GPU (100% local CPU, strict read-only access via `ALLOY_DOM_DATA_DIR`)  
> **Governance Rule:** External source cohort CSVs are never modified. No pre-registered gate threshold is lowered post-execution.

---

## 1. Methodological Question

Large clinical benchmarks routinely rely on an **alloyed (multi-tier composite) reference standard** $(T_i, R_i)$ combining histopathology (`histo`), longitudinal follow-up (`follow_up`), confocal microscopy (`confocal`), photographic consensus (`consensus`), or visual clinical scores (`Swede >= 5`).

Three initial core results were pre-registered for falsification (subsequently reorganized as Theorems 1–3, Proposition 1, and Corollary 1 in [`THEORY_PROOFS.md`](THEORY_PROOFS.md); see [`PROTOCOL_ADDENDUM.md`](PROTOCOL_ADDENDUM.md)):
1. **Exact Savage Linearization & Multi-Tier Fréchet Paired Dominance in $O(n\log n)$:** For binary scoring and decision-analytic criteria (`brier`, clipped `logloss`, threshold `cost` at $p_t$), the paired loss difference $\Delta_L(A, B; Y) = \frac{1}{n}\sum_{i=1}^n [L(p_i^{(A)}, Y_i) - L(p_i^{(B)}, Y_i)]$ evaluated on the **shared latent vector $Y \in \{0,1\}^n$** is affine in $Y$. Over the multi-tier flip-budget polytope without conditional independence, $\mathcal{Y}(\mathbf{u}) = \{Y \in \{0,1\}^n : \sum_{i \in \mathcal{I}_{t,0}} Y_i \le u_{t,0},\; \sum_{i \in \mathcal{I}_{t,1}} (1-Y_i) \le u_{t,1}\;\forall t\}$, exact sharp bounds $[\underline{\Delta}_L(\mathbf{u}), \overline{\Delta}_L(\mathbf{u})]$ are computed via greedy sorting in $O(n\log n)$ time.
2. **Exact 2D Coupled $(\mathrm{Se}_t, \mathrm{Sp}_t)$ Sweep & Breakdown Point $\epsilon^*$:** When tier errors are constrained by lower bounds $(\underline{\mathrm{Se}}_t, \underline{\mathrm{Sp}}_t)$, sweeping $u_{t,1} \in \{0, \dots, n_{t,1}\}$ with $u_{t,0}^{\max}(u_{t,1})$ solves the integer optimization problem exactly in $O(n\log n)$ time without a general-purpose MILP solver. The breakdown rate $\epsilon^*$ quantifies the minimum per-group error margin required to reverse the apparent winner.
3. **Finite-Sample PAC Envelope from Internal Double-Reference Audits:** When error rates $(\epsilon_{t,\mathrm{FN}}, \epsilon_{t,\mathrm{FP}})$ are estimated from an internal validation cohort carrying both proxy and definitive labels $(R_i, Y_i^{\mathrm{histo}})$ (e.g., WHO/IARC $N=87$), combining one-sided Clopper–Pearson bounds ($\delta / (2C)$) with exact Binomial upper tails ($1 - \delta / (2C)$) guarantees $\mathbb{P}(\Delta_L(A, B; Y) \in [\underline{\Delta}_L, \overline{\Delta}_L]) \ge 1 - \delta$ without conditional independence.

---

## 2. Pre-Registered Falsification Gates (`GO` requires `Gate 1 ∧ Gate 2 ∧ Gate 3 ∧ Gate 4`)

- **Gate 1 (`[SELF-TEST]` Exact Integer Agreement vs. HiGHS MILP):**
  - Across 30 randomized multi-tier instances ($n \in \{40, 80, 120\}$, $K=3$ tiers) × 3 criteria (`brier`, `logloss`, `cost` at $p_t = 0.20$), both `exact_alloy_paired_bounds` (fixed budgets) and `exact_alloy_sesp_bounds` (coupled $(\mathrm{Se}_t, \mathrm{Sp}_t)$ constraints) match `scipy.optimize.milp` (HiGHS) to **`max_abs_err < 1e-12`**.
  - Consistency of the scalar breakdown point $\epsilon^*$ verified on **100%** of tested instances.
- **Gate 2 (`Layer 1 Synthetic` — Conditional-Independence Breakdown, $N=1{,}000$, 3 tiers, 250 reps × $\rho_{\mathrm{inc}} \in \{0.0, 0.3, 0.6, 0.9\}$, $\delta=0.05$):**
  - Under positive incorporation correlation ($\rho_{\mathrm{inc}} \ge 0.6$), the classical conditional-independence Rogan–Gladen / Natarajan baseline (95% bootstrap CI) collapses to **`< 50.0%` coverage** with **`> 20.0%` false-winner certifications**.
  - `AlloyDom` PAC maintains **`>= 95.0%` coverage** across all $\rho_{\mathrm{inc}}$ levels.
- **Gate 3 (`Layer 2` — Real Double-Reference `WHO/IARC N=87` + Semi-Synthetic `HAM10000_Histo` & `Stanford DDI`):**
  - **3A (Real paired `WHO/IARC` $N=87$ with `Swede >= 5` and biopsy, zero synthetic noise):** At least **1 real pair** reverses winner between `Swede >= 5` and biopsy histology; `AlloyDom` achieves **`100.0%` containment** of the true biopsy difference $\Delta_L$ across all evaluated pairs with **`0` false certifications** of reversed pairs.
  - **3B (Semi-synthetic `HAM10000_Histo` $N=3{,}085$ & `Stanford DDI` $N=656$, correlated `consensus` noise $\epsilon_{\mathrm{FN}} \in \{2\%, 5\%, 10\%\}$, 200 reps):** `AlloyDom` PAC achieves **`>= 98.0%` oracle containment** across all cells while conditional-independence correction fails under correlated error.
- **Gate 4 (`Layer 3` — Multi-Cohort Real Audit: `HAM10000` $N=7{,}470$, `ISIC2018 NatMed` $N=1{,}150$, `PAD-UFES-20` $N=1{,}891$, `IARC` $N=150$, `BUET` $N=766$):**
  - Under realistic clinical tier budgets (`histo`: 0%; `follow_up`: $\epsilon_{\mathrm{FN}} \le 1.5\%$; `confocal`: $\epsilon_{\mathrm{FN}} \le 5\%$; `consensus`: $\epsilon_{\mathrm{FN}} \le 8\%$; `PAD-UFES clinical`: $\epsilon_{\mathrm{FN}} \le 5\%$; `BUET/IARC Swede`: calibrated from the paired `IARC N=87` audit), `AlloyDom` must be neither vacuous nor inert:
    - Certify **`>= 3` real clinical pairs** as *alloy-proof* (95% paired bootstrap CI of $\overline{\Delta}_L$ strictly `< 0`, or $\underline{\Delta}_L$ strictly `> 0`); and
    - Flag **`>= 2` naively significant pairs** ($p < 0.05$ on $R_i$) as *reversible / fragile* under those budgets.
