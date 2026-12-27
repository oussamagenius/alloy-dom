# AlloyDom CLI Guide (`alloy-dom-audit`)

Installing `alloy-dom` registers the console command `alloy-dom-audit` (also runnable via `python -m alloy_dom.cli`).

## Subcommands

### 1. `demo` — Zero-download end-to-end showcase

Generates a patient-clustered 5-model synthetic alloyed cohort and writes JSON summaries, forest plot, 2D breakdown frontier, certified Hasse DAG, and a self-contained HTML5 report.

```bash
alloy-dom-audit demo --out-dir alloy_dom_demo_output --n 800 --seed 42 --n-boot 200
```

### 2. `pair` — Multi-rule paired dominance audit

```bash
alloy-dom-audit pair \
  --input cohort.csv \
  --score-a model_a \
  --score-b model_b \
  --tier-col tier \
  --obs-col r_obs \
  --cluster-col patient_id \
  --rules all \
  --rates-json '{"histo":[0,0],"follow_up":[0.04,0.02],"consensus":[0.10,0.06]}' \
  --weights-json '{"histo":[0,0],"follow_up":[0.4,0.2],"consensus":[1.0,0.6]}' \
  --delta 0.05 \
  --n-boot 400 \
  --out-json pair_audit.json \
  --out-plot pair_forest.png \
  --out-html pair_report.html
```

To propagate **Clopper–Pearson double-reference audit counts** instead of fixed rates, use `--audit-json`:

```bash
--audit-json '{"histo":[0,0],"swede_only":[[0,20],[19,67]]}'
```

### 3. `tournament` — Zero-multiplicity $K$-model tournament

```bash
alloy-dom-audit tournament \
  --input cohort.csv \
  --score-cols ensemble_ai,cnn_backbone,vit_backbone,clinical_score,baseline_linear \
  --tier-col tier \
  --obs-col r_obs \
  --cluster-col patient_id \
  --rule brier \
  --rates-json '{"histo":[0,0],"follow_up":[0.04,0.02],"consensus":[0.10,0.06]}' \
  --out-json tournament.json \
  --out-csv tournament_pairs.csv \
  --out-dag-plot hasse_dag.png \
  --out-html tournament_report.html
```

### 4. Legacy Flat Mode (backward compatible)

Original flat invocations without a subcommand remain fully supported:

```bash
alloy-dom-audit --input cohort.csv --score-a p_a --score-b p_b \
  --tier-col tier --obs-col r_obs --rule brier \
  --rates-json '{"histo":[0,0],"consensus":[0.05,0]}'
```
