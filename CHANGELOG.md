# Changelog

All notable changes to `alloy-dom` are documented in this file.

## [1.0.0] - 2026-12-27

### Added
- Defensive input validation and strict RFC 8259 JSON sanitization (`alloy_dom.validation`).
- High-level `AlloyAuditor` facade, `PairAuditResult`, `TournamentAuditResult`, and convenience functions `audit_pair` / `audit_tournament` (`alloy_dom.auditor`).
- Bundled zero-download synthetic generators (`make_incorporation_bias_cohort`, `make_multimodel_alloy_cohort`) in `alloy_dom.datasets`.
- Headless-safe Matplotlib plotting (`plot_dominance_forest`, `plot_2d_breakdown_frontier`, `plot_tournament_hasse`) in `alloy_dom.plotting`.
- Single-file HTML5 audit report builder (`render_html_audit_report`) with embedded base64 figures and zero external CDN links in `alloy_dom.reporting`.
- Multi-subcommand CLI (`alloy-dom-audit pair`, `tournament`, `demo`) with full backward compatibility for legacy flat flags.
- Three standalone runnable examples (`examples/`), user documentation (`docs/`), `LICENSE` & `Licence.txt` (MIT), `CITATION.cff`, and 12-job multi-OS GitHub Actions CI (`ubuntu`, `windows`, `macos` × Python `3.10–3.13`).
- Expanded test suite to 59 automated `pytest` checks (including 25/25 SHA-256 manifest verification).

### Changed
- Removed hardcoded local data path from `alloy_dom.data_loader` in favor of portable `ALLOY_DOM_DATA_DIR`.
- Harmonized theorem/proposition docstrings across modules with `THEORY_PROOFS.md` and added `incorporation_bias_formula` alias.

## [0.1.0] - 2026-12-26

### Added
- Core exact $O(n\log n)$ Savage linearization engine, coupled $(\mathrm{Se}_t, \mathrm{Sp}_t)$ sweep, scalar/2D breakdown frontiers, and HiGHS MILP verification oracle (`exact_savage.py`).
- Finite-sample Clopper–Pearson PAC budgets, patient-cluster Bernstein/Hoeffding bounds, Imbens–Manski population CIs, Rogan–Gladen baseline, and incorporation-bias formula (`pac_inference.py`).
- Strict partial order checker, Hasse reduction, and multi-model tournament runner (`tournament.py`).
- Full experimental validation campaign (`scripts/run_full_campaign.py`) with SHA-256 manifest.
