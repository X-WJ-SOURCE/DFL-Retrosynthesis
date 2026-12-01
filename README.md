# DF-CGES

**DF-CGES (Decision-Focused Claim-Gated Evidence Search)** is a verifier-constrained, budget-aware framework for selecting heterogeneous evidence according to expected downstream decision value, while compiling only claims permitted by the current evidence state.

## Public manuscript

- **HTML manuscript source:** [Open on GitHub](https://github.com/X-WJ-SOURCE/DF_CGES/blob/main/index.html)
- **Rendered HTML preview:** [Open rendered manuscript](https://htmlpreview.github.io/?https://raw.githubusercontent.com/X-WJ-SOURCE/DF_CGES/main/index.html)
- **PDF manuscript (older export; not updated with Table 1 provenance or validity warnings):** [Download the PDF](https://github.com/X-WJ-SOURCE/DF_CGES/raw/refs/heads/main/DF_CGES_initial_manuscript.pdf). Use the [latest Markdown](./DF_CGES_initial_manuscript.md#71-testbed-a-confirmatory-results) or HTML for the current source notes.
- **Editable source:** [Markdown source](./DF_CGES_initial_manuscript.md)
- **Artifact manifest:** [SHA-256 manifest](./DF_CGES_artifact_manifest.json)

GitHub Pages URL (requires enabling GitHub Pages for this repository):

> https://x-wj-source.github.io/DF_CGES/

The repository and rendered HTML preview above are already publicly accessible. The Pages workflow is included, but the first deployment cannot enable Pages automatically without a repository administration token.

## Table 1 numerical provenance

- [35/35 cell-level mappings](./DF_CGES_table1_provenance.json) link policy/metric keys and JSON Pointers to full-precision and five-decimal display values.
- [Complete historical 240-cell result JSON](./results/raw/g1_simulator/testbed_a_confirmatory_phase_grid.json), [generation script](./scripts/run_testbed_a_phase_grid.py), [simulator](./src/df_cges/simulator.py), [protocol](./.scifn/protocols/EXP-001-df-cges-g1-simulator.yaml), and [historical receipt](./.scifn/receipts/REC-004-df-cges-testbed-a-confirmatory.yaml) are included for inspection. The simulator uses only Python's standard library.
- This supplement checks existing artifacts; it does **not** independently rerun the experiment. The policy and oracle share the exact action-value function, so 100% first-action agreement is not independent validation. The first metric (0.00799 for budget-aware DVoE) is estimated excess total loss relative to optimal expected total loss, not absolute loss or tool cost. Historical greedy baselines stop on an unaffordable selected action instead of first filtering affordable actions; corrected comparisons are required. These synthetic factor scans and observation-noise replications are not chemical wet-lab experiments.

## Current research status

```text
G1 = CONDITIONAL_NO_GO

Testbed A: bounded confirmatory simulator evidence completed.
Testbed B: reproducible route-handoff infrastructure and calibration assets available;
target-bearing matched policy comparison remains pending.
```

The manuscript does **not** claim universal superiority, chemical synthesis success, wet-lab validity, or submission readiness. `NOT_FOUND` is not treated as negative evidence, and the hard verifier/claim compiler remains the authority for reportable claim level.

## Scope of this repository

This public repository contains the initial manuscript and a release manifest. The full internal research workspace, raw source snapshots, private audit paths, and non-redistributable assets are not included automatically. See `PUBLIC_RELEASE_README.md` before redistributing or extending the bundle.
