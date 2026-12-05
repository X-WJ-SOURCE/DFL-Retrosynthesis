# Public release scope — computational DFL and retrosynthesis

The public entry points now prioritize **purely computational decision-focused learning (DFL) for retrosynthesis**, with DirectMultiStep (DMS) and Retro* as supporting reproduction tracks. The historical DF-CGES manuscript and 240-cell simulator remain an audit archive, not the current headline or a completed DFL result.

## Entry points and included materials

- [README](./README.md) — research direction, artifact navigation, and evidence boundaries.
- [HTML homepage](./index.html) — static, text-only navigation; not the manuscript body.
- [DFL research plan](./dfl/research/stage1-plan.md), [public DFL status](./dfl/research/current-status.md), and [2026-11-17 early report](./dfl/research/stage1-snapshot-20261117.html). The plan is not a completion receipt; the report is an explicitly dated historical snapshot with portable source links, not the current training state. Only public, evidence-backed DFL content is extracted from local status notes; unrelated project content and private paths are excluded.
- [DFL stage1 implementation](./dfl/dfl_stage1/), [supervised diagnostic checkpoint](./dfl/diag128-supervised-seed124.pt), [supervised multi-budget checkpoint](./dfl/multibudget124-supervised.pt), [diagnostic validation ledger](./dfl/diag128-validation-ledger.jsonl), and [multi-budget validation ledger](./dfl/multibudget124-validation-ledger.jsonl).
- [DMS source documentation](./directmultistep/source/README.md), [single-sample Flash engineering summary](./directmultistep/preflight/flash10m-n1-index0-beam5-20261127-engineering-03/completion-summary.json), and [offline replay audit](./directmultistep/receipts/20261128-flash-offline-replay-audit.json).
- [Retro* source documentation](./retrostar/source/README.md) and [190-target evaluation summary](./retrostar/runs/full-190-checkpoint/summary.json).
- [PDVN independent reproduction summary](./pdvn/research/reproduction-status.md) and [self-authored sanitized observation audit](./pdvn/receipts/research-observation-20261205.json), checked 2026-12-05. These are the only PDVN additions: no official source, datasets, stock, weights, full logs, private paths or credentials. Frozen upstream commit and public paper links identify provenance, not redistribution permission.

The entry points now center a three-line progress table (DFL / Retro* / independent PDVN), covering work done, evidence, limits and next gates. DFL's primary ledger was recounted offline: 31 collection, 106 continuation-label and 16 B/C results; predict calls 1456 / 7449 / 1393. Derived ledgers overlap history and are not additive. PDVN's latest saved observation is 6272 rollouts at 2026-12-03 17:10:54 +08:00; five timed batches through 5120, not full training. The original training PID was absent on 2026-12-05; no formal checkpoint or completion receipt was found. Baseline failed at target_id 76 after 76 records (62 reported successes). Generic duplicate-molecule indexing is synthetically reproduced, but not established as that failure's cause. No complete PDVN reproduction or performance improvement is claimed.

The existing code asset manifest retains its historical file scope; its dated `documentation_sync_20261205` supplement lists these additions and their hashes without rewriting historical experiment assets. PDVN is independent of the DFL and Retro* experiments; none of their training counts, successes or budgets are pooled.

DFL stage1 implementation, supervised models, and bounded validation records exist. DFL feedback training, full matched A–D comparison, full validation and independent held-out evaluation are not completed. There is no evidence here establishing superiority over supervised learning or RL; the linked checkpoints are supervised baselines, not completed decision-focused training evidence. This update adds no third-party source, data, weights, credentials or large experiment assets; existing supporting reproduction materials remain unchanged.

DMS single-sample beam=5 CPU/CUDA checks have the same candidate outputs, ordering, and reference-match scoring, with complete token-level score differences reconstructed for all five candidates. Output agreement is not floating-point identity: the zero-tolerance formal numerical gate remains `BLOCKED`. Paper architecture equivalence and checkpoint-to-publication identity remain unresolved, so this is not a complete paper reproduction. The linked Flash CPU run and offline replay are archived engineering evidence, not receipts for the later CPU/CUDA and token-score checks; those later receipts were not found in this public clone. See the [architecture discrepancy](./directmultistep/receipts/20261125-architecture-discrepancy.json) and [publication/checkpoint mapping audit](./directmultistep/receipts/20261126-explorer-xl-publication-mapping-audit.json).

Retro* status is `PARTIAL`: records cover 190 computational targets. Retro* has 163 reported and route-valid successes; the zero-value variant has 151 reported but 150 route-valid successes, with route-integrity anomalies recorded. Better-route counts are unavailable because expert reaction probabilities are missing; not every paper metric is exactly reproduced. These records are not a DFL comparison or wet-lab validation.

## Historical archive

[Archive guide](./archive/df-cges/README.md) also indexes the dated 2026-11-28 progress note (historical, not current status). Simulator code, protocol, receipts and results remain in place.

- [Markdown manuscript](./archive/df-cges/DF_CGES_initial_manuscript.md) and [static HTML manuscript](./archive/df-cges/DF_CGES_initial_manuscript.html) retain the historical paper body.
- [PDF manuscript](./archive/df-cges/DF_CGES_initial_manuscript.pdf) is an older export without the later Table 1 provenance and validity warnings; consult Markdown/HTML for those notes.
- [Historical artifact manifest](./archive/df-cges/DF_CGES_artifact_manifest.json), [35/35 cell-level provenance](./archive/df-cges/DF_CGES_table1_provenance.json), and [240-cell result JSON](./results/raw/g1_simulator/testbed_a_confirmatory_phase_grid.json) support inspection of the old results.

The manifest describes historical artifacts, not a new integrity manifest for these revised entry points. The old gate remains `G1 = CONDITIONAL_NO_GO`, and Testbed B target-bearing matched policy comparisons remain pending. Shared policy/oracle action values make 100% agreement a consistency check rather than independent validation. Greedy stops on an unaffordable selected action rather than first filtering affordable actions, so corrected comparisons are required. Together these flaws mean the old simulator results do not support DFL effectiveness or superiority. The first Table 1 metric is estimated excess total loss, not absolute loss or tool cost. None of these synthetic results is chemical wet-lab evidence.

## Licensing and redistribution constraints

Public visibility is **not** a blanket grant to redistribute every dependency or asset. The full internal research workspace, separately managed datasets, source snapshots, stocks, model weights, private audit paths, and non-redistributable assets are not automatically included or authorized for redistribution. Referenced absolute paths are provenance, not portable download locations or promises that those assets are bundled.

Before publishing, mirroring, or extending this bundle:

1. Review source-data licensing and redistribution rights for datasets, stocks, patent/source material, model weights, and derived assets separately.
2. Retain upstream notices and review the [DMS license](./directmultistep/source/LICENSE), [Retro* license](./retrostar/source/LICENSE), and [vendored rdchiral license](./retrostar/source/retro_star/packages/rdchiral/LICENSE). Inclusion does not replace their terms or grant rights to external assets.
3. Review local absolute paths and private audit references; replace paths only where appropriate in a separately authorized release, not by altering historical evidence silently.
4. Recheck bibliography, venue metadata, evidence limitations, and explicit non-claims before submission or wider distribution.

The homepage is a static navigation page and can be hosted as such; hosting does not resolve licensing, establish scientific validity, or imply submission readiness. No universal superiority, chemical synthesis success, yield, or safety claim is authorized. Updating or reading these entry points does not run or authorize training, inference, downloads, or new experiments.
