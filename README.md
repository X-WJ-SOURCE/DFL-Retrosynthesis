# Decision-Focused Learning for Computational Retrosynthesis

The current research direction is **purely computational decision-focused learning (DFL) for retrosynthesis**. DirectMultiStep (DMS) and Retro* are supporting reproduction and evaluation tracks; PDVN is an independent paper reproduction line. None is evidence that the DFL method already outperforms other approaches. The repository is **X-WJ-SOURCE/DFL-Retrosynthesis**; DF-CGES is a historical archive, not its current name.

## Recent research progress — evidence checked 2026-12-05

These three lines connect decision-focused research with reproducible search evaluation, but are **independent experiments**, not a pooled benchmark. Historical observations are dated; no process is assumed alive from a status file.

| Research line | Work done / evidence | Conclusion and limits | Next gate |
| --- | --- | --- | --- |
| **DFL stage1** | [Main-ledger recount and status](./dfl/research/current-status.md): 31 collect / 106 continuation-label / 16 B–C evaluation results; actual predict calls 1456 / 7449 / 1393. B and C each close stock for 3/8, using 695 / 698 calls. Two supervised baselines saved. | Implementation and bounded supervised validation exist. Derived ledgers repeat history and must not be added. DFL feedback training and held-out validation remain incomplete; no gain established. | Freeze matched configuration, verify decision-changing perturbations/nonzero paired rewards, then complete feedback training and independent evaluation. |
| **Retro*** | [190-target summary](./retrostar/runs/full-190-checkpoint/summary.json): Retro* 163 reported / 163 route-valid successes; zero-value 151 / 150. | **PARTIAL**: route anomalies recorded; better-route metric unavailable without expert probabilities. Not a matched DFL comparison. | Resolve route-integrity anomalies and missing metric inputs before claiming complete paper equivalence. |
| **PDVN paper reproduction (independent)** | [Research summary](./pdvn/research/reproduction-status.md), [sanitized audit](./pdvn/receipts/research-observation-20261205.json): smoke passed (SL and PDVN 1/5 each); latest saved training observation **6272 rollouts at 2026-12-03 17:10:54 +08:00**, with five timed batches through 5120. | **PARTIAL / not observed running**: original PID absent on 2026-12-05; no formal checkpoint or completion receipt. Baseline failed stock-closure validation at target_id 76 after 76 records (62 reported successes). Synthetic duplicate-molecule defect is confirmed, not its causality for this failure. | Establish interruption cause/recovery limits, finish formal training, strictly verify checkpoint and call accounting, and audit baseline routes before fixed-budget evaluation. |

PDVN refers to [Retrosynthetic Planning with Dual Value Networks (ICML 2023)](https://proceedings.mlr.press/v202/liu23as.html), not a claim of a newly published paper. Only our latest observed reproduction progress is presented. No PDVN official source, dataset, stock or weights are added by this update.

## Main track: DFL stage1

Publication evidence checked (2026-12-05):

- **Implemented:** single-molecule prediction accounting, atomic budget-limited expansion, short-rollout search, frontier value features, supervised fitting, and paired root-feedback interfaces.
- **Supervised baselines available:** the two checkpoints below and bounded validation ledgers. Model existence is not DFL training completion.
- **Not completed:** decision-focused feedback training, a full matched A–D comparison, full validation and independent held-out evaluation. No DFL gain over supervised learning or RL is established.

Research documents:

- [Stage1 research plan](./dfl/research/stage1-plan.md) — original design, with public path substitutions; a plan, not an execution receipt.
- [Public DFL status and evidence boundaries](./dfl/research/current-status.md) — DFL-only extract cross-checked against published code and records.
- [2026-11-17 early report](./dfl/research/stage1-snapshot-20261117.html) — explicitly historical; its “not trained” statements do not describe the later supervised checkpoints.

Existing materials:

- [Stage1 implementation](./dfl/dfl_stage1/): budget accounting, feedback, policy, search, value model, and bounded runner.
- [Target split and approval contract](./dfl/target_split_proposal.json) and [approved stage1 ledger](./dfl/approved-stage1-ledger.jsonl).
- Supervised checkpoints: [diagnostic seed124](./dfl/diag128-supervised-seed124.pt) and [multi-budget seed124](./dfl/multibudget124-supervised.pt).
- Validation scripts: [diagnostic](./dfl/diagnostic_validation.py) and [multi-budget](./dfl/multibudget_validation.py); recorded [diagnostic ledger](./dfl/diag128-validation-ledger.jsonl) and [multi-budget ledger](./dfl/multibudget124-validation-ledger.jsonl).
- [Stage1 tests](./dfl/tests/) and [AiZynthFinder configuration](./dfl/dependencies/aizynthfinder_config_mcts_n1.yml).

**Evidence boundary:** stage1 implementation, saved models, and validation records exist. They do not establish that DFL is superior to supervised learning or reinforcement learning (RL). The saved checkpoints above are supervised baselines, not proof of a completed decision-focused training result. Scripts reference separately managed local dependencies and assets; this repository is not a self-contained training bundle.

## Supporting track: DirectMultiStep (DMS)

- [Upstream source documentation](./directmultistep/source/README.md) and [local tools](./directmultistep/tools/).
- [Flash engineering completion summary](./directmultistep/preflight/flash10m-n1-index0-beam5-20261127-engineering-03/completion-summary.json) and [saved candidate scores](./directmultistep/preflight/flash10m-n1-index0-beam5-20261127-engineering-03/scores.json).
- [Offline replay audit](./directmultistep/receipts/20261128-flash-offline-replay-audit.json).

**Current status:** single-sample beam=5 CPU/CUDA checks produce the same candidate outputs, ordering, and reference-match scoring; complete token-level score differences have been reconstructed for all five candidates. This agreement does not imply identical floating-point scores: the zero-tolerance formal numerical gate remains `BLOCKED`. Paper architecture equivalence and checkpoint-to-publication identity remain unresolved; this is not a complete paper reproduction.

**Archived evidence boundary:** the linked Flash run is one n1 sample (index 0), CPU, conditioned on the true reference step count. Engineering inference passed; exact and permutation reference matching are both 0/1 through top-5. A stock-surviving candidate is not a reference success. Offline replay checks saved outputs without training or new generation. The linked CPU run/replay records do not themselves document the later CPU/CUDA and token-score reconstruction checks; no receipt for those later checks was found in this public clone. See the [architecture discrepancy](./directmultistep/receipts/20261125-architecture-discrepancy.json) and [publication/checkpoint mapping audit](./directmultistep/receipts/20261126-explorer-xl-publication-mapping-audit.json) for the unresolved identity boundary.

## Supporting track: Retro*

- [Upstream source documentation](./retrostar/source/README.md), [test protocol](./retrostar/receipts/test-protocol.json), and [evaluation code](./retrostar/evaluate_full.py).
- [190-target checkpoint summary](./retrostar/runs/full-190-checkpoint/summary.json), [Retro* evaluation](./retrostar/runs/full-190-checkpoint/retrostar/evaluation.json), and [Retro* zero-value evaluation](./retrostar/runs/full-190-checkpoint/retrostar0/evaluation.json).

**Status: `PARTIAL`. Evidence boundary:** these are computational reproduction records for 190 targets, not a DFL comparison or wet-lab validation. The summary distinguishes reported successes from route-valid successes (Retro*: 163/163; zero-value variant: 151 reported, 150 route-valid), records route-integrity anomalies, and leaves better-route counts unavailable because expert reaction probabilities are missing. It is not an exact reproduction of every paper metric.

## Historical archive: DF-CGES / 240-cell simulator

See the [archive guide](./archive/df-cges/README.md) for the moved historical documents and dated progress note. Simulator code and raw evidence remain in place.

The old manuscript and simulator results are retained for provenance, **not the current research headline or evidence for the DFL main track**.

- Historical manuscript: [Markdown](./archive/df-cges/DF_CGES_initial_manuscript.md), [HTML](./archive/df-cges/DF_CGES_initial_manuscript.html), and [PDF](./archive/df-cges/DF_CGES_initial_manuscript.pdf). The PDF is an older export without the later Table 1 provenance and validity warnings; use Markdown/HTML for those notes.
- [Artifact SHA-256 manifest](./archive/df-cges/DF_CGES_artifact_manifest.json), [35/35 Table 1 cell mappings](./archive/df-cges/DF_CGES_table1_provenance.json), and [original 240-cell result JSON](./results/raw/g1_simulator/testbed_a_confirmatory_phase_grid.json).
- [Generation script](./scripts/run_testbed_a_phase_grid.py), [simulator](./src/df_cges/simulator.py), [protocol](./.scifn/protocols/EXP-001-df-cges-g1-simulator.yaml), and [historical receipt](./.scifn/receipts/REC-004-df-cges-testbed-a-confirmatory.yaml).

Historical validity warnings remain applicable: policy and oracle share the same action-value computation, so 100% first-action agreement is not independent validation. The first Table 1 metric is estimated excess total loss, not absolute loss or tool cost. Greedy baselines stop on an unaffordable selected action rather than first filtering affordable actions; corrected comparisons are needed. Together, the shared action values and greedy budget-handling flaw mean the old simulator results do not support DFL effectiveness or superiority. The 240 cells and observation-noise replications are synthetic, not chemical wet-lab experiments. The historical gate remains `G1 = CONDITIONAL_NO_GO`; target-bearing Testbed B matched policy comparisons remain pending.

## Navigation and release boundaries

- [Plain HTML navigation](./index.html)
- [Public release scope and redistribution constraints](./PUBLIC_RELEASE_README.md)

No claim is made about wet-lab synthesis, yield, chemical safety, universal superiority, or submission readiness. This navigation update does not run or authorize training, inference, experiments, or downloads. Source snapshots, datasets, stocks, model weights, and derived assets retain their own licensing and redistribution constraints.
