# Decision-Focused Learning for Computational Retrosynthesis

The current research direction is **purely computational decision-focused learning (DFL) for retrosynthesis**. DirectMultiStep (DMS) and Retro* are supporting reproduction and evaluation tracks, not evidence that the DFL method already outperforms other approaches. The repository name retains the historical DF-CGES project identity.

## Main track: DFL stage1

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

**Evidence boundary:** the Flash run is one n1 sample (index 0), beam=5, CPU, conditioned on the true reference step count. Engineering inference passed, but the formal numerical gate remains `BLOCKED`; exact and permutation reference matching are both 0/1 through top-5. A stock-surviving candidate is not a reference success. Offline replay checks saved outputs without training or new generation; it does not establish publication-equivalent reproduction or checkpoint-to-publication identity.

## Supporting track: Retro*

- [Upstream source documentation](./retrostar/source/README.md), [test protocol](./retrostar/receipts/test-protocol.json), and [evaluation code](./retrostar/evaluate_full.py).
- [190-target checkpoint summary](./retrostar/runs/full-190-checkpoint/summary.json), [Retro* evaluation](./retrostar/runs/full-190-checkpoint/retrostar/evaluation.json), and [Retro* zero-value evaluation](./retrostar/runs/full-190-checkpoint/retrostar0/evaluation.json).

**Evidence boundary:** these are computational reproduction records for 190 targets, not a DFL comparison or wet-lab validation. The summary distinguishes reported successes from route-valid successes (Retro*: 163/163; zero-value variant: 151 reported, 150 route-valid), records route-integrity anomalies, and leaves better-route counts unavailable because expert reaction probabilities are missing. It is not an exact reproduction of every paper metric.

## Historical archive: DF-CGES / 240-cell simulator

The old manuscript and simulator results are retained for provenance, **not the current research headline or evidence for the DFL main track**.

- Historical manuscript: [Markdown](./DF_CGES_initial_manuscript.md), [HTML](./DF_CGES_initial_manuscript.html), and [PDF](./DF_CGES_initial_manuscript.pdf). The PDF is an older export without the later Table 1 provenance and validity warnings; use Markdown/HTML for those notes.
- [Artifact SHA-256 manifest](./DF_CGES_artifact_manifest.json), [35/35 Table 1 cell mappings](./DF_CGES_table1_provenance.json), and [original 240-cell result JSON](./results/raw/g1_simulator/testbed_a_confirmatory_phase_grid.json).
- [Generation script](./scripts/run_testbed_a_phase_grid.py), [simulator](./src/df_cges/simulator.py), [protocol](./.scifn/protocols/EXP-001-df-cges-g1-simulator.yaml), and [historical receipt](./.scifn/receipts/REC-004-df-cges-testbed-a-confirmatory.yaml).

Historical validity warnings remain applicable: policy and oracle share the same action-value computation, so 100% first-action agreement is not independent validation. The first Table 1 metric is estimated excess total loss, not absolute loss or tool cost. Greedy baselines stop on an unaffordable selected action rather than first filtering affordable actions; corrected comparisons are needed. The 240 cells and observation-noise replications are synthetic, not chemical wet-lab experiments. The historical gate remains `G1 = CONDITIONAL_NO_GO`; target-bearing Testbed B matched policy comparisons remain pending.

## Navigation and release boundaries

- [Plain HTML navigation](./index.html)
- [Public release scope and redistribution constraints](./PUBLIC_RELEASE_README.md)

No claim is made about wet-lab synthesis, yield, chemical safety, universal superiority, or submission readiness. This navigation update does not run or authorize training, inference, experiments, or downloads. Source snapshots, datasets, stocks, model weights, and derived assets retain their own licensing and redistribution constraints.
