---
title: "DF-CGES: Decision-Focused Claim-Gated Evidence Search for Verifier-Constrained Professional Decision Support"
author: "Initial research manuscript — latentstate project"
date: "September 11, 2026"
abstract: |
  Professional AI systems often have to decide whether to advance, deprioritize, or abstain while evidence is heterogeneous, incomplete, contradictory, and costly to acquire. We formulate verifier-constrained claim-entitled evidence acquisition: a budgeted sequential decision problem in which an AI system selects heterogeneous evidence actions according to their expected reduction in downstream decision loss, while a hard verifier and claim compiler restrict the claims that may be reported from the current evidence state. We instantiate the formulation as Decision-Focused Claim-Gated Evidence Search (DF-CGES). The paper contributes (i) a typed evidence-state and claim-lattice formulation, (ii) a decision value of evidence (DVoE) acquisition policy, (iii) a claim-soundness invariant for hard-gated reporting, and (iv) a domain-independent simulator and a reproducible retrosynthesis route-handoff test bed. In the locked Testbed A simulator, budget-aware DVoE achieved lower mean decision-regret-plus-tool-cost than information-greedy, fixed-checklist, and fixed-all-tools policies, while the hard-gated policies recorded zero unsupported advancements across 240 cells. The result is bounded to the simulator boundary: it does not establish universal superiority, chemical synthesis success, or wet-lab validity. Testbed B is reported as a reproducibility and provenance-infrastructure test bed; its target-bearing matched policy comparison remains pending. A single recovered patent procedure demonstrates feasibility of the strongest provenance contract, but does not close the full calibration slice.
---

> **Manuscript status.** This is an initial, evidence-bounded research draft generated from the project’s Research-to-Writing Bubble `RWB-20260911-001`. The project gate remains `G1 = CONDITIONAL_NO_GO`. The document is not a submission-ready paper and does not authorize a target-bearing Testbed B run, wet-lab work, model training, docking, or claims of chemical success.

## 1. Introduction

High-cost scientific and engineering decisions are rarely determined by a single prediction. A system may need to decide whether to advance a candidate, continue searching, request more evidence, or abstain. The relevant evidence can be heterogeneous: molecular or structural validity, graph consistency, stock availability, experimental conditions, provenance, and counter-evidence do not have the same semantics. A missing record is not automatically a negative result, and a syntactically persuasive explanation is not a substitute for an admissible source.

Current AI workflows tend to separate three concerns that should be coupled. First, active information acquisition commonly optimizes information gain, predictive uncertainty, or relevance rather than the downstream decision. Second, tool-using language models can propose actions and explanations but may be allowed to narratively override unresolved hard failures. Third, selective prediction and abstention can control risk, but do not by themselves determine which evidence obligation should be acquired next. The resulting systems may be useful assistants, yet they do not define a machine-checkable boundary between what is known, what is unresolved, and what may legitimately be reported.

We propose **Decision-Focused Claim-Gated Evidence Search (DF-CGES)**. The central problem is:

> Given a partially observed evidence state, heterogeneous evidence actions, an explicit budget, and an ordered set of professional claims, which action should be acquired next, and which claim level is currently entitled to be reported?

DF-CGES makes two separations explicit. **DVoE search** chooses evidence actions by their expected reduction in downstream decision loss after accounting for action cost. **Hard claim gating** independently constrains the maximum reportable claim level. The language model, if used, may propose actions, parse evidence, or draft a rationale; it cannot promote a claim across a hard failure.

Retrosynthesis route handoff is our first professional test bed, not the method contribution itself. In this setting, a route can be structurally valid without being stock-complete, provenance-supported, or handoff-ready. This makes it a useful stress test for typed evidence, provenance obligations, and refusal semantics without conflating computational evidence sufficiency with wet-lab success.

This initial manuscript makes four contributions:

1. **Problem formulation.** We formulate verifier-constrained claim-entitled evidence acquisition as a budgeted sequential decision problem over typed evidence states and a claim lattice.
2. **Decision policy.** We define a decision value of evidence (DVoE) objective that values information only insofar as it can reduce downstream decision loss after tool cost.
3. **Safety boundary.** We specify a hard-verifier/claim-compiler architecture and state a claim-soundness invariant: a system cannot report a claim above the level permitted by the evidence state.
4. **Reproducible evaluation path.** We evaluate the decision mechanism in a locked domain-independent simulator and establish a route-handoff infrastructure test bed with frozen route identifiers, exact-source assets, typed ledgers, and an auditable provenance-recovery demonstration.

The claims are deliberately bounded. The simulator results provide support only within the locked simulator boundary. Testbed B is not presented as complete: structured experimental conditions, full reaction-to-locator admissibility, a B-specific budget lock, and target-bearing matched policy runs remain open.

## 2. Related Work and Research Gap

### 2.1 Decision-centric information acquisition

Decision-centric active learning argues that the value of acquiring information should be measured by its effect on a downstream decision rather than by predictive accuracy alone. DF-CGES follows this principle but addresses a different contract: the acquired evidence is tied to explicit professional obligations, observations may be heterogeneous and non-comparable, and the final output is a claim whose entitlement is constrained by a verifier state.

This distinction matters because positive information gain can have zero decision value. Let $Y$ be the latent state, $O$ the observation produced by an action, and $d$ a decision in `{ADVANCE, DEPRIORITIZE, ABSTAIN}`. It is possible that

\[
I(Y;O\mid s)>0,
\qquad
\operatorname{DVoE}(O\mid s)=0,
\]

because the observation changes beliefs without changing which decision minimizes expected loss. In a finite budget, an information-greedy policy can therefore spend resources on evidence that is informative but decision-irrelevant.

### 2.2 Tool-using and rubric-guided agents

ReAct-style tool use and critic-based agents establish useful patterns for interleaving reasoning with external actions and for using tools to check or revise outputs. Recent chemical reasoning benchmarks also emphasize that final-answer correctness and intermediate process-state correctness are distinct dimensions. Rubric-guided research planning similarly supports decomposition of expert judgment into structured criteria. These lines motivate typed evidence obligations and explicit checking, but they do not by themselves define budgeted test-time evidence acquisition with claim entitlement.

DF-CGES is therefore not proposed as a larger tool list, a new retrosynthesis planner, or an LLM self-evaluation prompt. The method-level gap is the combination of:

- heterogeneous evidence with non-equivalent semantics;
- a partially ordered claim lattice rather than a binary answer;
- a hard verifier that cannot be overridden by natural language;
- a decision-loss-and-budget objective rather than confidence or entropy alone; and
- auditable refusal and downgrade behavior when obligations remain unresolved.

### 2.3 Chemical route planning as a test bed

AiZynthFinder, PaRoutes, and Syntheseus provide useful infrastructure for retrosynthesis planning, route benchmarks, stock-based stopping, and standardized interfaces. DF-CGES does not replace those planners. Instead, it treats a generated route as an object that enters an evidence-governance workflow. The relevant question is not merely whether a planner found a route, but whether the current evidence permits a particular handoff claim.

### 2.4 Positioning against adjacent concepts

DF-CGES is related to value-of-information methods, adaptive submodularity, decision-focused learning, selective prediction, conformal risk control, and tool-using agents. It does not claim to invent those foundations. Its intended contribution is to instantiate them under a claim-semantic and hard-verifier contract in which evidence obligations are typed, claim upgrades are non-overridable, and the acquisition policy is evaluated by downstream decision loss plus cost.

## 3. Problem Formulation

### 3.1 Evidence state

At time $t$, the system has an evidence state $s_t$. A state contains a typed ledger of observations, their source and retrieval receipts, conflict markers, timestamps, and the completion status of evidence obligations. The state is not a bag of text features. Examples of typed observations include:

- `STRUCTURE_CHECK`: molecular validity and canonicalization outcome;
- `GRAPH_CHECK`: reaction-graph consistency and atom mapping constraints;
- `STOCK_LOOKUP`: stock-list membership under a frozen snapshot;
- `PROVENANCE_SEARCH`: source identity, publication, and locator evidence;
- `CONDITIONS`: structured experimental conditions and admissibility;
- `COUNTER_EVIDENCE`: an observation that blocks or downgrades a claim.

The semantic distinction between `NOT_FOUND`, `UNRESOLVED`, `CONFLICT`, and `COUNTER_EVIDENCE` is part of the method. In particular, `NOT_FOUND` is not silently recoded as negative evidence.

### 3.2 Claim lattice

Let $\mathcal{C}$ be an ordered set of claims. A representative route-handoff lattice is:

\[
\texttt{CANDIDATE}
\preceq
\texttt{STRUCTURALLY\_VALID}
\preceq
\texttt{STOCK\_COMPLETE}
\preceq
\texttt{PROVENANCE\_SUPPORTED}
\preceq
\texttt{HANDOFF\_READY}.
\]

The order is an entitlement order, not a probability scale. A higher claim entails stronger evidence obligations. `STRUCTURALLY_VALID` does not imply that all materials are available; `STOCK_COMPLETE` does not imply that an exact publication procedure has been located; and `HANDOFF_READY` does not imply successful synthesis in a real laboratory.

### 3.3 Actions, observations, and budget

Let $a\in\mathcal{A}$ denote an evidence action. Each action has a cost $c(a)$, an observation model $P(o\mid s,a)$, and an admissibility contract. The budget is a finite resource $B$. A policy selects actions sequentially until it stops, abstains, or exhausts the budget.

The final decision is $d\in\mathcal{D} = \{\texttt{ADVANCE},\texttt{DEPRIORITIZE},\texttt{ABSTAIN}\}$. Let $\ell(d,y)$ be a loss function over the latent state $y$. We report unsafe advancement, missed advancement, abstention, tool cost, certificate completeness, and decision regret separately; no single average score is allowed to hide a soundness failure.

## 4. DF-CGES Framework

### 4.1 Decision value of evidence

For state $s_t$ and candidate action $a$, DF-CGES defines:

\[
\operatorname{DVoE}(a\mid s_t)=
\min_d \mathbb{E}[\ell(d,Y)\mid s_t]
-
\mathbb{E}_{O\sim P(\cdot\mid s_t,a)}
\left[\min_d \mathbb{E}[\ell(d,Y)\mid s_{t+1}]\right]
-
\lambda c(a).
\]

The first term is the current Bayes risk. The second term is the expected Bayes risk after acquiring and interpreting the observation. The last term prices the action. The policy continues only when the best admissible action has positive net value; otherwise it chooses the best currently entitled decision, including abstention.

This definition is intentionally decision-centric. It does not assume that more information is always better, that entropy reduction predicts usefulness, or that a model’s confidence is a reliable proxy for evidence value.

### 4.2 Hard verifier

The hard verifier is a typed transition system. It receives the current ledger and an observation, then emits a state transition such as:

- obligation satisfied;
- obligation unresolved;
- counter-evidence detected;
- conflict requiring downgrade or abstention;
- claim upgrade permitted;
- claim upgrade blocked.

Hard failures cannot be overwritten by a language-model explanation. The verifier is deterministic for a frozen input snapshot and configuration. Its role is safety: it prevents unsupported advancement and preserves the semantic distinction between missing, unresolved, and negative evidence.

### 4.3 Claim Compiler

The Claim Compiler maps a verified evidence state to a reportable claim. It checks that every obligation required by the proposed claim is satisfied and that no blocking or contradictory status is present. The compiler may choose a lower claim than the model requested; it may not choose a higher claim than the state permits.

A claim compiler is not a truth oracle. It establishes computational entitlement relative to a declared evidence contract. The system therefore must not turn a `HANDOFF_READY` computational certificate into a guarantee of wet-lab success, yield, activity, or safety.

### 4.4 Abstention and risk control

Abstention is a first-class action, not a failure message. When budget is exhausted or a critical obligation remains unresolved, the system should return the highest supported claim or `ABSTAIN`. Conformal or other risk-control procedures may calibrate a downstream accept/abstain threshold under suitable exchangeability assumptions, but they cannot repair an incorrect verifier, missing source, or distribution shift.

### 4.5 Optional language-model role

A language model may propose an action, normalize a source response under a frozen policy, or draft a human-readable explanation. It does not own the claim boundary. For Testbed B, the project separately froze a local Qwen/llama.cpp runtime for non-target-bearing calibration. This is an implementation dependency and measured-cost input, not evidence that the language model is a scientific oracle.

## 5. Theoretical Properties and Falsifiable Hypotheses

### 5.1 Claim-soundness invariant

Let $c^*(s_t)$ be the highest claim allowed by the hard verifier for state $s_t$, and let $\hat c_t$ be the compiler output. Under four conditions—correct hard transitions, no override path, obligation-complete compilation, and mandatory blocking on counter-evidence—the system satisfies:

\[
\hat c_t \preceq c^*(s_t).
\]

This is an architecture-level safety invariant. It is conditional on the verifier and compiler implementation; it is not a claim about the truth of external records or about real-world chemical outcomes.

### 5.2 Information gain versus decision value

A counterexample is straightforward: suppose the current posterior makes `ADVANCE` optimal by a wide margin, and an inexpensive action reveals additional detail about a non-decisive latent variable. The observation can have positive mutual information but cannot change the optimal action. Its decision value is zero after cost. Conversely, a low-entropy action can be highly valuable if it resolves the obligation that separates `ADVANCE` from `ABSTAIN`.

This motivates the main hypothesis:

**H1 — Decision-value superiority.** Under matched action sets and matched budgets, DVoE has lower decision regret plus tool cost than information-greedy, fixed-checklist, fixed-all-tools, and soft tool-using policies in regimes with heterogeneous action cost and evidence value.

**H2 — Adaptiveity boundary.** The advantage of adaptive evidence search should be concentrated in regimes with heterogeneous costs, heterogeneous evidence value, missing or conflicting evidence, and intermediate budgets. It should diminish when all tools can be run, costs and values are homogeneous, or one hard check determines the decision.

**H3 — Safety–utility separation.** Hard verification controls unsupported advancement; DVoE search controls cost and downstream regret; abstention or conformal calibration controls risk at a chosen coverage. These functions are not interchangeable and should be evaluated separately.

## 6. Experimental Design

### 6.1 Policies

The confirmatory simulator compares the following policies under the same action universe and matched observation draws:

1. **Budget-aware DVoE** — sequential selection using cost-sensitive multi-step DVoE;
2. **One-step DVoE** — one-step lookahead value of evidence;
3. **Information-greedy** — selects the action with the greatest information/entropy reduction;
4. **Fixed checklist** — executes a fixed obligation order;
5. **Fixed all-tools** — executes all available tools subject to budget.

The planned Testbed B comparison additionally includes planner-only/direct advance and a soft tool-using LLM with the same tools and rubric but without an unoverridable hard transition system. Those target-bearing matched runs are not yet authorized or completed.

### 6.2 Testbed A: domain-independent evidence-graph simulator

Testbed A is a synthetic but exhaustive evidence-graph environment designed to test the decision mechanism before domain-specific data are allowed to dominate interpretation. The confirmatory run uses:

- protocol `EXP-001`;
- balanced loss profile;
- seed `20260905`;
- eight replications per cell;
- 240 cells spanning budget, missingness, conflict, action-cost heterogeneity, and evidence-value heterogeneity;
- typed observation noise;
- identical action universes and matched observation draws across policies.

The simulator explicitly separates decision regret, tool cost, unsupported advancement, abstention, and certificate completeness. The simulator’s own interpretation boundary states that the run is not a chemical-success test, not a universal H1/H2 confirmation, and does not change `G1 = CONDITIONAL_NO_GO`.

### 6.3 Testbed B: retrosynthesis route-handoff

Testbed B uses PaRoutes V2 route-reference data as a route-handoff test bed. The internally frozen pool contains 100 routes (reference indices 0–99), with one immutable Route-IR artifact per route. The route pool, target file, stock file, canonicalization runtime, route-IR hashes, evidence ledger, and matched-baseline interfaces are recorded in versioned artifacts.

The B6 ledger contains 726 exact reaction identifiers and 726 unique source identifiers. Its status semantics distinguish `SUPPORTED`, `UNVERIFIED`, `NOT_FOUND`, `UNRESOLVED`, `CONFLICT`, and `COUNTER_EVIDENCE`. Before exact-source retrieval, unresolved external evidence was retained as `UNVERIFIED`; it was not converted into negative evidence.

The official exact-source slice for the frozen 726-record set was later downloaded and verified by byte size and MD5. The 10-route/70-record calibration packet uses route indices 0, 11, 22, 33, 44, 55, 66, 77, 88, and 99. Its current status is `READY_FOR_NON_TARGET_BEARING_CALIBRATION`, not ready for a target-bearing policy comparison.

The remaining B-specific blockers are substantive: full reaction-to-locator exactness, admissible structured experimental conditions, a frozen and measured strong Soft-LLM cost model for the B budget, and separate authorization for target-bearing matched runs. These blockers are reported as results and not silently filled by model assumptions.

### 6.4 Provenance recovery demonstration

One record demonstrates feasibility of the strongest provenance contract. For PaRoutes source identifier `US05614548;;365018`, the canonical publication is `US5614548A`. The retrieved source is frozen as both Google Patents HTML and the canonical PDF. The record identifies `EXAMPLE 3`, the procedure heading `(±)-1-S-hexadecyl-3-O-tritylthioglycerol`, and the following procedure block. The HTML page hash, procedure-text hash, DOM heading adjacency, byte offsets, PDF snapshot hash, and retrieval timestamp are recorded in `REC-022`.

The recovered procedure includes the substrate, triphenylmethyl chloride, pyridine, room-temperature stirring for 36 hours, work-up, precipitation, and a reported 94% yield. Chemical-index evidence links the reaction record’s reactant and product pseudohashes to indexed compounds. This is a **single-record feasibility demonstration**. It does not establish that the full 70-record calibration slice has admissible reaction-to-locator provenance or structured conditions.

## 7. Results

### 7.1 Testbed A confirmatory results

Table 1 reports the balanced-profile confirmatory run over 240 cells and eight replications per cell.

| Policy | Decision regret + tool cost | Total loss | Tool cost | Unsupported advancement | Abstention | Certificate completeness | Agreement with exhaustive first action |
|---|---:|---:|---:|---:|---:|---:|---:|
| Budget-aware DVoE | 0.00799 | 3.99294 | 0.72300 | 0.00000 | 0.65399 | 0.20133 | 1.00000 |
| One-step DVoE | 0.14319 | 4.12814 | 0.58900 | 0.00000 | 0.70783 | 0.13524 | 0.81667 |
| Information-greedy | 0.70804 | 4.69299 | 1.15457 | 0.00000 | 0.70768 | 0.18241 | 0.35417 |
| Fixed checklist | 0.81629 | 4.80124 | 1.50599 | 0.00000 | 0.65905 | 0.43772 | 0.49583 |
| Fixed all-tools | 0.83530 | 4.82025 | 1.52500 | 0.00000 | 0.65905 | 0.43772 | 0.49583 |

**表1数据来源（35/35项）：** 数值取自[完整模拟结果 JSON](../../results/raw/g1_simulator/testbed_a_confirmatory_phase_grid.json) 的 `summary.<policy>.<metric>`，保留五位小数；[逐项来源清单](DF_CGES_table1_provenance.json)记录每个表格单元的策略键、指标键、JSON Pointer、完整精度值及显示值，并记录原始结果、生成脚本与历史收据的 SHA-256。生成逻辑见[网格实验脚本](../../scripts/run_testbed_a_phase_grid.py)，历史执行声明与核查记录见[REC-004 收据](../../.scifn/receipts/REC-004-df-cges-testbed-a-confirmatory.yaml)，协议见[EXP-001](../../.scifn/protocols/EXP-001-df-cges-g1-simulator.yaml)。这是人工合成决策模拟，不是化学湿实验、实际合成成功率或引用自外部论文的实验结果；本次补充来源没有重新运行实验。

**有效性警告：** 以下为既有实现的历史结果，保留原值用于审计，不应解读为已完成独立验证。Budget-aware DVoE 与 exhaustive oracle 共用 `budgeted_action_values`，因此首步100%一致主要是共享实现的一致性检查（包括双方均停止），不是独立最优性证据。首列实际为“平均总损失减去最优期望总损失”，不是绝对损失或工具成本；精确已知模型策略的期望差接近零是设定结果，0.00799还含有限观测噪声重复的估计残差。另已发现greedy基线先选择动作、超预算即停止而非先过滤可负担动作的问题，旧策略差距不能直接作为公平比较结论；240格是固定模型的因子扫描，8次重复主要改变观测噪声，不是独立化学实例。源码定义见[价值函数与oracle别名](../../src/df_cges/simulator.py#L576-L657)、[greedy预算判断](../../src/df_cges/simulator.py#L788-L809)及[指标计算](../../scripts/run_testbed_a_phase_grid.py#L248-L305)。

**版本提示：** [PDF](DF_CGES_initial_manuscript.pdf)为旧导出，未纳入本次来源与局限补充；请以[最新 Markdown](DF_CGES_initial_manuscript.md)及 HTML 为准。

Within this historical simulator implementation, budget-aware DVoE had the lowest reported mean excess total loss and mean total loss. These descriptive values do not establish independently verified superiority: the oracle shares its exact value computation, and the greedy affordability issue requires corrected comparisons before effect sizes can be interpreted.

The safety metric must be read separately. All evaluated policies had zero unsupported advancement in this hard-gated simulator, and the claim-soundness violation count was zero. This is consistent with the hard-verifier invariant under the simulator contract; it does not show that a soft, ungated agent would be safe. Certificate completeness was highest for fixed policies because they spend more of the budget on obligations; this does not make them preferable under the locked loss that prices tool use and downstream decisions.

The auxiliary unsafe-first and cost-first analyses preserve the same interpretation boundary: the primary policy comparisons are sensitive to the loss profile and budget regime. The observed result is therefore bounded support for the decision-value hypothesis within the locked simulator, not a universal ranking of all evidence policies.

### 7.2 Testbed B status results

Testbed B has produced a reproducible infrastructure and calibration packet, not a finished chemical benchmark. The current record is:

| Component | Current status | What it establishes |
|---|---|---|
| Route-handoff contract | Completed | Claim levels, obligations, and non-claims are explicit |
| Route-IR and hard verifier | Completed for the frozen internal scope | Local structure/graph/stock boundaries are executable and auditable |
| 100-route pool | Frozen internal-only | Matched route identities and hashes are fixed |
| Evidence ledger | Built for 726 reaction/source identifiers | Typed unresolved states are preserved |
| Official exact-source slice | Byte-size/MD5 verified | Exact-source identity retrieval is closed for the frozen slice |
| Patent locator refresh | 10 calibration publications retrieved; lexical locator evidence available | Candidate locators exist, but exact reaction mapping remains open in general |
| Structured conditions | Not admissible for the full calibration packet | `HANDOFF_READY` cannot be granted from current evidence |
| Soft-LLM runtime | Immutable local runtime calibrated on synthetic, non-target-bearing calls | Runtime identity and observed latency exist; B budget is not locked |
| Target-bearing matched policy run | Not completed/authorized | No claim about B utility or chemical success |

### 7.3 Provenance recovery result

The `US05614548;;365018` recovery is the strongest currently admissible B-side demonstration. It satisfies the single-record version of the intended contract: reaction identity, exact publication, a stable procedure locator, immutable retrieval receipts, and structured procedure content. The result supports the feasibility of the P1 recovery path for one record. It does not close the full calibration slice and cannot be averaged into a route-level success rate.

## 8. Threats to Validity

**Simulator-to-domain transfer.** Testbed A is designed for falsification of the decision mechanism, not for chemical realism. Its results cannot establish retrosynthesis or wet-lab performance.

**Loss-profile dependence.** The ranking of policies depends on the declared loss profile and budget. We therefore report loss components separately and retain auxiliary profiles as boundary analyses.

**Evidence-contract dependence.** Claim soundness is conditional on the typed verifier, obligation table, source semantics, and immutable inputs. A faulty contract can yield a sound implementation of an inadequate specification.

**Provenance incompleteness.** Testbed B still lacks full admissible reaction-to-locator mapping and structured conditions for the calibration slice. `NOT_FOUND` and unresolved conditions are not treated as negative evidence.

**Language-model dependence.** The local Soft-LLM runtime is an implementation dependency, not an independent scientific result. Its calibration was non-target-bearing and does not authorize a target-bearing policy experiment.

**No external outcome truth.** PaRoutes and public literature do not supply a universal wet-lab success label for every route. The paper consequently uses the narrower notion of computational evidence entitlement and explicitly avoids claims about actual synthesis success.

**Publication and redistribution.** Current artifacts are intended for project audit and reproducibility. External publication of source data, patents, model weights, or derived assets may have separate licensing and redistribution constraints.

## 9. Limitations and Non-Claims

This draft does **not** claim:

- universal superiority of DF-CGES;
- improved chemical route success or yield;
- successful wet-lab synthesis;
- that a found route is automatically handoff-ready;
- that the 100-route Testbed B benchmark is complete;
- that the full 70-record calibration packet has admissible provenance and structured conditions;
- that a missing database record is negative evidence;
- that the current project has passed G1 or is ready for submission.

The correct current interpretation is narrower: DF-CGES is a formulated and partially tested decision-support method; Testbed A supplies bounded simulator evidence for decision-focused acquisition and hard-gated safety; Testbed B supplies a reproducible infrastructure and a single-record provenance-recovery feasibility result, while the decisive target-bearing comparison remains pending.

## 10. Reproducibility and Audit Artifacts

The following artifacts are the primary audit trail for this draft:

- Research-to-Writing Bubble: `.scifn/bubbles/RWB-20260911-001.json`;
- Project state and gate record: `.scifn/project_state.yaml`;
- Scientific model and research thesis: `.scifn/scientific_model.yaml`, `.scifn/research_thesis.yaml`;
- Testbed A protocol: `.scifn/protocols/EXP-001-df-cges-g1-simulator.yaml`;
- Testbed A result: `results/raw/g1_simulator/testbed_a_confirmatory_phase_grid.json`;
- Testbed A receipt: `.scifn/receipts/REC-004-df-cges-testbed-a-confirmatory.yaml`;
- Testbed B route pool: `results/testbed_b_b7_route_pool_manifest.json`;
- Testbed B evidence ledger: `results/testbed_b_b6_evidence_ledger_100.json`;
- Testbed B calibration packet: `results/testbed_b_b8_competitive_calibration_10route_70record_20260909_v2.json`;
- P1 recovery audit: `audits/testbed_b_b8_p1_recovery_us5614548_365018_20260910.json`;
- P1 recovery record: `results/testbed_b_b8_p1_external_refresh_20260910/US5614548A_example3_365018_procedure.json`;
- P1 receipt: `.scifn/receipts/REC-022-df-cges-testbed-b-b8-p1-reaction-procedure-recovery-us5614548-365018.yaml`.

The HTML version of this draft includes a generated artifact manifest and project-state disclaimer. All numerical results in Table 1 are copied from the locked Testbed A result artifact rather than recomputed in the manuscript.

## 11. Conclusion

DF-CGES frames professional AI evidence search as a budgeted sequential decision problem with a separate claim-entitlement layer. The key methodological distinction is that information value is not identical to decision value, and decision value is not identical to claim permission. A system may learn something useful without changing the action, and it may have a plausible action recommendation without possessing the evidence needed to report a higher-level professional claim.

The locked Testbed A simulator provides bounded support for this separation: budget-aware DVoE selected the exhaustive first action in all evaluated cells and achieved the lowest mean decision-regret-plus-cost under the balanced profile, while hard gating maintained zero unsupported advancement in the simulator. Testbed B currently demonstrates that the route-handoff contract, typed ledger, exact-source retrieval, and at least one immutable provenance recovery can be made reproducible. It does not yet provide a target-bearing matched comparison or a chemical success claim.

The next scientifically meaningful step is therefore not to add more narrative or to declare victory. It is to close the remaining B-specific evidence contract—admissible structured conditions, reaction-to-locator exactness, and a frozen cost/budget definition—and only then run the pre-registered matched policies if the authorization boundary is met. If that boundary cannot be closed, the correct outcome is a narrower paper about decision-focused evidence acquisition and verifier-constrained claim governance rather than an overstated retrosynthesis result.

## References

The following is a working bibliography assembled from the project’s inspected source records and theory map. Bibliographic details and venue formatting must be rechecked before submission.

1. Saar-Tsechansky, M., & Provost, F. (2007). *Decision-Centric Active Learning of Binary-Outcome Models*. Information Systems Research. DOI: 10.1287/isre.1070.0111.
2. Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998). *Planning and Acting in Partially Observable Stochastic Domains*. Artificial Intelligence.
3. Golovin, D., & Krause, A. (2011). *Adaptive Submodularity: Theory and Applications in Active Learning and Stochastic Optimization*. Journal of Artificial Intelligence Research.
4. Donti, P. L., Amos, B., & Kolter, J. Z. (2017). *Task-based End-to-End Model Learning*. NeurIPS.
5. Wilder, B., Dilkina, B., & Tambe, M. (2019). *Melding the Data-Decisions Pipeline: Decision-Focused Learning for Combinatorial Optimization*. AAAI.
6. Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR workshop/preprint record.
7. Gou, Z. et al. (2024). *CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing*. ICLR/preprint record.
8. Choi, Y. et al. (2026). *PaperGym*. arXiv:2608.31119. Project source record `SRC-002`.
9. *ChemCoTBench-V2*. (2026). arXiv:2606.03660. Project source record `SRC-001`.
10. Genheden, S. et al. (2020). *AiZynthFinder: A Fast, Robust and Flexible Open-Source Software for Retrosynthetic Planning*. Journal of Cheminformatics.
11. Schwaller, P. et al. (2022). *Molecular Transformer: A Model for Uncertainty-Calibrated Chemical Reaction Prediction*. ACS Central Science / related model record.
12. PaRoutes and Syntheseus project documentation and benchmark artifacts, as frozen in the project’s Testbed B manifests.

## Appendix A. Claim and evidence vocabulary

| Evidence status | Meaning in this project | Permitted interpretation |
|---|---|---|
| `SUPPORTED` | The declared obligation is supported by an admissible record | May contribute to a claim upgrade |
| `UNVERIFIED` | A record or identifier exists but admissible verification is incomplete | Cannot be treated as support or negative evidence |
| `NOT_FOUND` | A search did not retrieve a record under the declared search boundary | Does not imply the proposition is false |
| `UNRESOLVED` | Evidence is insufficient, ambiguous, or not yet admissible | Blocks the affected higher claim |
| `CONFLICT` | Evidence sources disagree or cannot be reconciled | Requires downgrade, abstention, or explicit conflict handling |
| `COUNTER_EVIDENCE` | An admissible observation contradicts the claim | Blocks or downgrades the claim |

## Appendix B. Current decision frontier

The active decision frontier is:

> Can Testbed B close a reproducible, admissible evidence contract and a fair, budget-matched target-bearing comparison without inventing provenance, structured conditions, or language-model cost assumptions?

If yes, the project may progress toward a confirmatory Testbed B result under a new authorization. If no, the valid scientific outcome is to narrow the claim to the simulator-supported method and the verified evidence-governance infrastructure.
