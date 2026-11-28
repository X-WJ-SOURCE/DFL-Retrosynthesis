"""V1-only run contract. Importing this module does not load models or search."""
import hashlib
import json
import math
from pathlib import Path
import os
import random
import sys
from contextlib import contextmanager

from .budget import PredictionBudget


V1 = Path("D:/LatentState-assets/paroutes-v1" if os.name == "nt" else
          "/mnt/d/LatentState-assets/paroutes-v1")
SOURCE = V1 / "src/aizynthfinder-3.3.0"
VENV = V1 / ".venv-paroutes-v1"
CONFIG = V1 / "publication/aizynthfinder_config_mcts_n1.yml"
STOCK = V1 / "publication/aizynth_n1_stock.txt"
MODEL = V1 / "data/uspto_rxn_n1_keras_model.hdf5"
TEMPLATES = V1 / "data/uspto_rxn_n1_unique_templates.hdf5"
TARGETS = V1 / "data/n1-targets.txt"
TARGETS_SHA256 = "c0d1b48379e1ceb1129fba4bf3773f73f27bdb22bb4d468417e6e404d3210c15"
DIAGNOSTIC_ORIGINAL_LEDGER_SHA256 = "c8b4f999490f31d59ef9b20e2bf26084cdd2de9dfa37babb4b459b37d32c17bf"
DIAGNOSTIC_ORIGINAL_LEDGER = V1.parent / "dfl-stage1/approved-stage1-ledger.jsonl"
DIAGNOSTIC_TRIAL_ID = "eval:diag128:0"
DIAGNOSTIC_LEDGER_NAME = "diag128-validation-ledger.jsonl"
MULTIBUDGET_TRIAL_ID = "eval:multibudget124:0"
MULTIBUDGET_LEDGER_NAME = "multibudget124-validation-ledger.jsonl"
ASSET_SHA256 = {
    SOURCE / "aizynthfinder/search/mcts/search.py": "d06ede332d9e5c0ddbe16fbafb78dbe75bd805a1d47ec458b7e2a13821905efb",
    SOURCE / "aizynthfinder/search/mcts/node.py": "12ee326577b8d8d492466d1c327a54560dd1c389e7b6a269849fae8dec4ea9cd",
    SOURCE / "aizynthfinder/search/mcts/state.py": "eb4ed9e4363fc2a193624a783bac649127cfdf4dff53b7f187a124fa1ce9c2ed",
    SOURCE / "aizynthfinder/context/policy/expansion_strategies.py": "c6dc5de72cb4ecb70e9c09f5a14a3026ce54a9c4c4a4949d612c31fc027618d2",
    V1 / "src/aizynthfinder-3.3.0.tar.gz": "2c2cd0d48281407f660e87adae7be1e8d847f9d996d5def594e95426bca7bbb7",
    CONFIG: "fb08c3d72808f5a95d3c8eb0a729044b04f982b442670d5506eed1157fb4aefd",
    STOCK: "ef976ab372df99988f1bd5c8ebab5880eda39b73894ceb529fba41fa59d983d9",
    MODEL: "dd8b5a9c872571198b3d35e2f12a37aefde8aeee4e37b7f59a63a42314f6ce21",
    TEMPLATES: "26458acae634d9a0f230557f131ae8ff3ef7a5006b34f01fda8ebbc615b90bfc",
    TARGETS: TARGETS_SHA256,
}


def verify_assets():
    """Fail closed before any model load if the frozen V1 inputs drift."""
    for path, expected in ASSET_SHA256.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError("Frozen V1 asset changed: " + str(path))
    return {str(path): expected for path, expected in ASSET_SHA256.items()}


def validate_target_split(split, source=TARGETS, expected_sha256=TARGETS_SHA256):
    """Check a predeclared train/validation/test split without collecting labels."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    contents = source.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != expected_sha256:
        raise ValueError("Frozen target source changed")
    if not isinstance(split, dict) or set(split) != {"train", "validation", "test"} or any(
            not isinstance(group, (tuple, list)) or not group for group in split.values()):
        raise ValueError("Nonempty train/validation/test targets required")
    source_targets = set(contents.decode("utf-8").splitlines())
    seen = {}
    fingerprints = []
    generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    for group, targets in split.items():
        for target in targets:
            if not isinstance(target, str) or target not in source_targets:
                raise ValueError("Target outside frozen V1 source")
            molecule = Chem.MolFromSmiles(target)
            if molecule is None:
                raise ValueError("Invalid target SMILES")
            canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
            if canonical in seen:
                raise ValueError("Canonical target duplicated across split")
            seen[canonical] = group
            fingerprints.append((group, canonical, generator.GetFingerprint(molecule)))
    # A conservative threshold: disclose cross-group analogues rather than silently leak them.
    near = []
    for index, (group, canonical, fingerprint) in enumerate(fingerprints):
        for other_group, other, other_fp in fingerprints[:index]:
            if group != other_group and DataStructs.TanimotoSimilarity(fingerprint, other_fp) >= 0.8:
                near.append((other_group, other, group, canonical))
    if near:
        raise ValueError("Near-duplicate targets cross split: " + repr(near[:5]))
    return {"source_sha256": digest, "sizes": {key: len(value) for key, value in split.items()},
            "canonical_targets": len(seen), "near_duplicate_threshold": 0.8}


def propose_target_split(counts=(120, 40, 40), source=TARGETS,
                         expected_sha256=TARGETS_SHA256):
    """Deterministically propose disjoint V1 targets; no search or model calls."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    contents = source.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected_sha256:
        raise ValueError("Frozen target source changed")
    if (not isinstance(counts, (tuple, list)) or len(counts) != 3 or
            any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in counts)):
        raise ValueError("Three positive split sizes required")
    lines = contents.decode("utf-8").splitlines()
    ranked = sorted(enumerate(lines), key=lambda pair: (
        hashlib.sha256(("dfl-stage1-v1-split:2026-11-17:" + pair[1]).encode()).digest(), pair[0]))
    selected = []
    canonical_seen = set()
    generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    for index, smiles in ranked:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
        if canonical in canonical_seen:
            continue
        fingerprint = generator.GetFingerprint(molecule)
        if any(DataStructs.TanimotoSimilarity(fingerprint, existing) >= 0.8
               for _, _, existing in selected):
            continue
        selected.append((index, smiles, fingerprint))
        canonical_seen.add(canonical)
        if len(selected) == sum(counts):
            break
    if len(selected) != sum(counts):
        raise ValueError("Insufficient distinct targets after similarity filtering")
    a, b, _ = counts
    split = {"train": [smiles for _, smiles, _ in selected[:a]],
             "validation": [smiles for _, smiles, _ in selected[a:a + b]],
             "test": [smiles for _, smiles, _ in selected[a + b:]]}
    audit = validate_target_split(split, source, expected_sha256)
    audit["source_line_indices_zero_based"] = [index for index, _, _ in selected]
    return split, audit


def validate_approval(budget, target_count, seeds, total_call_limit, targets):
    """Require explicit experiment limits; never infer them from V1 defaults."""
    for name, value in (("budget", budget), ("target_count", target_count),
                        ("total_call_limit", total_call_limit)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(name + " requires explicit positive approval")
    if not isinstance(seeds, (tuple, list)) or not seeds or any(
            isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds require explicit integer approval")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")
    if not isinstance(targets, (tuple, list)) or len(targets) != target_count or any(
            not isinstance(target, str) or not target.strip() for target in targets):
        raise ValueError("target list must match approved target_count")
    if len(set(targets)) != len(targets):
        raise ValueError("targets must be distinct")
    if total_call_limit < budget * target_count * len(seeds):
        raise ValueError("total_call_limit cannot reserve all root budgets")


def configure_v1(budget):
    """Construct independent V1 configuration; do not modify upstream objects/files."""
    from aizynthfinder.context.config import Configuration
    from .policy import BudgetedTemplateStrategy

    config = Configuration.from_dict({
        "properties": {"iteration_limit": 500, "time_limit": 3600,
                       "max_transforms": 10,
                       "post_processing": {"all_routes": True}},
        "stock": {"files": {"stock": str(STOCK)}},
    })
    policy = BudgetedTemplateStrategy("uspto", config, budget,
                                      source=str(MODEL), templatefile=str(TEMPLATES))
    config.expansion_policy.load(policy)
    config.expansion_policy.select("uspto")
    config.stock.select("stock")
    return config


def _require_v1_source():
    for name, loaded in sys.modules.items():
        if name != "aizynthfinder" and not name.startswith("aizynthfinder."):
            continue
        location = getattr(loaded, "__file__", None)
        if location is None:
            raise RuntimeError("Already imported a different AiZynthFinder source")
        try:
            Path(location).resolve().relative_to(SOURCE.resolve())
        except ValueError as exc:
            raise RuntimeError("Already imported a different AiZynthFinder source") from exc
    source = str(SOURCE)
    sys.path[:] = [source] + [entry for entry in sys.path if entry != source]


def _require_v1_runtime():
    if os.name != "posix" or Path(sys.prefix).resolve() != VENV.resolve():
        raise RuntimeError("Only the isolated PaRoutes V1 Python environment may run roots")
    _require_v1_source()


def _run_one(target, seed, budget_limit, mode, horizon=1, evaluator=None,
             max_iterations=500, time_limit_seconds=3600, collect_frontiers=False):
    """One fresh root, called only by the aggregate-budget session."""
    _require_v1_runtime()
    import numpy as np
    from aizynthfinder.chem import Molecule
    from .search import BudgetedSearchTree

    random.seed(seed)
    np.random.seed(seed)
    budget = PredictionBudget(budget_limit)
    config = configure_v1(budget)
    root = Molecule(smiles=target)
    config.stock.reset_exclusion_list()
    if config.exclude_target_from_stock and root in config.stock:
        config.stock.exclude(root)
    protocol = {
        "properties": config.properties,
        "post_processing": vars(config.post_processing),
        "policy": "uspto", "stock": "stock",
        "stock_excludes_target": config.exclude_target_from_stock,
        "max_iterations": max_iterations,
        "time_limit_seconds": time_limit_seconds,
        "stop_on_first": True,
        "mode": mode,
        "horizon": horizon,
        "budget_limit": budget_limit,
        "collect_frontiers": collect_frontiers,
    }
    protocol_sha256 = hashlib.sha256(json.dumps(
        protocol, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    tree = BudgetedSearchTree(config, budget, target, mode, horizon, evaluator)
    tree.collect_frontiers = collect_frontiers
    receipt = tree.run(max_iterations, time_limit_seconds=time_limit_seconds)
    if collect_frontiers:
        receipt["frontiers"] = tree.frontiers
    receipt.update(target=target, seed=seed, asset_sha256={str(k): v for k, v in ASSET_SHA256.items()},
                   protocol=protocol, protocol_sha256=protocol_sha256,
                   max_iterations=max_iterations, stock_excludes_target=config.exclude_target_from_stock,
                   expansion_calls=tree.profiling["expansion_calls"],
                   reactants_generations=tree.profiling["reactants_generations"])
    return receipt


def _run_continuation(target, seed, budget_limit, snapshot, snapshot_sha256,
                      max_iterations=500, time_limit_seconds=3600):
    """Independent stock-closure label from an immutable collected training frontier."""
    _require_v1_runtime()
    import numpy as np
    from aizynthfinder.chem import Molecule
    from .search import BudgetedSearchTree

    random.seed(seed)
    np.random.seed(seed)
    budget = PredictionBudget(budget_limit)
    config = configure_v1(budget)
    root = Molecule(smiles=target)
    config.stock.reset_exclusion_list()
    if config.exclude_target_from_stock and root in config.stock:
        config.stock.exclude(root)
    tree = BudgetedSearchTree.from_frontier(config, budget, snapshot, mode="B", horizon=1)
    protocol = {"kind": "independent_frontier_continuation", "policy": "uspto", "stock": "stock",
                "stock_excludes_target": config.exclude_target_from_stock,
                "properties": config.properties, "post_processing": vars(config.post_processing),
                "mode": "B", "horizon": 1, "budget_limit": budget_limit,
                "max_iterations": max_iterations, "time_limit_seconds": time_limit_seconds,
                "stop_on_first": True, "snapshot_sha256": snapshot_sha256}
    receipt = tree.run(max_iterations, time_limit_seconds=time_limit_seconds)
    receipt.update(target=target, seed=seed, snapshot_sha256=snapshot_sha256,
                   asset_sha256={str(k): v for k, v in ASSET_SHA256.items()},
                   protocol=protocol, protocol_sha256=hashlib.sha256(json.dumps(
                       protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                   expansion_calls=tree.profiling["expansion_calls"],
                   reactants_generations=tree.profiling["reactants_generations"])
    return receipt


@contextmanager
def _locked_ledger(path):
    """Serialize the full reserve/run/receipt transaction across processes."""
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _append_event(path, event):
    payload = (json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with path.open("ab") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _validate_receipt_counts(receipt, budget):
    calls = receipt["prediction_calls"]
    if "budget_limit" in receipt and receipt["budget_limit"] != budget:
        raise ValueError("Root receipt budget_limit mismatch")
    if "remaining_budget" in receipt and (
            isinstance(receipt["remaining_budget"], bool) or
            not isinstance(receipt["remaining_budget"], int) or
            receipt["remaining_budget"] != budget - calls):
        raise ValueError("Root receipt remaining_budget mismatch")
    if "first_solution_calls" in receipt:
        first = receipt["first_solution_calls"]
        if receipt["solved"]:
            if isinstance(first, bool) or not isinstance(first, int) or not 0 <= first <= calls:
                raise ValueError("Root receipt first_solution_calls mismatch")
        elif first is not None:
            raise ValueError("Root receipt first_solution_calls mismatch")


def compare_paired_roots(receipts, targets, seeds, c_trial_id="baseline", d_trial_id="baseline"):
    """Compare C/D on identical roots and frozen search settings, censoring timeouts."""
    expected = {(target, seed) for target in targets for seed in seeds}
    if len(expected) != len(targets) * len(seeds) or not expected:
        raise ValueError("targets and seeds must be nonempty and distinct")
    selected = {}
    for receipt in receipts:
        mode = receipt.get("mode")
        if mode not in ("C", "D") or receipt.get("trial_id") != (c_trial_id if mode == "C" else d_trial_id):
            continue
        key = (receipt.get("target"), receipt.get("seed"))
        if key not in expected or (key, mode) in selected:
            raise ValueError("unexpected or duplicated comparison root")
        selected[key, mode] = receipt
    if len(selected) != 2 * len(expected):
        raise ValueError("comparison requires both C and D receipts for every target and seed")
    pairs = []
    reference_protocol = None
    reference_assets = None
    for target in targets:
        for seed in seeds:
            c, d = (selected[(target, seed), mode] for mode in ("C", "D"))
            c_protocol, d_protocol = c.get("protocol"), d.get("protocol")
            if not isinstance(c_protocol, dict) or not isinstance(d_protocol, dict) or c_protocol.get("mode") != "C" or d_protocol.get("mode") != "D" or {k: v for k, v in c_protocol.items() if k != "mode"} != {k: v for k, v in d_protocol.items() if k != "mode"} or not c.get("asset_sha256") or c.get("asset_sha256") != d.get("asset_sha256"):
                raise ValueError("paired roots have different assets or search protocols")
            common_protocol = {k: v for k, v in c_protocol.items() if k != "mode"}
            if reference_protocol is None:
                reference_protocol, reference_assets = common_protocol, c["asset_sha256"]
            elif common_protocol != reference_protocol or c["asset_sha256"] != reference_assets:
                raise ValueError("comparison roots have different assets or search protocols")
            for arm in (c, d):
                calls = arm.get("prediction_calls")
                first = arm.get("first_solution_calls")
                if (not isinstance(arm.get("solved"), bool) or isinstance(calls, bool) or
                        not isinstance(calls, int) or not 0 <= calls <= c_protocol.get("budget_limit", -1) or
                        (arm["solved"] and (isinstance(first, bool) or not isinstance(first, int) or not 0 <= first <= calls)) or
                        (not arm["solved"] and first is not None)):
                    raise ValueError("invalid paired root outcome or call count")
            censored = any(arm.get("stop_reason") in ("time_limit", "error") for arm in (c, d))
            pairs.append({"target": target, "seed": seed,
                          "censored": censored,
                          "success_difference": None if censored else int(d["solved"]) - int(c["solved"]),
                          "C": {"solved": c["solved"], "prediction_calls": c["prediction_calls"],
                                "first_solution_calls": c["first_solution_calls"], "stop_reason": c.get("stop_reason")},
                          "D": {"solved": d["solved"], "prediction_calls": d["prediction_calls"],
                                "first_solution_calls": d["first_solution_calls"], "stop_reason": d.get("stop_reason")}})
    usable = [pair for pair in pairs if not pair["censored"]]
    return {"pairs": pairs, "usable_pairs": len(usable), "censored_pairs": len(pairs) - len(usable),
            "paired_success_difference": (sum(pair["success_difference"] for pair in usable) / len(usable)
                                          if usable else None),
            "prediction_calls": {mode: sum(pair[mode]["prediction_calls"] for pair in pairs)
                                 for mode in ("C", "D")}}


def _validate_run_options(horizon, max_iterations, time_limit_seconds):
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError("max_iterations must be a nonnegative integer")
    if time_limit_seconds is not None and (
            isinstance(time_limit_seconds, bool) or
            not isinstance(time_limit_seconds, (int, float)) or
            not math.isfinite(time_limit_seconds) or time_limit_seconds < 0):
        raise ValueError("time_limit_seconds must be finite and nonnegative")


def _approved_stage_split(contract_path):
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    resources = contract["resource_proposal_requires_separate_protocol_confirmation"]
    if (contract["status"] != "APPROVED_TARGETS_AND_STAGE_CALL_CAPS_2026-11-17" or
            contract["source_sha256"] != TARGETS_SHA256 or
            resources["single_root_prediction_cap"] != 128 or
            resources["aggregate_prediction_call_cap"] != 240000 or
            resources["seeds"] != [0, 1] or
            resources["stage_caps_worst_case"]["train_frontier_collection"]["calls"] != 61440 or
            resources["stage_caps_worst_case"]["train_continuation_labels"]["calls"] != 30720 or
            resources["stage_caps_worst_case"]["paired_dfl_feedback"]["calls"] != 32768 or
            resources["stage_caps_worst_case"]["validation_and_test_ABCD"]["calls"] != 81920 or
            resources["stage_caps_worst_case"]["unallocated_reserve"]["calls"] != 33152 or
            contract["split_sizes"] != {"train": 120, "validation": 40, "test": 40}):
        raise ValueError("Approved collection contract differs")
    split, audit = propose_target_split()
    indices = audit.pop("source_line_indices_zero_based")
    if (indices != contract["train_indices"] + contract["validation_indices"] + contract["test_indices"] or
            hashlib.sha256(json.dumps(split, sort_keys=True, separators=(",", ":")).encode()).hexdigest() !=
            contract["split_sha256_json_sort_keys_compact"]):
        raise ValueError("Approved target split differs")
    approval = {"budget": 128, "target_count": 200, "seeds": [0, 1],
                "total_call_limit": 240000,
                "targets": split["train"] + split["validation"] + split["test"]}
    return split, approval


def diagnostic_validation_targets(ledger_path):
    """Identify the eight previously paired validation targets from a frozen ledger."""
    split, approval = _approved_stage_split(V1.parent / "dfl-stage1/target_split_proposal.json")
    if hashlib.sha256(Path(ledger_path).read_bytes()).hexdigest() != DIAGNOSTIC_ORIGINAL_LEDGER_SHA256:
        raise RuntimeError("Original diagnostic source ledger changed")
    session = ApprovedSession(approval, ledger_path)
    if session.pending:
        raise RuntimeError("Original ledger has unresolved reservations")
    pairs = {}
    for receipt in session.receipts:
        if (receipt.get("trial_id") == "eval:0" and receipt.get("seed") == 0 and
                receipt.get("mode") in ("B", "C") and receipt.get("target") in split["validation"]):
            pairs.setdefault(receipt["target"], set()).add(receipt["mode"])
    if len(pairs) != 8 or any(modes != {"B", "C"} for modes in pairs.values()):
        raise RuntimeError("Expected exactly eight previously paired validation targets")
    return frozenset(pairs)


def prepare_diagnostic_ledger(ledger_path):
    """Create a new, fully inherited ledger without touching historical receipts."""
    destination = Path(ledger_path)
    if (destination.name != DIAGNOSTIC_LEDGER_NAME or
            destination.parent.resolve() != DIAGNOSTIC_ORIGINAL_LEDGER.parent.resolve()):
        raise ValueError("Diagnostic ledger path must be the dedicated D-drive sibling")
    diagnostic_validation_targets(DIAGNOSTIC_ORIGINAL_LEDGER)
    with _locked_ledger(DIAGNOSTIC_ORIGINAL_LEDGER):
        contents = DIAGNOSTIC_ORIGINAL_LEDGER.read_bytes()
        if hashlib.sha256(contents).hexdigest() != DIAGNOSTIC_ORIGINAL_LEDGER_SHA256:
            raise RuntimeError("Original diagnostic source ledger changed")
        with destination.open("xb") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
    return destination


def prepare_multibudget_ledger(ledger_path):
    """Inherit frozen historical reservations into an exclusive revalidation ledger."""
    destination = Path(ledger_path)
    if (destination.name != MULTIBUDGET_LEDGER_NAME or
            destination.parent.resolve() != DIAGNOSTIC_ORIGINAL_LEDGER.parent.resolve()):
        raise ValueError("Multibudget ledger must be the dedicated D-drive sibling")
    diagnostic_validation_targets(DIAGNOSTIC_ORIGINAL_LEDGER)
    with _locked_ledger(DIAGNOSTIC_ORIGINAL_LEDGER):
        contents = DIAGNOSTIC_ORIGINAL_LEDGER.read_bytes()
        if hashlib.sha256(contents).hexdigest() != DIAGNOSTIC_ORIGINAL_LEDGER_SHA256:
            raise RuntimeError("Original ledger changed")
        with destination.open("xb") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
    return destination


def _require_multibudget_inheritance(path):
    if path.resolve() != (DIAGNOSTIC_ORIGINAL_LEDGER.parent / MULTIBUDGET_LEDGER_NAME).resolve():
        raise ValueError("Multibudget trial requires dedicated ledger")
    if hashlib.sha256(DIAGNOSTIC_ORIGINAL_LEDGER.read_bytes()).hexdigest() != DIAGNOSTIC_ORIGINAL_LEDGER_SHA256:
        raise RuntimeError("Original ledger changed")
    with path.open("rb") as stream:
        prefix = stream.read(DIAGNOSTIC_ORIGINAL_LEDGER.stat().st_size)
    if hashlib.sha256(prefix).hexdigest() != DIAGNOSTIC_ORIGINAL_LEDGER_SHA256:
        raise RuntimeError("Multibudget ledger must inherit immutable original events")


def run_approved_collection_probe(contract_path, ledger_path, train_position=0, seed=0,
                                  collection_trial_id="collect:0"):
    """Run one approved training root, reserving its entire B=128 collection allowance."""
    split, approval = _approved_stage_split(contract_path)
    if (isinstance(train_position, bool) or not isinstance(train_position, int) or
            not 0 <= train_position < 120 or seed not in (0, 1)):
        raise ValueError("Collection root must belong to approved training split")
    return ApprovedSession(approval, ledger_path).run(
        split["train"][train_position], seed, "B", horizon=1,
        trial_id=collection_trial_id, collect_frontiers=True,
        stage_trial_prefix="collect:", stage_call_limit=61440)


def run_approved_continuation_probe(contract_path, ledger_path, train_position,
                                    collection_seed, frontier_index, seed, collection_trial_id="collect:0"):
    """Label one existing train frontier; no full-data generation or implicit batch."""
    split, approval = _approved_stage_split(contract_path)
    if (isinstance(train_position, bool) or not isinstance(train_position, int) or
            not 0 <= train_position < len(split["train"])):
        raise ValueError("Continuation target must belong to approved training split")
    return ApprovedSession(approval, ledger_path).run_continuation(
        split["train"][train_position], seed, collection_seed, frontier_index,
        collection_trial_id=collection_trial_id)


class ApprovedSession:
    """Durably reserve full root budgets before any prediction; never refund a crash."""
    def __init__(self, approval, ledger_path=None):
        if approval is None:
            raise PermissionError("Explicit approved experiment contract required")
        if ledger_path is None:
            raise ValueError("Explicit durable ledger path required")
        validate_approval(**approval)
        self.approval = {
            "budget": approval["budget"],
            "target_count": approval["target_count"],
            "seeds": tuple(approval["seeds"]),
            "total_call_limit": approval["total_call_limit"],
            "targets": tuple(approval["targets"]),
        }
        self.ledger_path = Path(ledger_path)
        if not self.ledger_path.parent.is_dir():
            raise ValueError("Ledger parent directory must already exist")
        self.faulted = False
        self.assets = verify_assets()
        with _locked_ledger(self.ledger_path):
            if not self.ledger_path.exists():
                _append_event(self.ledger_path, {"type": "contract", "approval": self.approval,
                                                 "assets": self.assets})
            self._reload()

    def _reload(self):
        events = []
        with self.ledger_path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    raise RuntimeError("Incomplete ledger event; manual audit required")
                events.append(json.loads(line))
        if not events or events[0] != {"type": "contract", "approval": {
                **self.approval, "seeds": list(self.approval["seeds"]),
                "targets": list(self.approval["targets"])}, "assets": self.assets}:
            raise RuntimeError("Ledger contract or frozen assets differ")
        self.used = 0
        self.reserved = 0
        self.receipts = []
        self.completed = set()
        pending = set()
        for event in events[1:]:
            if event.get("type") == "reserve_pair":
                keys = event.get("keys")
                if not isinstance(keys, list) or len(keys) != 2 or keys[0] == keys[1]:
                    raise RuntimeError("Invalid paired reservation")
                for member in keys:
                    pair_key = tuple(member)
                    if (len(pair_key) != 4 or pair_key[0] not in self.approval["targets"] or
                            pair_key[1] not in self.approval["seeds"] or pair_key[2] != "D" or
                            not isinstance(pair_key[3], str) or not pair_key[3].strip() or
                            pair_key in pending or pair_key in self.completed):
                        raise RuntimeError("Invalid paired reservation")
                    pending.add(pair_key)
                    self.reserved += self.approval["budget"]
                continue
            key = tuple(event.get("key", ()))
            if (len(key) != 4 or key[0] not in self.approval["targets"] or
                    key[1] not in self.approval["seeds"] or
                    key[2] not in ("A", "B", "C", "D") or
                    not isinstance(key[3], str) or not key[3].strip()):
                raise RuntimeError("Invalid ledger root key")
            if event.get("type") == "reserve" and key not in pending and key not in self.completed:
                pending.add(key)
                self.reserved += self.approval["budget"]
            elif event.get("type") == "result" and key in pending:
                receipt = event.get("receipt")
                calls = receipt.get("prediction_calls") if isinstance(receipt, dict) else None
                if isinstance(calls, bool) or not isinstance(calls, int) or not 0 <= calls <= self.approval["budget"]:
                    raise RuntimeError("Invalid ledger prediction-call receipt")
                if (not isinstance(receipt.get("solved"), bool) or
                        not isinstance(receipt.get("stop_reason"), str) or not receipt["stop_reason"] or
                        receipt.get("trial_id") != key[3] or
                        receipt.get("aggregate_prediction_calls") != self.used + calls or
                        receipt.get("aggregate_reserved_calls") != self.reserved or
                        receipt.get("aggregate_call_limit") != self.approval["total_call_limit"] or
                        any(field in receipt and receipt[field] != expected for field, expected in
                            (("target", key[0]), ("seed", key[1]), ("mode", key[2])))):
                    raise RuntimeError("Invalid ledger root receipt")
                try:
                    _validate_receipt_counts(receipt, self.approval["budget"])
                except ValueError as exc:
                    raise RuntimeError("Invalid ledger root receipt") from exc
                self.used += calls
                self.receipts.append(receipt)
                pending.remove(key)
                self.completed.add(key)
            else:
                raise RuntimeError("Invalid ledger event sequence")
        if self.reserved > self.approval["total_call_limit"]:
            raise RuntimeError("Ledger exceeds aggregate call allowance")
        self.pending = pending
        self.events = events

    def run(self, target, seed, mode, horizon=1, evaluator=None,
            max_iterations=500, time_limit_seconds=3600, trial_id="baseline",
            stage_call_limit=None, stage_trial_prefix=None, collect_frontiers=False):
        if self.faulted:
            raise RuntimeError("Session halted after an unaccounted root error")
        if target not in self.approval["targets"] or seed not in self.approval["seeds"]:
            raise ValueError("root is outside approved experiment contract")
        if not isinstance(mode, str) or mode not in ("A", "B", "C", "D"):
            raise ValueError("mode must be A, B, C or D")
        if not isinstance(trial_id, str) or not trial_id.strip():
            raise ValueError("trial_id must be a nonempty string")
        if trial_id.startswith("label:"):
            raise ValueError("continuation labels require run_continuation")
        if trial_id.startswith("dfl-"):
            raise ValueError("DFL feedback requires atomic run_pair reservation")
        _validate_run_options(horizon, max_iterations, time_limit_seconds)
        if not isinstance(collect_frontiers, bool) or (collect_frontiers and mode != "B"):
            raise ValueError("frontier collection requires mode B")
        if mode in ("C", "D") and not callable(evaluator):
            raise ValueError("C/D require a callable evaluator")
        if (stage_call_limit is None) != (stage_trial_prefix is None):
            raise ValueError("stage call limit and trial prefix must be supplied together")
        if stage_call_limit is not None and (
                isinstance(stage_call_limit, bool) or not isinstance(stage_call_limit, int) or
                stage_call_limit <= 0 or not isinstance(stage_trial_prefix, str) or
                not stage_trial_prefix.strip() or not trial_id.startswith(stage_trial_prefix)):
            raise ValueError("invalid stage allowance or trial prefix")
        if trial_id.startswith("collect:"):
            if (mode != "B" or not collect_frontiers or horizon != 1 or
                    max_iterations != 500 or time_limit_seconds != 3600 or
                    stage_call_limit != 61440 or stage_trial_prefix != "collect:"):
                raise ValueError("collection requires the frozen approved protocol")
            if target not in propose_target_split()[0]["train"]:
                raise ValueError("collection target must be in frozen training split")
        elif collect_frontiers or (stage_trial_prefix is not None and stage_trial_prefix.startswith("collect:")):
            raise ValueError("frontier collection requires the approved trial id")
        approved_stage1 = self.approval["budget"] == 128 and self.approval["target_count"] == 200
        if approved_stage1:
            split, frozen_approval = _approved_stage_split(V1.parent / "dfl-stage1/target_split_proposal.json")
            if self.approval != {**frozen_approval, "seeds": tuple(frozen_approval["seeds"]),
                                 "targets": tuple(frozen_approval["targets"])}:
                raise ValueError("Approved stage-one session differs from frozen contract")
            if trial_id.startswith("collect:"):
                if trial_id not in ("collect:0", "collect:1"):
                    raise ValueError("Collection roots must use the frozen trial ids")
            elif trial_id == MULTIBUDGET_TRIAL_ID:
                if (seed != 0 or mode not in ("B", "C") or
                        target not in diagnostic_validation_targets(DIAGNOSTIC_ORIGINAL_LEDGER) or
                        stage_call_limit != 2048 or stage_trial_prefix != MULTIBUDGET_TRIAL_ID or
                        collect_frontiers or horizon != 1 or max_iterations != 500 or
                        time_limit_seconds != 3600):
                    raise ValueError("Multibudget evaluation requires the approved eight validation pairs")
                _require_multibudget_inheritance(self.ledger_path)
            elif trial_id == DIAGNOSTIC_TRIAL_ID:
                if (self.ledger_path.resolve() != (DIAGNOSTIC_ORIGINAL_LEDGER.parent /
                        DIAGNOSTIC_LEDGER_NAME).resolve() or
                        seed != 0 or mode not in ("B", "C") or
                        target not in diagnostic_validation_targets(DIAGNOSTIC_ORIGINAL_LEDGER) or
                        stage_call_limit != 2048 or stage_trial_prefix != DIAGNOSTIC_TRIAL_ID or
                        collect_frontiers or horizon != 1 or max_iterations != 500 or
                        time_limit_seconds != 3600):
                    raise ValueError("Diagnostic evaluation requires the approved eight validation pairs")
                with self.ledger_path.open("rb") as diagnostic_stream:
                    prefix = diagnostic_stream.read(DIAGNOSTIC_ORIGINAL_LEDGER.stat().st_size)
                if hashlib.sha256(prefix).hexdigest() != DIAGNOSTIC_ORIGINAL_LEDGER_SHA256:
                    raise RuntimeError("Diagnostic ledger must inherit the immutable original events")
            elif (trial_id != "eval:0" or target not in split["validation"] + split["test"] or
                  stage_call_limit != 81920 or stage_trial_prefix != "eval:" or
                  collect_frontiers or horizon != 1 or max_iterations != 500 or time_limit_seconds != 3600):
                raise ValueError("Evaluation requires the frozen validation/test stage protocol")
        if (self.ledger_path.resolve() == (DIAGNOSTIC_ORIGINAL_LEDGER.parent /
                DIAGNOSTIC_LEDGER_NAME).resolve() and trial_id != DIAGNOSTIC_TRIAL_ID):
            raise ValueError("Diagnostic ledger accepts only the approved diagnostic trial")
        if (self.ledger_path.resolve() == (DIAGNOSTIC_ORIGINAL_LEDGER.parent /
                MULTIBUDGET_LEDGER_NAME).resolve() and trial_id != MULTIBUDGET_TRIAL_ID):
            raise ValueError("Multibudget ledger accepts only the approved multibudget trial")
        key = (target, seed, mode, trial_id)
        with _locked_ledger(self.ledger_path):
            self._reload()
            if stage_call_limit is not None:
                stage_reserved = sum(self.approval["budget"] for event in self.events[1:]
                                     for member in (event.get("keys", ()) if event.get("type") == "reserve_pair" else
                                                    (event.get("key"),) if event.get("type") == "reserve" else ())
                                     if member is not None and member[3].startswith(stage_trial_prefix))
                if stage_call_limit - stage_reserved < self.approval["budget"]:
                    raise RuntimeError("Insufficient stage allowance for one root")
            if key in self.completed or key in self.pending:
                raise ValueError("root, seed, mode and trial_id already ran or was reserved")
            if self.approval["total_call_limit"] - self.reserved < self.approval["budget"]:
                raise RuntimeError("Insufficient aggregate allowance for one root")
            verify_assets()
            _append_event(self.ledger_path, {"type": "reserve", "key": key})
            self._reload()
            return self._execute_reserved(key, horizon, evaluator, max_iterations, time_limit_seconds,
                                          collect_frontiers)

    def run_continuation(self, target, seed, collection_seed, frontier_index,
                         max_iterations=500, time_limit_seconds=3600, collection_trial_id="collect:0"):
        """Reserve one supervised label against a collected training frontier."""
        if self.ledger_path.resolve() in (
                (DIAGNOSTIC_ORIGINAL_LEDGER.parent / DIAGNOSTIC_LEDGER_NAME).resolve(),
                (DIAGNOSTIC_ORIGINAL_LEDGER.parent / MULTIBUDGET_LEDGER_NAME).resolve()):
            raise ValueError("Validation-only ledger does not accept continuation or feedback")
        if self.faulted:
            raise RuntimeError("Session halted after an unaccounted root error")
        if target not in self.approval["targets"] or seed not in self.approval["seeds"] or collection_seed not in self.approval["seeds"]:
            raise ValueError("continuation outside approved experiment contract")
        if isinstance(frontier_index, bool) or not isinstance(frontier_index, int) or frontier_index < 0:
            raise ValueError("frontier_index must be a nonnegative integer")
        if collection_trial_id not in ("collect:0", "collect:1"):
            raise ValueError("collection_trial_id must be an approved collection root")
        _validate_run_options(1, max_iterations, time_limit_seconds)
        if self.approval["budget"] == 128 and self.approval["target_count"] == 200:
            split, frozen_approval = _approved_stage_split(
                V1.parent / "dfl-stage1/target_split_proposal.json")
            if (self.approval != {**frozen_approval, "seeds": tuple(frozen_approval["seeds"]),
                                  "targets": tuple(frozen_approval["targets"])} or
                    max_iterations != 500 or time_limit_seconds != 3600):
                raise ValueError("Continuation requires the frozen approved protocol")
        else:
            split = propose_target_split()[0]
        if target not in split["train"]:
            raise ValueError("continuation target must be in frozen training split")
        with _locked_ledger(self.ledger_path):
            self._reload()
            source_key = (target, collection_seed, "B", collection_trial_id)
            if source_key not in self.completed:
                raise ValueError("training frontier collection receipt required")
            source = next(receipt for receipt in self.receipts if receipt.get("trial_id") == collection_trial_id
                          and receipt.get("seed") == collection_seed and receipt.get("target") == target
                          and receipt.get("mode") == "B")
            if not isinstance(source.get("frontiers"), list) or frontier_index >= len(source["frontiers"]):
                raise ValueError("collected frontier index absent")
            snapshot = source["frontiers"][frontier_index]
            if (not isinstance(snapshot, dict) or snapshot.get("reason") != "horizon" or
                    snapshot.get("root_calls_at_capture", -1) + snapshot.get("remaining_root_budget", -1) != self.approval["budget"] or
                    not isinstance(snapshot.get("lineage_states"), list) or
                    not isinstance(snapshot.get("molecules"), list)):
                raise ValueError("invalid collected frontier")
            digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":"),
                                               allow_nan=False).encode()).hexdigest()
            trial_id = (f"label:{collection_seed}:{frontier_index}:{digest}" if collection_trial_id == "collect:0"
                        else f"label:{collection_seed}:1:{frontier_index}:{digest}")
            key = (target, seed, "B", trial_id)
            if key in self.completed or key in self.pending:
                raise ValueError("continuation already ran or was reserved")
            reserved_labels = sum(self.approval["budget"] for event in self.events[1:]
                                  for member in (event.get("keys", ()) if event.get("type") == "reserve_pair" else
                                                 (event.get("key"),) if event.get("type") == "reserve" else ())
                                  if member is not None and member[3].startswith("label:"))
            if 30720 - reserved_labels < self.approval["budget"]:
                raise RuntimeError("Insufficient continuation-label stage allowance")
            if self.approval["total_call_limit"] - self.reserved < self.approval["budget"]:
                raise RuntimeError("Insufficient aggregate allowance for continuation")
            verify_assets()
            _append_event(self.ledger_path, {"type": "reserve", "key": key})
            self._reload()
            return self._execute_reserved(key, 1, None, max_iterations, time_limit_seconds,
                                          continuation=(snapshot, digest))

    def _execute_reserved(self, key, horizon, evaluator, max_iterations, time_limit_seconds,
                          collect_frontiers=False, continuation=None):
        target, seed, mode, trial_id = key
        try:
            if continuation is not None:
                snapshot, digest = continuation
                receipt = _run_continuation(target, seed, self.approval["budget"], snapshot, digest,
                                            max_iterations, time_limit_seconds)
                if receipt.get("snapshot_sha256") != digest or receipt.get("protocol", {}).get("snapshot_sha256") != digest:
                    raise ValueError("Continuation receipt missing snapshot identity")
            elif collect_frontiers:
                receipt = _run_one(target, seed, self.approval["budget"], mode, horizon,
                                   evaluator, max_iterations, time_limit_seconds,
                                   collect_frontiers=True)
                if not isinstance(receipt.get("frontiers"), list):
                    raise ValueError("Collection receipt missing frontier snapshots")
            else:
                receipt = _run_one(target, seed, self.approval["budget"], mode, horizon,
                                   evaluator, max_iterations, time_limit_seconds)
            calls = receipt["prediction_calls"]
            if isinstance(calls, bool) or not isinstance(calls, int) or not 0 <= calls <= self.approval["budget"]:
                raise ValueError("Invalid root prediction-call receipt")
            if not isinstance(receipt.get("solved"), bool) or not isinstance(receipt.get("stop_reason"), str) or not receipt["stop_reason"]:
                raise ValueError("Root receipt requires actual stock closure and stop_reason")
            _validate_receipt_counts(receipt, self.approval["budget"])
            receipt["aggregate_prediction_calls"] = self.used + calls
            receipt["aggregate_reserved_calls"] = self.reserved
            receipt["aggregate_call_limit"] = self.approval["total_call_limit"]
            receipt["trial_id"] = trial_id
            _append_event(self.ledger_path, {"type": "result", "key": key, "receipt": receipt})
        except BaseException:
            self.faulted = True
            raise
        self._reload()
        return receipt

    def run_pair(self, target, seed, trial_id, evaluators, horizon=1,
                 max_iterations=500, time_limit_seconds=3600):
        """Reserve both DFL perturbation arms in one durable ledger event."""
        if self.ledger_path.resolve() in (
                (DIAGNOSTIC_ORIGINAL_LEDGER.parent / DIAGNOSTIC_LEDGER_NAME).resolve(),
                (DIAGNOSTIC_ORIGINAL_LEDGER.parent / MULTIBUDGET_LEDGER_NAME).resolve()):
            raise ValueError("Validation-only ledger does not accept continuation or feedback")
        if self.faulted:
            raise RuntimeError("Session halted after an unaccounted root error")
        if target not in self.approval["targets"] or seed not in self.approval["seeds"]:
            raise ValueError("root is outside approved experiment contract")
        if not isinstance(trial_id, str) or not trial_id.strip():
            raise ValueError("trial_id must be a nonempty string")
        if trial_id.startswith(("label:", "collect:")):
            raise ValueError("reserved trial prefix cannot be used by paired feedback")
        approved_stage1 = (self.approval["budget"] == 128 and
                           self.approval["target_count"] == 200)
        if approved_stage1:
            split, frozen_approval = _approved_stage_split(
                V1.parent / "dfl-stage1/target_split_proposal.json")
            if (self.approval != {"budget": frozen_approval["budget"],
                                  "target_count": frozen_approval["target_count"],
                                  "seeds": tuple(frozen_approval["seeds"]),
                                  "total_call_limit": frozen_approval["total_call_limit"],
                                  "targets": tuple(frozen_approval["targets"]) } or
                    target not in split["train"] or not trial_id.startswith("dfl-")):
                raise ValueError("DFL pairs require frozen training split and trial id")
        if not isinstance(evaluators, (tuple, list)) or len(evaluators) != 2 or not all(map(callable, evaluators)):
            raise ValueError("two independent evaluators required")
        _validate_run_options(horizon, max_iterations, time_limit_seconds)
        if approved_stage1 and (horizon != 1 or max_iterations != 500 or time_limit_seconds != 3600):
            raise ValueError("DFL pairs require the frozen approved search protocol")
        keys = [(target, seed, "D", trial_id + ":plus"),
                (target, seed, "D", trial_id + ":minus")]
        with _locked_ledger(self.ledger_path):
            self._reload()
            if any(key in self.pending or key in self.completed for key in keys):
                raise ValueError("pair already ran or was reserved")
            if approved_stage1:
                dfl_reserved = sum(self.approval["budget"] for event in self.events[1:]
                                   for member in (event.get("keys", ()) if event.get("type") == "reserve_pair" else
                                                  (event.get("key"),) if event.get("type") == "reserve" else ())
                                   if member is not None and member[3].startswith("dfl-"))
                if dfl_reserved >= 4096:
                    raise RuntimeError("DFL signal gate requires review after 16 pairs before more feedback")
                if 32768 - dfl_reserved < 2 * self.approval["budget"]:
                    raise RuntimeError("Insufficient paired DFL stage allowance")
            if self.approval["total_call_limit"] - self.reserved < 2 * self.approval["budget"]:
                raise RuntimeError("Insufficient aggregate allowance for complete pair")
            verify_assets()
            _append_event(self.ledger_path, {"type": "reserve_pair", "keys": keys})
            self._reload()
            plus = self._execute_reserved(keys[0], horizon, evaluators[0], max_iterations, time_limit_seconds)
            if plus["stop_reason"] in ("time_limit", "error"):
                return (plus, None)
            minus = self._execute_reserved(keys[1], horizon, evaluators[1], max_iterations, time_limit_seconds)
            return (plus, minus)
