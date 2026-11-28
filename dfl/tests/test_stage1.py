"""Stdlib-only mocks; execute the frozen upstream classes, never a real model."""
import importlib.util
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get("DFL_UPSTREAM", ("D:/LatentState-assets/paroutes-v1" if os.name == "nt" else "/mnt/d/LatentState-assets/paroutes-v1") + "/src/aizynthfinder-3.3.0"))
sys.path.insert(0, str(BASE))


class Array(list):
    def flatten(self):
        return Array(x for item in self for x in (item if isinstance(item, list) else [item]))

    def __getitem__(self, key):
        if isinstance(key, list):
            return Array(super(Array, self).__getitem__(i) for i in key)
        return super().__getitem__(key)


def module(name, **attributes):
    result = types.ModuleType(name)
    result.__dict__.update(attributes)
    sys.modules[name] = result
    return result


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, str(UPSTREAM / relative))
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class Mol:
    def __init__(self, name=None, transform=0, parent=None, smiles=None):
        self.inchi_key = name or smiles
        self.smiles = self.inchi_key
        self.transform = transform
        self.parent = parent


# Only external dependencies are stubbed. Node/state/search/get_actions are upstream code.
_PREVIOUS_MODULES = dict(sys.modules)
for name in ("aizynthfinder", "aizynthfinder.chem", "aizynthfinder.search",
             "aizynthfinder.search.mcts", "aizynthfinder.utils", "aizynthfinder.context",
             "aizynthfinder.context.policy", "rdkit", "rdkit.Chem"):
    module(name)
module("numpy", array=Array, sum=sum, exp=math.exp)
module("pandas")
module("networkx")
sys.modules["rdkit.Chem"].Draw = Mock()
sys.modules["aizynthfinder.chem"].__dict__.update(
    TreeMolecule=Mol, Molecule=Mol, TemplatedRetroReaction=Mock(), serialize_action=Mock(),
    deserialize_action=Mock(), MoleculeSerializer=Mock(), MoleculeDeserializer=Mock())
module("aizynthfinder.utils.logging", logger=lambda: Mock())
module("aizynthfinder.utils.exceptions", NodeUnexpectedBehaviourException=type("Unexpected", (Exception,), {}),
       RejectionException=type("Rejected", (Exception,), {}), PolicyException=type("PolicyError", (Exception,), {}))
module("aizynthfinder.utils.models", load_model=Mock(side_effect=AssertionError("model loading forbidden")))
module("aizynthfinder.context.policy.utils", _make_fingerprint=Mock(return_value=[[1, 0]]))
module("aizynthfinder.search.mcts.utils", ReactionTreeFromSuperNode=Mock(), route_to_node=Mock())
load("aizynthfinder.search.mcts.state", "aizynthfinder/search/mcts/state.py")
load("aizynthfinder.search.mcts.node", "aizynthfinder/search/mcts/node.py")
load("aizynthfinder.search.mcts.search", "aizynthfinder/search/mcts/search.py")
load("aizynthfinder.context.policy.expansion_strategies", "aizynthfinder/context/policy/expansion_strategies.py")

from dfl_stage1.budget import PredictionBudget, PredictionBudgetExhausted
from dfl_stage1.policy import BudgetedTemplateStrategy
from dfl_stage1.search import AtomicNode, BudgetedSearchTree
from dfl_stage1.runner import validate_approval, ApprovedSession, _require_v1_runtime, _require_v1_source, _run_one, configure_v1, verify_assets, ASSET_SHA256, compare_paired_roots
from dfl_stage1.feedback import SessionPairedFeedback
from aizynthfinder.search.mcts.state import MctsState
from aizynthfinder.search.mcts.node import MctsNode
# Discovery imports other test modules before executing these tests; do not leak stubs.
for _name in set(sys.modules) - set(_PREVIOUS_MODULES):
    if _name == "numpy" or _name.startswith(("aizynthfinder", "rdkit")):
        del sys.modules[_name]
for _name in ("numpy", "rdkit", "rdkit.Chem"):
    if _name in _PREVIOUS_MODULES:
        sys.modules[_name] = _PREVIOUS_MODULES[_name]


def config(policy=None, stock=()):
    return types.SimpleNamespace(stock=set(stock), max_transforms=2,
                                 expansion_policy=policy or Mock(return_value=([], [])),
                                 filter_policy=types.SimpleNamespace(selection=[]),
                                 use_prior=True, default_prior=0.5, prune_cycles_in_search=False)


def strategy(budget):
    # Bypass upstream constructor: loading model/templates is explicitly forbidden.
    obj = object.__new__(BudgetedTemplateStrategy)
    obj.budget = budget
    obj.model = Mock(predict=Mock(return_value=[[0.2, 0.8]]))
    class Templates:
        def __getitem__(self, key):
            return types.SimpleNamespace(iterrows=lambda: iter(()))
    obj.templates = types.SimpleNamespace(iloc=Templates())
    obj._cutoff_predictions = Mock(return_value=[])
    return obj


def attach(parent, child):
    parent._children = [child]
    parent._children_actions = [Mock()]
    parent._children_priors = [0.4]
    parent._children_values = [0.4]
    parent._children_visitations = [1]
    parent.is_expanded = True
    parent.promising_child = Mock(return_value=child)


class RunnerContractTests(unittest.TestCase):
    def test_verified_assets_map_contains_each_digest(self):
        self.assertEqual(verify_assets(), {str(path): digest for path, digest in ASSET_SHA256.items()})

    def test_config_uses_frozen_stock_and_budgeted_strategy(self):
        cfg = Mock()
        cfg.stock = Mock()
        factory = Mock(return_value=cfg)
        budget = PredictionBudget(3)
        with patch.dict(sys.modules, {"aizynthfinder.context.config": types.SimpleNamespace(
                Configuration=types.SimpleNamespace(from_dict=factory))}):
            with patch("dfl_stage1.policy.BudgetedTemplateStrategy", return_value="budgeted") as constructor:
                result = configure_v1(budget)
        self.assertIs(result, cfg)
        kwargs = factory.call_args.args[0]
        self.assertEqual(kwargs["stock"]["files"]["stock"],
                         str(__import__("dfl_stage1.runner", fromlist=["STOCK"]).STOCK))
        self.assertEqual(kwargs["properties"], {
            "iteration_limit": 500, "time_limit": 3600, "max_transforms": 10,
            "post_processing": {"all_routes": True}})
        self.assertIs(constructor.call_args.args[2], budget)
        cfg.expansion_policy.load.assert_called_once_with("budgeted")
        cfg.expansion_policy.select.assert_called_once_with("uspto")
        cfg.stock.select.assert_called_once_with("stock")

    def test_receipt_protocol_hash_tracks_effective_search_settings(self):
        cfg = config()
        cfg.properties = {"max_transforms": 2, "cutoff_number": 50}
        cfg.post_processing = types.SimpleNamespace(all_routes=True)
        cfg.exclude_target_from_stock = True
        cfg.stock = Mock()
        cfg.stock.__contains__ = Mock(return_value=False)
        cfg.stock.reset_exclusion_list = Mock()
        cfg.stock.exclude = Mock()
        receipts = iter([{"prediction_calls": 0, "solved": False, "stop_reason": "iteration_limit"}
                         for _ in range(2)])
        tree = Mock()
        tree.run.side_effect = lambda *args, **kwargs: next(receipts)
        tree.profiling = {"expansion_calls": 0, "reactants_generations": 0}
        with patch("dfl_stage1.runner._require_v1_runtime"), patch.dict(sys.modules, {
                "numpy": types.SimpleNamespace(random=types.SimpleNamespace(seed=Mock())),
                "aizynthfinder.chem": types.SimpleNamespace(Molecule=Mol)}), patch(
                "dfl_stage1.runner.random.seed"), patch(
                "dfl_stage1.runner.configure_v1", return_value=cfg), patch(
                "dfl_stage1.search.BudgetedSearchTree", return_value=tree):
            first = _run_one("CCO", 7, 3, "B", max_iterations=5)
            second = _run_one("CCO", 7, 3, "B", max_iterations=6)
        self.assertEqual(first["protocol"]["properties"]["cutoff_number"], 50)
        self.assertEqual(first["protocol"]["max_iterations"], 5)
        self.assertEqual((first["protocol"]["mode"], first["protocol"]["horizon"],
                          first["protocol"]["budget_limit"]), ("B", 1, 3))
        digest = hashlib.sha256(json.dumps(first["protocol"], sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.assertEqual(first["protocol_sha256"], digest)
        self.assertNotEqual(first["protocol_sha256"], second["protocol_sha256"])

    def test_collection_snapshot_retains_frontier_and_ancestor_context(self):
        budget = PredictionBudget(3)
        cfg = config()
        tree = BudgetedSearchTree(cfg, budget, "C")
        tree.collect_frontiers = True
        root = tree.root
        precursor = Mol("N", transform=1, parent=root.state.mols[0])
        stocked = Mol("O", transform=1, parent=root.state.mols[0])
        child = AtomicNode(MctsState([precursor, stocked], config(stock=[stocked])), tree,
                           config(stock=[stocked]), parent=root)
        attach(root, child)
        tree._finish(child, "horizon")
        snapshot = tree.frontiers[0]
        self.assertEqual(snapshot["lineage_states"][0], [0])
        self.assertEqual(snapshot["lineage_states"][1], [1, 2])
        self.assertEqual([row["parent"] for row in snapshot["molecules"]], [None, 0, 0])
        self.assertEqual(snapshot["stock_flags"], [False, True])
        self.assertEqual(snapshot["blacklist"], ["C", "N"])
        self.assertEqual(snapshot["remaining_root_budget"], 3)

    def test_candidate_group_snapshots_roundtrip_without_predictions(self):
        stocked = Mol("O", 1)
        class Stock:
            def __contains__(self, molecule):
                return molecule.smiles == "O"
        cfg = config()
        cfg.stock = Stock()
        tree = BudgetedSearchTree(cfg, PredictionBudget(128), "C")
        stocked.parent = tree.root.state.mols[0]
        children = [AtomicNode(MctsState([Mol(name, 1, tree.root.state.mols[0]),
                                          stocked], cfg),
                               tree, cfg, parent=tree.root) for name in ("N", "S")]
        tree.root._children = children
        tree.capture_candidate_group(tree.root, {"decision": 4, "parent_path": []})
        group = tree.candidate_group
        self.assertEqual([item["slot"] for item in group["candidates"]], [0, 1])
        for candidate, original in zip(group["candidates"], children):
            restored = BudgetedSearchTree.from_frontier(
                cfg, PredictionBudget(32), candidate["snapshot"])
            self.assertEqual(restored.root.state.in_stock_list, [False, True])
            self.assertEqual(restored.root.blacklist, original.blacklist)
            self.assertEqual([mol.smiles for mol in restored.root.state.mols],
                             [mol.smiles for mol in original.state.mols])
            self.assertEqual(restored.root.parent.state.mols[0].smiles, "C")
            self.assertEqual(restored.budget.used, 0)
        self.assertEqual(tree.budget.used, 0)
        cfg.expansion_policy.assert_not_called()

    def test_frontier_reconstruction_preserves_lineage_without_predictions(self):
        budget = PredictionBudget(3)
        cfg = config(stock=[Mol("O")])
        tree = BudgetedSearchTree(cfg, budget, "C")
        child = AtomicNode(MctsState([Mol("N", 1, tree.root.state.mols[0]),
                                      Mol("O", 1, tree.root.state.mols[0])], cfg),
                           tree, cfg, parent=tree.root)
        snapshot = tree._snapshot_frontier(child)
        restored = BudgetedSearchTree.from_frontier(cfg, PredictionBudget(3), snapshot)
        self.assertEqual(restored.root.state.in_stock_list, child.state.in_stock_list)
        self.assertEqual(restored.root.blacklist, child.blacklist)
        self.assertEqual(restored.root.parent.state.mols[0].smiles, "C")
        self.assertEqual(restored.root.state.mols[0].parent,
                         restored.root.parent.state.mols[0])
        self.assertEqual(restored.budget.used, 0)
        changed = dict(snapshot, stock_flags=[True, True])
        with self.assertRaisesRegex(ValueError, "stock or ancestor"):
            BudgetedSearchTree.from_frontier(cfg, PredictionBudget(3), changed)

    def test_collection_receipt_is_durable_and_requires_snapshots(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner.propose_target_split", return_value=({"train": ["CCO"]}, {})):
            session = ApprovedSession(approval, Path(directory) / "collect.jsonl")
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit",
                    "frontiers": [{"lineage_states": [[0]], "molecules": [{"smiles": "CCO"}]}]}) as run:
                receipt = session.run("CCO", 7, "B", trial_id="collect:0", collect_frontiers=True,
                                      stage_trial_prefix="collect:", stage_call_limit=61440)
            self.assertTrue(run.call_args.kwargs["collect_frontiers"])
            self.assertEqual(ApprovedSession(approval, session.ledger_path).receipts[0]["frontiers"], receipt["frontiers"])
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit"}):
                with self.assertRaisesRegex(ValueError, "missing frontier"):
                    session.run("CCO", 7, "B", trial_id="collect:1", collect_frontiers=True,
                                stage_trial_prefix="collect:", stage_call_limit=61440)
            self.assertEqual(ApprovedSession(approval, session.ledger_path).reserved, 6)

    def test_continuation_labels_reserve_budget_and_bind_collected_snapshot(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        snapshot = {"reason": "horizon", "root_calls_at_capture": 1,
                    "remaining_root_budget": 2, "lineage_states": [[0]],
                    "molecules": [{"smiles": "CCO"}]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner.propose_target_split", return_value=({"train": ["CCO"]}, {})):
            path = Path(directory) / "labels.jsonl"
            session = ApprovedSession(approval, path)
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit",
                    "target": "CCO", "seed": 7, "mode": "B", "frontiers": [snapshot]}):
                session.run("CCO", 7, "B", trial_id="collect:0", collect_frontiers=True,
                            stage_trial_prefix="collect:", stage_call_limit=61440)
            with patch("dfl_stage1.runner._run_continuation") as execute:
                def label(target, seed, budget, frontier, digest, iterations, time_limit):
                    self.assertEqual((target, seed, budget, frontier), ("CCO", 7, 3, snapshot))
                    return {"prediction_calls": 2, "solved": True, "first_solution_calls": 2,
                            "stop_reason": "first_solution", "snapshot_sha256": digest,
                            "protocol": {"snapshot_sha256": digest}}
                execute.side_effect = label
                receipt = session.run_continuation("CCO", 7, 7, 0)
                self.assertEqual((receipt["aggregate_prediction_calls"], receipt["aggregate_reserved_calls"]), (3, 6))
                self.assertEqual(receipt["trial_id"], "label:7:0:" + receipt["snapshot_sha256"])
                with self.assertRaisesRegex(ValueError, "already ran"):
                    ApprovedSession(approval, path).run_continuation("CCO", 7, 7, 0)
                with self.assertRaisesRegex(ValueError, "index absent"):
                    session.run_continuation("CCO", 7, 7, 1)
                self.assertEqual(execute.call_count, 1)
            reopened = ApprovedSession(approval, path)
            self.assertEqual((reopened.used, reopened.reserved, len(reopened.pending)), (3, 6, 0))

    def test_second_collection_source_uses_distinct_label_identity(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 9, "targets": ["CCO"]}
        snapshot = {"reason": "horizon", "root_calls_at_capture": 1,
                    "remaining_root_budget": 2, "lineage_states": [[0]],
                    "molecules": [{"smiles": "CCO"}]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner.propose_target_split", return_value=({"train": ["CCO"]}, {})):
            session = ApprovedSession(approval, Path(directory) / "second-source.jsonl")
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit",
                    "target": "CCO", "seed": 7, "mode": "B", "frontiers": [snapshot]}):
                for trial_id in ("collect:0", "collect:1"):
                    session.run("CCO", 7, "B", trial_id=trial_id, collect_frontiers=True,
                                stage_trial_prefix="collect:", stage_call_limit=61440)
            with patch("dfl_stage1.runner._run_continuation") as execute:
                def label(target, seed, budget, frontier, digest, iterations, time_limit):
                    return {"prediction_calls": 2, "solved": False, "stop_reason": "budget_exhausted",
                            "snapshot_sha256": digest, "protocol": {"snapshot_sha256": digest}}
                execute.side_effect = label
                receipt = session.run_continuation("CCO", 7, 7, 0, collection_trial_id="collect:1")
            self.assertEqual(receipt["trial_id"], "label:7:1:0:" + receipt["snapshot_sha256"])
            self.assertEqual((session.used, session.reserved, len(session.pending)), (4, 9, 0))
            with self.assertRaisesRegex(ValueError, "approved collection root"):
                session.run_continuation("CCO", 7, 7, 0, collection_trial_id="collect:2")

    def test_wrong_runtime_rejected_before_import(self):
        with patch("dfl_stage1.runner.sys.prefix", "/other-venv"):
            with self.assertRaisesRegex(RuntimeError, "PaRoutes V1 Python environment"):
                _require_v1_runtime()

    def test_wrong_upstream_rejected_even_in_v1_runtime(self):
        with patch.dict(sys.modules, {"aizynthfinder": types.SimpleNamespace(__file__="D:/other/aizynthfinder/__init__.py")}):
            with self.assertRaisesRegex(RuntimeError, "different AiZynthFinder source"):
                _require_v1_source()

    def test_preloaded_foreign_submodule_rejected(self):
        from dfl_stage1.runner import SOURCE
        modules = {
            "aizynthfinder": types.SimpleNamespace(__file__=str(SOURCE / "aizynthfinder/__init__.py")),
            "aizynthfinder.chem": types.SimpleNamespace(__file__="D:/other/aizynthfinder/chem/__init__.py"),
        }
        with patch("dfl_stage1.runner.sys.modules", modules):
            with self.assertRaisesRegex(RuntimeError, "different AiZynthFinder source"):
                _require_v1_source()

    def test_unapproved_run_never_imports_or_loads_models(self):
        with self.assertRaises(PermissionError):
            ApprovedSession(None)

    def test_aggregate_cap_and_error_halt_without_model_load(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 3, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "ledger.jsonl"
            session = ApprovedSession(approval, path)
            with patch("dfl_stage1.runner._run_one", return_value={"prediction_calls": 2, "solved": False, "stop_reason": "iteration_limit"}):
                receipt = session.run("CCO", 7, "B")
                self.assertEqual(receipt["aggregate_prediction_calls"], 2)
                self.assertEqual(receipt["aggregate_reserved_calls"], 3)
                with self.assertRaisesRegex(ValueError, "already ran"):
                    ApprovedSession(approval, path).run("CCO", 7, "B")
                with self.assertRaises(RuntimeError):
                    ApprovedSession(approval, path).run("CCO", 7, "C", evaluator=lambda *args: 0)
            other = Path(directory) / "failed.jsonl"
            failed_session = ApprovedSession(approval, other)
            with patch("dfl_stage1.runner._run_one", side_effect=RuntimeError("model error")):
                with self.assertRaisesRegex(RuntimeError, "model error"):
                    failed_session.run("CCO", 7, "B")
                self.assertTrue(failed_session.faulted)
            self.assertEqual(ApprovedSession(approval, other).reserved, 3)
            with self.assertRaisesRegex(ValueError, "reserved"):
                ApprovedSession(approval, other).run("CCO", 7, "B")

    def test_reserved_stage_names_cannot_bypass_collection_or_label_limits(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 12, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner.propose_target_split", return_value=({"train": ["CCO"]}, {})):
            session = ApprovedSession(approval, Path(directory) / "reserved.jsonl")
            for kwargs in ({"trial_id": "label:fake"},
                           {"trial_id": "collect:0"},
                           {"trial_id": "collect:0", "collect_frontiers": True,
                            "stage_trial_prefix": "collect:", "stage_call_limit": 3},
                           {"trial_id": "collect:0", "collect_frontiers": True,
                            "stage_trial_prefix": "collect:", "stage_call_limit": 61440,
                            "horizon": 2},
                           {"trial_id": "other", "collect_frontiers": True},
                           {"trial_id": "other", "stage_trial_prefix": "collect:",
                            "stage_call_limit": 61440}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    session.run("CCO", 7, "B", **kwargs)
            for trial_id in ("label:fake", "collect:fake"):
                with self.assertRaises(ValueError):
                    session.run_pair("CCO", 7, trial_id, [lambda *args: 0.5] * 2)
            self.assertEqual((session.reserved, len(session.pending)), (0, 0))

    def test_stage_reservation_cap_is_durable_and_counts_failed_roots(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 12, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner.propose_target_split", return_value=({"train": ["CCO"]}, {})):
            path = Path(directory) / "stage.jsonl"
            session = ApprovedSession(approval, path)
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit"}) as execute:
                session.run("CCO", 7, "B", trial_id="stage:0",
                            stage_call_limit=6, stage_trial_prefix="stage:")
                ApprovedSession(approval, path).run("CCO", 7, "B", trial_id="stage:1",
                                                   stage_call_limit=6, stage_trial_prefix="stage:")
                with self.assertRaisesRegex(RuntimeError, "stage allowance"):
                    ApprovedSession(approval, path).run("CCO", 7, "B", trial_id="stage:2",
                                                       stage_call_limit=6, stage_trial_prefix="stage:")
                self.assertEqual(execute.call_count, 2)
            self.assertEqual(ApprovedSession(approval, path).reserved, 6)
            with self.assertRaises(ValueError):
                session.run("CCO", 7, "B", trial_id="collect:3", stage_call_limit=6)

    def test_paired_trials_reuse_root_seed_without_reusing_receipt(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "ledger.jsonl"
            session = ApprovedSession(approval, path)
            with patch("dfl_stage1.runner._run_one", side_effect=lambda *args: {"prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit"}) as run:
                plus = session.run("CCO", 7, "D", evaluator=lambda *args: 0, trial_id="pair-0-plus")
                minus = ApprovedSession(approval, path).run("CCO", 7, "D", evaluator=lambda *args: 0, trial_id="pair-0-minus")
                self.assertEqual(run.call_count, 2)
                self.assertEqual(plus["aggregate_reserved_calls"], 3)
                self.assertEqual(minus["aggregate_reserved_calls"], 6)
                with self.assertRaisesRegex(ValueError, "already ran"):
                    ApprovedSession(approval, path).run("CCO", 7, "D", evaluator=lambda *args: 0, trial_id="pair-0-plus")
                with self.assertRaisesRegex(RuntimeError, "Insufficient aggregate allowance"):
                    ApprovedSession(approval, path).run("CCO", 7, "D", evaluator=lambda *args: 0, trial_id="pair-1-plus")
                self.assertEqual(run.call_count, 2)
            with self.assertRaisesRegex(ValueError, "trial_id"):
                session.run("CCO", 7, "D", trial_id="")

    def test_stage_one_single_roots_cannot_spend_unallocated_reserve(self):
        train, validation, test = "CCO", "CCN", "CCC"
        targets = [train, validation, test] + [f"target-{i}" for i in range(197)]
        approval = {"budget": 128, "target_count": 200, "seeds": [0, 1],
                    "total_call_limit": 240000, "targets": targets}
        split = {"train": [train], "validation": [validation], "test": [test]}
        with tempfile.TemporaryDirectory() as directory, patch(
                "dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner._approved_stage_split", return_value=(split, approval)), patch(
                "dfl_stage1.runner.propose_target_split", return_value=(split, {})):
            path = Path(directory) / "stage-one.jsonl"
            session = ApprovedSession(approval, path)
            for target, mode, options in ((train, "A", {}),
                                          (validation, "A", {}),
                                          (test, "B", {"trial_id": "eval:0"}),
                                          (validation, "A", {"trial_id": "eval:1",
                                                              "stage_call_limit": 81920, "stage_trial_prefix": "eval:"}),
                                          (train, "B", {"trial_id": "collect:2", "collect_frontiers": True,
                                                        "stage_call_limit": 61440, "stage_trial_prefix": "collect:"}),
                                          (validation, "B", {"trial_id": "collect:0", "collect_frontiers": True,
                                                             "stage_call_limit": 61440, "stage_trial_prefix": "collect:"}),
                                          (train, "D", {"trial_id": "dfl-0-0", "evaluator": lambda *args: 0})):
                with self.subTest(target=target, options=options), self.assertRaises(ValueError):
                    session.run(target, 0, mode, **options)
            self.assertEqual(session.reserved, 0)
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit"}) as execute:
                session.run(validation, 0, "A", trial_id="eval:0",
                            stage_call_limit=81920, stage_trial_prefix="eval:")
                self.assertEqual(execute.call_count, 1)
            self.assertEqual(ApprovedSession(approval, path).reserved, 128)

    def test_diagnostic_gate_requires_inherited_ledger_and_exact_scope(self):
        import dfl_stage1.runner as runner
        train, validation, test = "CCO", "CCN", "CCC"
        approval = {"budget": 128, "target_count": 200, "seeds": [0, 1],
                    "total_call_limit": 240000,
                    "targets": [train, validation, test] + [f"target-{i}" for i in range(197)]}
        split = {"train": [train], "validation": [validation], "test": [test]}
        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner, "verify_assets", return_value={}), patch.object(
                runner, "_approved_stage_split", return_value=(split, approval)), patch.object(
                runner, "diagnostic_validation_targets", return_value=frozenset({validation})), patch.object(
                runner, "DIAGNOSTIC_ORIGINAL_LEDGER_SHA256", hashlib.sha256(b"origin\n").hexdigest()), patch.object(
                runner, "DIAGNOSTIC_ORIGINAL_LEDGER", Path(directory) / "origin.jsonl"), patch.object(
                runner, "DIAGNOSTIC_LEDGER_NAME", "diagnostic.jsonl"):
            origin = Path(directory) / "origin.jsonl"
            origin.write_bytes(b"origin\n")
            path = Path(directory) / "diagnostic.jsonl"
            session = ApprovedSession(approval, path)
            kwargs = {"trial_id": runner.DIAGNOSTIC_TRIAL_ID,
                      "stage_call_limit": 2048, "stage_trial_prefix": runner.DIAGNOSTIC_TRIAL_ID}
            for target, seed, mode, options in (
                    (train, 0, "B", kwargs), (test, 0, "B", kwargs),
                    (validation, 1, "B", kwargs), (validation, 0, "A", kwargs),
                    (validation, 0, "B", {**kwargs, "stage_call_limit": 81920}),
                    (validation, 0, "B", {**kwargs, "horizon": 2}),
                    (validation, 0, "B", {"trial_id": "eval:0",
                                            "stage_call_limit": 81920, "stage_trial_prefix": "eval:"})):
                with self.subTest(target=target, seed=seed, mode=mode, options=options):
                    with self.assertRaises((ValueError, RuntimeError)):
                        session.run(target, seed, mode, **options)
            with self.assertRaises(RuntimeError):
                session.run(validation, 0, "B", **kwargs)
            self.assertEqual(ApprovedSession(approval, path).reserved, 0)
            with self.assertRaises(ValueError):
                session.run_pair(train, 0, "dfl-test", (lambda *_: 0, lambda *_: 0))
            with self.assertRaises(ValueError):
                session.run_continuation(train, 0, 0, 0)

    def test_multibudget_revalidation_requires_inherited_ledger_and_exact_scope(self):
        import dfl_stage1.runner as runner
        train, validation, test = "CCO", "CCN", "CCC"
        approval = {"budget": 128, "target_count": 200, "seeds": [0, 1],
                    "total_call_limit": 240000,
                    "targets": [train, validation, test] + [f"target-{i}" for i in range(197)]}
        split = {"train": [train], "validation": [validation], "test": [test]}
        with tempfile.TemporaryDirectory() as directory, patch.object(
                runner, "verify_assets", return_value={}), patch.object(
                runner, "_approved_stage_split", return_value=(split, approval)), patch.object(
                runner, "diagnostic_validation_targets", return_value=frozenset({validation})), patch.object(
                runner, "DIAGNOSTIC_ORIGINAL_LEDGER_SHA256", hashlib.sha256(b"origin\n").hexdigest()), patch.object(
                runner, "DIAGNOSTIC_ORIGINAL_LEDGER", Path(directory) / "origin.jsonl"), patch.object(
                runner, "MULTIBUDGET_LEDGER_NAME", "multi.jsonl"):
            (Path(directory) / "origin.jsonl").write_bytes(b"origin\n")
            path = Path(directory) / "multi.jsonl"
            session = ApprovedSession(approval, path)
            kwargs = {"trial_id": runner.MULTIBUDGET_TRIAL_ID,
                      "stage_call_limit": 2048, "stage_trial_prefix": runner.MULTIBUDGET_TRIAL_ID}
            for target, seed, mode, options in (
                    (train, 0, "B", kwargs), (test, 0, "C", kwargs),
                    (validation, 1, "B", kwargs), (validation, 0, "A", kwargs),
                    (validation, 0, "B", {**kwargs, "stage_call_limit": 81920}),
                    (validation, 0, "C", {**kwargs, "horizon": 2}),
                    (validation, 0, "B", {"trial_id": "eval:0", "stage_call_limit": 81920,
                                            "stage_trial_prefix": "eval:"})):
                with self.subTest(target=target, mode=mode), self.assertRaises((ValueError, RuntimeError)):
                    session.run(target, seed, mode, evaluator=lambda *_: 0, **options)
            with self.assertRaises(RuntimeError):
                session.run(validation, 0, "B", **kwargs)
            with self.assertRaises(FileExistsError):
                runner.prepare_multibudget_ledger(path)
            self.assertEqual(ApprovedSession(approval, path).reserved, 0)
            (Path(directory) / "origin.jsonl").write_bytes(b"altered\n")
            with self.assertRaisesRegex(RuntimeError, "Original ledger changed"):
                session.run(validation, 0, "B", **kwargs)
            self.assertEqual(ApprovedSession(approval, path).reserved, 0)
            with self.assertRaises(ValueError):
                session.run_pair(train, 0, "dfl-test", (lambda *_: 0, lambda *_: 0))
            with self.assertRaises(ValueError):
                session.run_continuation(train, 0, 0, 0)

    def test_stage_one_continuation_cannot_change_frozen_search_limits(self):
        train = "CCO"
        targets = [train] + [f"target-{i}" for i in range(199)]
        approval = {"budget": 128, "target_count": 200, "seeds": [0, 1],
                    "total_call_limit": 240000, "targets": targets}
        split = {"train": [train], "validation": [], "test": []}
        with tempfile.TemporaryDirectory() as directory, patch(
                "dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner._approved_stage_split", return_value=(split, approval)), patch(
                "dfl_stage1.runner.propose_target_split", return_value=(split, {})), patch(
                "dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit",
                    "target": train, "seed": 0, "mode": "B",
                    "frontiers": [{"reason": "horizon", "root_calls_at_capture": 1,
                                   "remaining_root_budget": 127, "lineage_states": [[0]],
                                   "molecules": [{"smiles": train}]}]}):
            session = ApprovedSession(approval, Path(directory) / "stage-one-labels.jsonl")
            session.run(train, 0, "B", trial_id="collect:0", collect_frontiers=True,
                        stage_trial_prefix="collect:", stage_call_limit=61440)
            with patch("dfl_stage1.runner._run_continuation") as execute:
                for options in ({"max_iterations": 1}, {"time_limit_seconds": 1}):
                    with self.subTest(options=options), self.assertRaisesRegex(ValueError, "frozen approved protocol"):
                        session.run_continuation(train, 1, 0, 0, **options)
                execute.assert_not_called()
            self.assertEqual(ApprovedSession(approval, session.ledger_path).reserved, 128)

    def test_approved_dfl_pair_restricts_split_and_durable_stage_allowance(self):
        train = "CCO"
        validation = "CCN"
        targets = [train, validation] + [f"target-{i}" for i in range(198)]
        approval = {"budget": 128, "target_count": 200, "seeds": [0, 1],
                    "total_call_limit": 240000, "targets": targets}
        with tempfile.TemporaryDirectory() as directory, patch(
                "dfl_stage1.runner.verify_assets", return_value={}), patch(
                "dfl_stage1.runner._approved_stage_split",
                return_value=({"train": [train], "validation": [validation]}, approval)):
            path = Path(directory) / "dfl-stage.jsonl"
            session = ApprovedSession(approval, path)
            for bad_target, trial_id in ((validation, "dfl-0-0"), (train, "other")):
                with self.assertRaisesRegex(ValueError, "frozen training split"):
                    session.run_pair(bad_target, 0, trial_id, [lambda *args: 0] * 2)
            with self.assertRaisesRegex(ValueError, "atomic run_pair"):
                session.run(train, 0, "D", evaluator=lambda *args: 0, trial_id="dfl-0-0:plus")
            for options in ({"horizon": 2}, {"max_iterations": 1}, {"time_limit_seconds": 1}):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "frozen approved search protocol"):
                    session.run_pair(train, 0, "dfl-0-0", [lambda *args: 0] * 2, **options)
            self.assertEqual(session.reserved, 0)
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit"}) as execute:
                for index in range(16):
                    ApprovedSession(approval, path).run_pair(
                        train, 0, f"dfl-0-{index}", [lambda *args: 0] * 2)
                self.assertEqual(execute.call_count, 32)
                with self.assertRaisesRegex(RuntimeError, "signal gate requires review"):
                    ApprovedSession(approval, path).run_pair(
                        train, 0, "dfl-0-16", [lambda *args: 0] * 2)
                self.assertEqual(execute.call_count, 32)
            reopened = ApprovedSession(approval, path)
            self.assertEqual((reopened.reserved, reopened.used), (4096, 32))
            self.assertGreater(approval["total_call_limit"] - reopened.reserved, 256)

    def test_pair_reservation_is_atomic_and_survives_fault(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "pair.jsonl"
            session = ApprovedSession(approval, path)
            with patch("dfl_stage1.runner._run_one", side_effect=lambda *args: {
                    "prediction_calls": 1, "solved": False, "stop_reason": "budget_exhausted"}) as run:
                plus, minus = session.run_pair("CCO", 7, "step-0", [lambda *args: 0, lambda *args: 0])
                self.assertEqual(run.call_count, 2)
                self.assertEqual((plus["aggregate_reserved_calls"], minus["aggregate_reserved_calls"]), (6, 6))
                with self.assertRaisesRegex(ValueError, "already ran"):
                    ApprovedSession(approval, path).run_pair("CCO", 7, "step-0", [lambda *args: 0] * 2)
            low_path = Path(directory) / "low.jsonl"
            low = ApprovedSession(approval, low_path)
            with patch("dfl_stage1.runner._run_one", return_value={"prediction_calls": 0, "solved": False, "stop_reason": "iteration_limit"}):
                low.run("CCO", 7, "B")
            with patch("dfl_stage1.runner._run_one") as run:
                with self.assertRaisesRegex(RuntimeError, "complete pair"):
                    low.run_pair("CCO", 7, "step-0", [lambda *args: 0] * 2)
                run.assert_not_called()
            fault_path = Path(directory) / "fault.jsonl"
            fault = ApprovedSession(approval, fault_path)
            with patch("dfl_stage1.runner._run_one", side_effect=RuntimeError("model failure")):
                with self.assertRaisesRegex(RuntimeError, "model failure"):
                    fault.run_pair("CCO", 7, "step-0", [lambda *args: 0] * 2)
            reopened = ApprovedSession(approval, fault_path)
            self.assertEqual(reopened.reserved, 6)
            self.assertEqual(len(reopened.pending), 2)
            with self.assertRaisesRegex(ValueError, "reserved"):
                reopened.run_pair("CCO", 7, "step-0", [lambda *args: 0] * 2)

    def test_pair_invalid_first_receipt_never_starts_second_arm(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "invalid-pair.jsonl"
            session = ApprovedSession(approval, path)
            with patch("dfl_stage1.runner._run_one", return_value={"prediction_calls": 1}) as run:
                with self.assertRaisesRegex(ValueError, "actual stock closure"):
                    session.run_pair("CCO", 7, "trial", [lambda *args: 0] * 2)
                self.assertEqual(run.call_count, 1)
            self.assertTrue(session.faulted)
            reopened = ApprovedSession(approval, path)
            self.assertEqual((reopened.used, reopened.reserved, len(reopened.pending)), (0, 6, 2))

    def test_invalid_stock_receipt_remains_unaccounted(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 3, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "invalid-single.jsonl"
            session = ApprovedSession(approval, path)
            with patch("dfl_stage1.runner._run_one", return_value={"prediction_calls": 1, "solved": 1, "stop_reason": "iteration_limit"}):
                with self.assertRaisesRegex(ValueError, "actual stock closure"):
                    session.run("CCO", 7, "B")
            self.assertTrue(session.faulted)
            reopened = ApprovedSession(approval, path)
            self.assertEqual((reopened.used, reopened.reserved, len(reopened.pending)), (0, 3, 1))

    def test_invalid_count_receipt_never_completes_reservation(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 3, "targets": ["CCO"]}
        for invalid in ({"budget_limit": 4}, {"remaining_budget": 3},
                        {"first_solution_calls": 1}, {"solved": True, "first_solution_calls": 2}):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as directory, patch(
                    "dfl_stage1.runner.verify_assets", return_value={}):
                session = ApprovedSession(approval, Path(directory) / "counts.jsonl")
                receipt = {"prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit",
                           "budget_limit": 3, "remaining_budget": 2, "first_solution_calls": None}
                receipt.update(invalid)
                with patch("dfl_stage1.runner._run_one", return_value=receipt):
                    with self.assertRaisesRegex(ValueError, "Root receipt .* mismatch"):
                        session.run("CCO", 7, "B")
                reopened = ApprovedSession(approval, session.ledger_path)
                self.assertEqual((reopened.used, reopened.reserved, len(reopened.pending)), (0, 3, 1))

    def test_feedback_session_uses_atomic_pair_and_stock_rewards(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "feedback.jsonl"
            session = ApprovedSession(approval, path)
            candidates = []
            def factory(theta):
                candidate = tuple(theta)
                candidates.append(candidate)
                return lambda *args: candidate
            def root(target, seed, budget, mode, horizon, evaluator, iterations, time_limit):
                self.assertEqual((target, seed, budget, mode), ("CCO", 7, 3, "D"))
                return {"prediction_calls": 2, "solved": evaluator(None, 0)[0] > 0,
                        "stop_reason": "first_solution"}
            feedback = SessionPairedFeedback(session, factory, 0.5, 0.1, 42)
            with patch("dfl_stage1.runner._run_one", side_effect=root) as run:
                updated, stats = feedback.step([0], [("CCO", 7)])
                self.assertEqual(run.call_count, 2)
            epsilon = feedback.pairs[0]["epsilon"][0]
            self.assertAlmostEqual(candidates[0][0], 0.5 * epsilon)
            self.assertAlmostEqual(candidates[1][0], -0.5 * epsilon)
            self.assertAlmostEqual(updated[0], 0.1 * feedback.pairs[0]["reward_difference"] * epsilon)
            self.assertEqual((stats["prediction_calls"], stats["reserved_calls"]), (4, 6))
            reopened = ApprovedSession(approval, path)
            self.assertEqual((reopened.used, reopened.reserved, len(reopened.receipts)), (4, 6, 2))
            with self.assertRaisesRegex(RuntimeError, "complete pair"):
                reopened.run_pair("CCO", 7, "another", [lambda *args: 0] * 2)

    def test_feedback_session_censors_timeout_and_reserves_missing_arm(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "censored.jsonl"
            session = ApprovedSession(approval, path)
            feedback = SessionPairedFeedback(session, lambda theta: lambda *args: 0.5, 0.5, 0.1, 42)
            with patch("dfl_stage1.runner._run_one", return_value={
                    "prediction_calls": 1, "solved": False, "stop_reason": "time_limit"}) as run:
                self.assertIsNone(feedback.pair([0], "CCO", 7))
                self.assertEqual(run.call_count, 1)
            self.assertTrue(feedback.pairs[0]["censored"])
            self.assertEqual((session.used, session.reserved), (1, 6))
            self.assertEqual(len(ApprovedSession(approval, path).pending), 1)

    def test_invalid_options_do_not_reserve_approved_budget(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 6, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            session = ApprovedSession(approval, Path(directory) / "options.jsonl")
            for options in ({"horizon": 0}, {"horizon": True},
                            {"max_iterations": -1}, {"max_iterations": True},
                            {"time_limit_seconds": -1}, {"time_limit_seconds": float("nan")}):
                with self.assertRaises(ValueError):
                    session.run("CCO", 7, "B", **options)
                with self.assertRaises(ValueError):
                    session.run_pair("CCO", 7, "pair", [lambda *args: 0] * 2, **options)
            for mode in ("C", "D"):
                with self.assertRaisesRegex(ValueError, "callable evaluator"):
                    session.run("CCO", 7, mode)
            reopened = ApprovedSession(approval, session.ledger_path)
            self.assertEqual(reopened.reserved, 0)
            self.assertEqual(reopened.pending, set())

    def test_ledger_rejects_contract_change_and_incomplete_event(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 3, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "ledger.jsonl"
            ApprovedSession(approval, path)
            with self.assertRaisesRegex(RuntimeError, "contract"):
                ApprovedSession({**approval, "total_call_limit": 4}, path)
            with path.open("ab") as stream:
                stream.write(b'{"type":"reserve"')
            with self.assertRaisesRegex(RuntimeError, "Incomplete ledger"):
                ApprovedSession(approval, path)

    def test_ledger_rejects_complete_invalid_result_receipts(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 3, "targets": ["CCO"]}
        original = {"prediction_calls": 1, "solved": False,
                    "stop_reason": "iteration_limit", "target": "CCO", "seed": 7, "mode": "B"}
        mutations = (
            {"solved": 1}, {"stop_reason": ""}, {"trial_id": "other"},
            {"aggregate_prediction_calls": 0}, {"aggregate_reserved_calls": 0},
            {"aggregate_call_limit": 300}, {"target": "CO"}, {"seed": 8}, {"mode": "C"},
            {"budget_limit": 4}, {"remaining_budget": 3},
            {"first_solution_calls": 1}, {"solved": True, "first_solution_calls": 2},
        )
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            for index, mutation in enumerate(mutations):
                with self.subTest(mutation=mutation):
                    path = Path(directory) / f"invalid-{index}.jsonl"
                    session = ApprovedSession(approval, path)
                    with patch("dfl_stage1.runner._run_one", return_value=original.copy()):
                        session.run("CCO", 7, "B")
                    events = [json.loads(line) for line in path.read_text().splitlines()]
                    events[-1]["receipt"].update(mutation)
                    path.write_text("".join(json.dumps(event) + "\n" for event in events))
                    with self.assertRaisesRegex(RuntimeError, "Invalid ledger root receipt"):
                        ApprovedSession(approval, path)

    def test_concurrent_sessions_cannot_oversubscribe(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 3, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            path = Path(directory) / "ledger.jsonl"
            sessions = [ApprovedSession(approval, path) for _ in range(2)]
            with patch("dfl_stage1.runner._run_one", return_value={"prediction_calls": 1, "solved": False, "stop_reason": "iteration_limit"}):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    outcomes = []
                    futures = [pool.submit(session.run, "CCO", 7, mode, evaluator=lambda *args: 0)
                               for session, mode in zip(sessions, ("B", "C"))]
                    for future in futures:
                        try:
                            outcomes.append(future.result())
                        except RuntimeError as exc:
                            self.assertIn("Insufficient aggregate allowance", str(exc))
            self.assertEqual(len(outcomes), 1)
            self.assertEqual(ApprovedSession(approval, path).reserved, 3)

    def test_approval_snapshot_cannot_be_changed_after_session_creation(self):
        approval = {"budget": 3, "target_count": 1, "seeds": [7],
                    "total_call_limit": 3, "targets": ["CCO"]}
        with tempfile.TemporaryDirectory() as directory, patch("dfl_stage1.runner.verify_assets", return_value={}):
            session = ApprovedSession(approval, Path(directory) / "ledger.jsonl")
            approval["budget"] = 300
            approval["targets"].append("CO")
            approval["seeds"].append(8)
            self.assertEqual(session.approval["budget"], 3)
            with self.assertRaisesRegex(ValueError, "outside approved"):
                session.run("CO", 8, "B")

    def test_paired_comparison_tracks_censoring_cost_and_first_solution(self):
        protocol = {"mode": "C", "budget_limit": 5, "horizon": 2, "stock": "stock"}
        def receipt(target, seed, mode, solved, calls, stop):
            return {"target": target, "seed": seed, "mode": mode, "trial_id": "baseline",
                    "protocol": {**protocol, "mode": mode}, "asset_sha256": {"model": "frozen"},
                    "solved": solved, "prediction_calls": calls,
                    "first_solution_calls": calls if solved else None, "stop_reason": stop}
        rows = [receipt("A", 1, "C", False, 5, "budget_exhausted"),
                receipt("A", 1, "D", True, 2, "first_solution"),
                receipt("A", 2, "C", False, 3, "time_limit"),
                receipt("A", 2, "D", False, 5, "budget_exhausted")]
        summary = compare_paired_roots(rows, ["A"], [1, 2])
        self.assertEqual((summary["usable_pairs"], summary["censored_pairs"],
                          summary["paired_success_difference"]), (1, 1, 1))
        self.assertEqual(summary["prediction_calls"], {"C": 8, "D": 7})
        self.assertEqual(summary["pairs"][0]["C"]["first_solution_calls"], None)
        self.assertIsNone(summary["pairs"][1]["success_difference"])
        for modified in ([rows[0], rows[1], rows[2]],
                         [*rows, rows[0]],
                         [rows[0], {**rows[1], "protocol": {**protocol, "mode": "D", "horizon": 3}}, *rows[2:]],
                         [rows[0], {**rows[1], "asset_sha256": {"model": "other"}}, *rows[2:]],
                         [rows[0], {**rows[1], "first_solution_calls": 4}, *rows[2:]],
                         [*rows[:2], {**rows[2], "protocol": {**protocol, "horizon": 3}},
                          {**rows[3], "protocol": {**protocol, "mode": "D", "horizon": 3}}]):
            with self.assertRaises(ValueError):
                compare_paired_roots(modified, ["A"], [1, 2])

    def test_approval_reserves_all_root_calls(self):
        args = (3, 2, [11, 12], 12, ["A", "B"])
        validate_approval(*args)
        with self.assertRaises(ValueError):
            validate_approval(3, 2, [11, 12], 11, ["A", "B"])
        with self.assertRaises(ValueError):
            validate_approval(3, 2, [11, 11], 12, ["A", "B"])
        with self.assertRaises(ValueError):
            validate_approval(3, 2, [11, 12], 12, ["A", "A"])


class BudgetTests(unittest.TestCase):
    def test_budget_validation_and_boundaries(self):
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                PredictionBudget(value)
        b = PredictionBudget(0)
        with self.assertRaises(PredictionBudgetExhausted):
            b.charge()
        self.assertEqual(b.used, 0)
        b = PredictionBudget(1)
        b.charge()
        with self.assertRaises(PredictionBudgetExhausted):
            b.charge()
        self.assertEqual((b.used, b.remaining), (1, 0))

    def test_predict_shape_repeat_and_zero(self):
        obj = strategy(PredictionBudget(2))
        for _ in range(2):
            self.assertEqual(obj._predict("same", obj.model), [0.2, 0.8])
        with self.assertRaises(PredictionBudgetExhausted):
            obj._predict("same", obj.model)
        self.assertEqual(obj.model.predict.call_count, 2)
        zero = strategy(PredictionBudget(0))
        with self.assertRaises(PredictionBudgetExhausted):
            zero._predict("x", zero.model)
        zero.model.predict.assert_not_called()

    def test_fingerprint_failure_free_model_failure_charged(self):
        obj = strategy(PredictionBudget(2))
        with patch("dfl_stage1.policy._make_fingerprint", side_effect=ValueError("fp")):
            with self.assertRaises(ValueError):
                obj._predict("x", obj.model)
        self.assertEqual(obj.budget.used, 0)
        obj.model.predict.side_effect = RuntimeError("model")
        with self.assertRaises(RuntimeError):
            obj._predict("x", obj.model)
        self.assertEqual(obj.budget.used, 1)

    def test_multi_molecule_atomic_and_retry_not_cached(self):
        b = PredictionBudget(1)
        obj = strategy(b)
        cfg = config(obj)
        tree = BudgetedSearchTree(cfg, b)
        node = AtomicNode(MctsState([Mol("a"), Mol("b")], cfg), tree, cfg)
        tree.root = node
        before = node.children_view()
        for _ in range(2):
            with self.assertRaises(PredictionBudgetExhausted):
                node.expand()
            self.assertEqual(node.children_view(), before)
            self.assertFalse(node.is_expanded)
            self.assertTrue(node.is_expandable)
        self.assertEqual(b.used, 1)
        self.assertEqual(obj.model.predict.call_count, 1)
        self.assertEqual(tree.profiling["expansion_calls"], 0)

    def test_successful_multi_molecule_counts_predictions_not_expansions(self):
        b = PredictionBudget(3)
        obj = strategy(b)
        cfg = config(obj)
        tree = BudgetedSearchTree(cfg, b)
        tree.root = AtomicNode(MctsState([Mol("a"), Mol("a")], cfg), tree, cfg)
        tree.root.expand()
        self.assertEqual(b.used, 2)
        self.assertEqual(tree.profiling["expansion_calls"], 1)
        self.assertFalse(tree.root.is_expandable)


class SearchTests(unittest.TestCase):
    def tree(self, mode="B", horizon=1, evaluator=None, budget=10, cfg=None):
        cfg = cfg or config()
        tree = BudgetedSearchTree(cfg, PredictionBudget(budget), "root", mode, horizon, evaluator)
        return tree, cfg

    def child(self, tree, cfg, name="child", depth=0, solved=False):
        mol = Mol(name, depth)
        if solved:
            cfg.stock.add(mol)
        return AtomicNode(MctsState([mol], cfg), tree, cfg, tree.root)

    def test_subclass_propagation_and_first_solution_during_creation(self):
        tree, cfg = self.tree()
        self.assertIsInstance(tree.root, AtomicNode)
        solved = Mol("stock")
        cfg.stock.add(solved)
        tree.root._children_actions = [Mock()]
        tree.root._children_values = [0.5]
        tree.root._children_priors = [0.5]
        tree.root._children_visitations = [1]
        tree.root._children = [None]
        tree.budget.charge()
        tree._graph = object()
        nodes = tree.root._create_children_nodes([MctsState([solved], cfg)], 0)
        self.assertIsInstance(nodes[0], AtomicNode)
        self.assertEqual(tree.first_solution_calls, 1)
        self.assertIsNone(tree._graph)

    def test_horizon_and_terminal_precedence(self):
        evaluator = Mock(return_value=0.37)
        tree, cfg = self.tree("C", evaluator=evaluator)
        child = self.child(tree, cfg)
        def expand():
            attach(tree.root, child)
        tree.root.expand = Mock(side_effect=expand)
        tree.one_iteration()
        evaluator.assert_called_once_with(child, 10)
        self.assertEqual(tree.last_iteration, "horizon")
        self.assertEqual(tree.value_calls, 1)
        self.assertGreaterEqual(tree.value_seconds, 0)
        self.assertAlmostEqual(tree.root._children_values[0], 0.77)
        self.assertEqual(tree.root._children_visitations, [2])
        self.assertFalse(child.is_expanded)
        for solved, depth, expected in ((True, 0, 1), (False, 3, 0)):
            tree, cfg = self.tree("D", evaluator=Mock(side_effect=AssertionError("terminal evaluated")))
            child = self.child(tree, cfg, depth=depth, solved=solved)
            tree.root.expand = Mock(side_effect=lambda: attach(tree.root, child))
            tree.one_iteration()
            self.assertEqual(tree.value_calls, 0)
            self.assertEqual(tree.root._children_values[0], 0.4 + expected)

    def test_invalid_value_never_backpropagates(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1, True, "0.5"):
            with self.subTest(value=value):
                tree, cfg = self.tree("C", evaluator=Mock(return_value=value))
                child = self.child(tree, cfg)
                tree.root.expand = Mock(side_effect=lambda: attach(tree.root, child))
                tree.backpropagate = Mock()
                with self.assertRaisesRegex(ValueError, "finite probability"):
                    tree.run(1)
                tree.backpropagate.assert_not_called()
                self.assertEqual(tree.value_calls, 1)
                self.assertEqual(tree.stop_reason, "error")

    def test_horizon_two_counts_completed_expansions(self):
        evaluator = Mock(return_value=0.2)
        tree, cfg = self.tree("D", horizon=2, evaluator=evaluator)
        child = self.child(tree, cfg)
        grandchild = self.child(tree, cfg, "grandchild")
        grandchild._parent = child
        tree.root.expand = Mock(side_effect=lambda: attach(tree.root, child))
        child.expand = Mock(side_effect=lambda: attach(child, grandchild))
        tree.one_iteration()
        self.assertEqual(tree.root.expand.call_count, 1)
        self.assertEqual(child.expand.call_count, 1)
        evaluator.assert_called_once_with(grandchild, 10)

    def test_solved_root_zero_budget(self):
        tree, cfg = self.tree(budget=0)
        cfg.stock.add(tree.root.state.mols[0])
        tree.root = AtomicNode(MctsState(tree.root.state.mols, cfg), tree, cfg)
        receipt = tree.run(2)
        self.assertTrue(receipt["solved"])
        self.assertEqual(receipt["first_solution_calls"], 0)
        self.assertEqual(receipt["prediction_calls"], 0)
        self.assertEqual(receipt["stop_reason"], "first_solution")

    def test_and_semantics_and_depth_boundary(self):
        a, b = Mol("a"), Mol("b")
        cfg = config(stock=[a])
        state = MctsState([a, b], cfg)
        self.assertFalse(state.is_solved)
        self.assertEqual(state.expandable_mols, [b])
        self.assertFalse(MctsState([Mol("x", 2)], cfg).is_terminal)
        self.assertTrue(MctsState([Mol("x", 3)], cfg).is_terminal)
        cfg.stock.add(b)
        self.assertTrue(MctsState([a, b], cfg).is_solved)

    def test_dead_end_and_original_score(self):
        for mode in ("A", "B"):
            tree, cfg = self.tree(mode)
            child = self.child(tree, cfg)
            attach(tree.root, child)
            expected = child.state.score if mode == "A" else 0
            tree.one_iteration()
            self.assertAlmostEqual(tree.root._children_values[0], 0.4 + expected)
            self.assertEqual(tree.last_iteration, "terminal_failure")

    def test_original_full_rollout_ignores_horizon(self):
        tree, cfg = self.tree("A", horizon=1)
        child = self.child(tree, cfg)
        tree.root.expand = Mock(side_effect=lambda: attach(tree.root, child))
        tree.one_iteration()
        self.assertFalse(child.is_expandable)
        self.assertEqual(tree.last_iteration, "terminal_failure")
        self.assertAlmostEqual(tree.root._children_values[0], 0.4 + child.state.score)

    def test_exhaustion_no_backpropagation_and_graph_invalidation(self):
        for mode in ("A", "B", "C", "D"):
            obj = strategy(PredictionBudget(0))
            cfg = config(obj)
            tree = BudgetedSearchTree(cfg, obj.budget, "root", mode, evaluator=Mock(return_value=0.2))
            child = self.child(tree, cfg)
            attach(tree.root, child)
            tree.backpropagate = Mock()
            tree._graph = object()
            receipt = tree.run(2)
            tree.backpropagate.assert_not_called()
            self.assertEqual(tree.root._children_visitations, [1])
            self.assertEqual(tree.root._children_values, [0.4])
            self.assertEqual(receipt["stop_reason"], "budget_exhausted")
            self.assertFalse(receipt["solved"])
            self.assertIsNone(tree._graph)
            self.assertFalse(child.is_expanded)

    def test_select_leaf_instantiates_solution_records_first_call(self):
        tree, cfg = self.tree()
        tree.budget.charge()
        root = tree.root
        root.is_expanded = True
        def select():
            child = self.child(tree, cfg, solved=True)
            attach(root, child)
            return child
        root.promising_child = Mock(side_effect=select)
        receipt = tree.run(3)
        self.assertEqual(receipt["first_solution_calls"], 1)
        self.assertEqual(receipt["stop_reason"], "first_solution")

    def test_model_error_not_budget_and_atomic(self):
        obj = strategy(PredictionBudget(2))
        obj.model.predict.side_effect = RuntimeError("failed prediction")
        cfg = config(obj)
        tree = BudgetedSearchTree(cfg, obj.budget, "root")
        tree.backpropagate = Mock()
        with self.assertRaises(RuntimeError):
            tree.run(1)
        self.assertEqual(tree.stop_reason, "error")
        self.assertEqual(obj.budget.used, 1)
        self.assertFalse(tree.root.is_expanded)
        tree.backpropagate.assert_not_called()

    def test_all_filtered_terminal_is_not_evaluated(self):
        tree, cfg = self.tree("C", evaluator=Mock(side_effect=AssertionError("evaluated")))
        tree.root.expand = Mock(side_effect=lambda: setattr(tree.root, "is_expanded", True))
        def no_child():
            tree.root.is_expandable = False
            tree.root.is_expanded = False
            return None
        tree.root.promising_child = Mock(side_effect=no_child)
        tree.one_iteration()
        self.assertEqual(tree.last_iteration, "terminal_failure")

    def test_first_solution_in_unselected_outcome_stops_without_prediction(self):
        tree, cfg = self.tree("A")
        unsolved = self.child(tree, cfg)
        def expand():
            attach(tree.root, unsolved)
        tree.root.expand = Mock(side_effect=expand)
        def choose():
            solved = self.child(tree, cfg, "solved", solved=True)
            tree.root._children.append(solved)
            tree.root._children_actions.append(Mock())
            tree.root._children_priors.append(0.5)
            tree.root._children_values.append(0.5)
            tree.root._children_visitations.append(1)
            return unsolved
        def expand_with_choice():
            attach(tree.root, unsolved)
            tree.root.promising_child = Mock(side_effect=choose)
        tree.root.expand = Mock(side_effect=expand_with_choice)
        receipt = tree.run(2)
        self.assertEqual(receipt["stop_reason"], "first_solution")
        self.assertFalse(unsolved.is_expanded)
        self.assertEqual(receipt["prediction_calls"], 0)

    def test_partial_multi_molecule_abort_no_false_zero(self):
        obj = strategy(PredictionBudget(1))
        cfg = config(obj)
        tree = BudgetedSearchTree(cfg, obj.budget, "root")
        child = AtomicNode(MctsState([Mol("a"), Mol("b")], cfg), tree, cfg, tree.root)
        attach(tree.root, child)
        tree.backpropagate = Mock()
        receipt = tree.run(3)
        self.assertEqual(receipt["prediction_calls"], 1)
        self.assertEqual(receipt["stop_reason"], "budget_exhausted")
        tree.backpropagate.assert_not_called()
        self.assertEqual(child.children_view()["actions"], [])
        self.assertFalse(child.is_expanded)
        self.assertTrue(child.is_expandable)

    def test_b_uses_original_heuristic_at_nonterminal_cutoff(self):
        tree, cfg = self.tree("B")
        child = self.child(tree, cfg)
        tree.root.expand = Mock(side_effect=lambda: attach(tree.root, child))
        tree.one_iteration()
        self.assertEqual(tree.last_iteration, "horizon")
        self.assertAlmostEqual(tree.root._children_values[0], 0.4 + child.state.score)

    def test_evaluator_receives_ancestor_context_and_multiplicity(self):
        evaluator = Mock(return_value=0.3)
        tree, cfg = self.tree("C", evaluator=evaluator)
        a = Mol("same", 1)
        child = AtomicNode(MctsState([a, a], cfg), tree, cfg, tree.root)
        tree.root.expand = Mock(side_effect=lambda: attach(tree.root, child))
        tree.one_iteration()
        node, remaining = evaluator.call_args[0]
        self.assertIs(node, child)
        self.assertEqual(len(node.state.mols), 2)
        self.assertEqual(node.blacklist, {"root", "same"})
        self.assertIs(node.parent, tree.root)
        self.assertEqual(remaining, 10)

    def test_zero_time_limit_is_separate_from_budget(self):
        obj = strategy(PredictionBudget(3))
        tree = BudgetedSearchTree(config(obj), obj.budget, "root")
        tree.backpropagate = Mock()
        receipt = tree.run(2, time_limit_seconds=0)
        self.assertEqual(receipt["stop_reason"], "time_limit")
        self.assertTrue(receipt["time_limit_reached"])
        self.assertEqual(receipt["remaining_budget"], 3)
        obj.model.predict.assert_not_called()
        tree.backpropagate.assert_not_called()

    def test_time_expiry_mid_expansion_rolls_back(self):
        obj = strategy(PredictionBudget(3))
        cfg = config(obj)
        tree = BudgetedSearchTree(cfg, obj.budget)
        tree.root = AtomicNode(MctsState([Mol("a"), Mol("b")], cfg), tree, cfg)
        tree.backpropagate = Mock()
        with patch("dfl_stage1.search.monotonic", return_value=0), patch(
                "dfl_stage1.budget.monotonic", side_effect=[0, 0, 0, 2]):
            receipt = tree.run(2, time_limit_seconds=1)
        self.assertEqual(receipt["stop_reason"], "time_limit")
        self.assertEqual(receipt["prediction_calls"], 1)
        self.assertEqual(receipt["remaining_budget"], 2)
        self.assertFalse(tree.root.is_expanded)
        self.assertEqual(tree.root.children_view()["actions"], [])
        tree.backpropagate.assert_not_called()

    def test_time_expiry_during_evaluation_has_no_backup(self):
        clock = [0]
        def evaluate(node, remaining):
            clock[0] = 2
            return 0.9
        tree, cfg = self.tree("C", evaluator=evaluate)
        child = self.child(tree, cfg)
        tree.root.expand = Mock(side_effect=lambda: attach(tree.root, child))
        tree.backpropagate = Mock()
        with patch("dfl_stage1.search.monotonic", return_value=0), patch(
                "dfl_stage1.budget.monotonic", side_effect=lambda: clock[0]):
            receipt = tree.run(2, time_limit_seconds=1)
        self.assertEqual(receipt["stop_reason"], "time_limit")
        self.assertEqual(receipt["value_calls"], 1)
        self.assertGreaterEqual(receipt["value_seconds"], 0)
        tree.backpropagate.assert_not_called()

    def test_solution_observed_at_timeout_preserves_time_stop(self):
        clock = [0]
        tree, cfg = self.tree()
        def expand():
            solved = self.child(tree, cfg, solved=True)
            attach(tree.root, solved)
            clock[0] = 2
        tree.root.expand = Mock(side_effect=expand)
        tree.backpropagate = Mock()
        with patch("dfl_stage1.search.monotonic", return_value=0), patch(
                "dfl_stage1.budget.monotonic", side_effect=lambda: clock[0]):
            receipt = tree.run(2, time_limit_seconds=1)
        self.assertTrue(receipt["solved"])
        self.assertEqual(receipt["stop_reason"], "time_limit")
        self.assertTrue(receipt["time_limit_reached"])
        tree.backpropagate.assert_not_called()

    def test_time_expiry_after_iteration_not_misclassified_as_iteration_limit(self):
        tree, _ = self.tree()
        clock = [0]
        def iteration():
            clock[0] = 2
        tree.one_iteration = Mock(side_effect=iteration)
        with patch("dfl_stage1.search.monotonic", return_value=0), patch(
                "dfl_stage1.budget.monotonic", side_effect=lambda: clock[0]):
            receipt = tree.run(1, time_limit_seconds=1)
        self.assertEqual(receipt["stop_reason"], "time_limit")
        self.assertEqual(receipt["prediction_calls"], 0)

    def test_time_limit_validation(self):
        tree, _ = self.tree()
        for value in (-1, True, float("nan"), float("inf"), "1"):
            with self.assertRaises(ValueError):
                tree.run(1, time_limit_seconds=value)

    def test_bad_configuration(self):
        for kwargs in ({"mode": "X"}, {"horizon": 0}, {"horizon": True}, {"mode": "C"}):
            with self.assertRaises(ValueError):
                BudgetedSearchTree(config(), PredictionBudget(0), **kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
