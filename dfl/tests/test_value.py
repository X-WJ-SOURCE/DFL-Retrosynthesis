import math
from pathlib import Path
import sys
import types
import unittest
import tempfile
import json
import hashlib
from unittest.mock import patch

import torch
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfl_stage1.value import (CalibratedValue, FrontierValueNetwork, frontier_features,
                              calibration_features, supervised_loss, freeze_baseline,
                              supervised_examples, fit_supervised_baseline)


class Molecule:
    def __init__(self, key, depth):
        self.inchi_key = key
        self.transform = depth
        self.fingerprint = Mock(side_effect=lambda radius, nbits: [radius] * nbits)


def node(molecules, stock=(), ancestors=()):
    flags = [mol.inchi_key in stock for mol in molecules]
    parent_mols = [Molecule(key, 0) for key in sorted(ancestors)]
    parent = (types.SimpleNamespace(blacklist=set(ancestors), parent=None,
              state=types.SimpleNamespace(expandable_mols=parent_mols)) if ancestors else None)
    return types.SimpleNamespace(
        state=types.SimpleNamespace(mols=molecules, in_stock_list=flags),
        parent=parent,
        blacklist=set(ancestors) | {mol.inchi_key for mol, stocked in zip(molecules, flags) if not stocked},
        _config=types.SimpleNamespace(max_transforms=10))


class ValueTests(unittest.TestCase):
    def test_passive_decision_trace_preserves_selection_rng_and_budget(self):
        import numpy as np
        from dfl_stage1.search import AtomicNode
        from dfl_stage1.budget import PredictionBudget

        def run(enabled):
            tree = types.SimpleNamespace(collect_decisions=enabled, decisions=[],
                                         iterations=7, budget=PredictionBudget(10))
            parent = object.__new__(AtomicNode)
            parent.tree = tree
            parent._parent = None
            parent._config = types.SimpleNamespace(C=1.4)
            children = [node([Molecule('a', 1)]), node([Molecule('b', 1)])]
            parent._children = children
            parent._children_actions = [None, None]
            parent._children_priors = [0.5, 0.5]
            parent._children_values = [0.5, 0.5]
            parent._children_visitations = [1, 1]
            selected = [children.index(parent.promising_child()) for _ in range(12)]
            return selected, np.random.get_state(), tree

        original_rng = np.random.get_state()
        try:
            np.random.seed(124)
            off, off_rng, off_tree = run(False)
            np.random.seed(124)
            on, on_rng, on_tree = run(True)
        finally:
            np.random.set_state(original_rng)
        self.assertEqual(off, on)
        self.assertEqual(off_rng[0], on_rng[0])
        self.assertTrue(np.array_equal(off_rng[1], on_rng[1]))
        self.assertEqual(off_rng[2:], on_rng[2:])
        self.assertEqual((off_tree.budget.used, on_tree.budget.used), (0, 0))
        self.assertEqual(off_tree.decisions, [])
        self.assertEqual(len(on_tree.decisions), 12)
        self.assertEqual([record['selected_slot'] for record in on_tree.decisions], on)
        for record in on_tree.decisions:
            self.assertEqual(record['status'], 'returned')
            self.assertEqual(record['parent_path'], [])
            self.assertEqual(record['prediction_calls'], 0)
            self.assertEqual(len(record['candidates']), 2)
            self.assertEqual(record['candidates'][0]['q'], 0.5)

    def test_candidate_capture_preserves_real_selection_chain(self):
        import random
        import numpy as np
        from dfl_stage1.search import AtomicNode, BudgetedSearchTree
        from dfl_stage1.budget import PredictionBudget

        def run(enabled):
            tree = types.SimpleNamespace(collect_decisions=enabled, decisions=[],
                collect_candidate_group=enabled, candidate_group=None,
                iterations=7, budget=PredictionBudget(128))
            tree.capture_candidate_group = types.MethodType(
                BudgetedSearchTree.capture_candidate_group, tree)
            tree._snapshot_frontier = types.MethodType(
                BudgetedSearchTree._snapshot_frontier, tree)
            parent = object.__new__(AtomicNode)
            parent.tree = tree
            parent._parent = None
            parent._config = types.SimpleNamespace(C=1.4)
            root_mol = Molecule('root', 0)
            root_mol.smiles, root_mol.parent = 'C', None
            parent._state = types.SimpleNamespace(mols=[root_mol])
            children = []
            for key, smiles in [('a', 'N'), ('b', 'S')]:
                mol = Molecule(key, 1)
                mol.smiles, mol.parent = smiles, root_mol
                child = node([mol])
                child.parent = parent
                child.state.score = 0.5
                child.is_terminal = lambda: False
                children.append(child)
            parent._children = children
            parent._children_actions = [None, None]
            parent._children_priors = [0.5, 0.5]
            parent._children_values = [0.5, 0.5]
            parent._children_visitations = [1, 1]
            choices = [children.index(parent.promising_child()) for _ in range(12)]
            return choices, np.random.get_state(), random.getstate(), tree, (
                parent._children_values[:], parent._children_visitations[:])

        numpy_rng, python_rng = np.random.get_state(), random.getstate()
        try:
            np.random.seed(124)
            random.seed(124)
            off = run(False)
            np.random.seed(124)
            random.seed(124)
            on = run(True)
        finally:
            np.random.set_state(numpy_rng)
            random.setstate(python_rng)
        self.assertEqual(off[0], on[0])
        self.assertEqual(off[1][0], on[1][0])
        self.assertTrue(np.array_equal(off[1][1], on[1][1]))
        self.assertEqual(off[1][2:], on[1][2:])
        self.assertEqual(off[2], on[2])
        self.assertEqual(off[4], on[4])
        self.assertIsNone(off[3].candidate_group)
        group = on[3].candidate_group
        self.assertEqual(group['decision'], 0)
        self.assertEqual([c['slot'] for c in group['candidates']], [0, 1])
        self.assertEqual([c['snapshot']['molecules'][-1]['smiles']
                          for c in group['candidates']], ['N', 'S'])
        self.assertEqual(len(on[3].decisions), 12)
        self.assertEqual([r['returned_slot'] for r in on[3].decisions], on[0])
        self.assertEqual((off[3].budget.used, on[3].budget.used), (0, 0))

    def test_passive_trace_preserves_rejection_and_exception(self):
        from dfl_stage1.search import AtomicNode
        from dfl_stage1.budget import PredictionBudget

        for fails in (False, True):
            with self.subTest(exception=fails):
                parent = object.__new__(AtomicNode)
                parent.tree = types.SimpleNamespace(collect_decisions=True,
                    decisions=[], iterations=0, budget=PredictionBudget(10))
                parent._parent = None
                parent._config = types.SimpleNamespace(C=1.4)
                parent._children = [None]
                parent._children_priors = [1.0]
                parent._children_values = [0.5]
                parent._children_visitations = [1]
                reaction = Mock(unqueried=False)
                parent._children_actions = [reaction]
                if fails:
                    error = RuntimeError('人工反应异常')
                    parent._check_child_reaction = Mock(side_effect=error)
                    with self.assertRaises(RuntimeError) as caught:
                        parent._select_child(0)
                    self.assertIs(caught.exception, error)
                    status = 'exception'
                    self.assertEqual(parent._children_values, [0.5])
                else:
                    parent._check_child_reaction = Mock(return_value=False)
                    self.assertIsNone(parent._select_child(0))
                    status = 'rejected'
                    self.assertEqual(parent._children_values, [-1e6])
                record = parent.tree.decisions[0]
                self.assertEqual(record['status'], status)
                self.assertEqual(record['candidates'][0]['value_sum'], 0.5)
                self.assertFalse(record['candidates'][0]['instantiated'])
                self.assertEqual(parent.tree.budget.used, 0)
                reaction.reactants.assert_not_called()

    def test_trace_multiple_outcomes_preserves_python_random_choice(self):
        import random
        from dfl_stage1.search import AtomicNode
        from dfl_stage1.budget import PredictionBudget

        def run(enabled):
            parent = object.__new__(AtomicNode)
            parent.tree = types.SimpleNamespace(collect_decisions=enabled,
                decisions=[], iterations=0, budget=PredictionBudget(10))
            parent._parent = None
            parent._config = types.SimpleNamespace(C=1.4)
            parent._state = types.SimpleNamespace(mols=[])
            parent._children = [None]
            parent._children_priors = [1.0]
            parent._children_values = [0.5]
            parent._children_visitations = [1]
            parent._children_actions = [types.SimpleNamespace(unqueried=False,
                mol=None, reactants=[[], []])]
            parent._check_child_reaction = Mock(return_value=True)
            children = [object(), object()]

            def create(states, slot):
                parent._children = children[:]
                return children

            parent._create_children_nodes = Mock(side_effect=create)
            with patch('aizynthfinder.search.mcts.node.MctsState',
                       side_effect=lambda mols, config: mols):
                child = parent._select_child(0)
            self.assertEqual(parent._create_children_nodes.call_count, 1)
            return children.index(child), random.getstate(), parent.tree

        original_rng = random.getstate()
        try:
            random.seed(124)
            off, off_rng, off_tree = run(False)
            random.seed(124)
            on, on_rng, on_tree = run(True)
        finally:
            random.setstate(original_rng)
        self.assertEqual(off, on)
        self.assertEqual(off_rng, on_rng)
        self.assertEqual(off_tree.decisions, [])
        record = on_tree.decisions[0]
        self.assertEqual(record['selected_slot'], 0)
        self.assertEqual(record['returned_slot'], on)
        self.assertEqual(len(record['candidates']), 1)
        self.assertFalse(record['candidates'][0]['instantiated'])
        self.assertEqual((off_tree.budget.used, on_tree.budget.used), (0, 0))

    def test_candidate_group_is_first_eligible_and_bounded(self):
        from dfl_stage1.search import BudgetedSearchTree
        from dfl_stage1.budget import PredictionBudget
        tree = object.__new__(BudgetedSearchTree)
        tree.candidate_group = None
        tree.iterations = 3
        tree.budget = PredictionBudget(128)
        tree._snapshot_frontier = Mock(side_effect=lambda child: {'marker': child.marker})
        children = [types.SimpleNamespace(marker=i, state=types.SimpleNamespace(score=0.5),
                    is_terminal=Mock(return_value=False)) for i in range(6)]
        terminal = types.SimpleNamespace(is_terminal=Mock(return_value=True))
        decision = {'decision': 7, 'parent_path': [1]}
        parent = types.SimpleNamespace(_children=[None, terminal, children[0]])
        tree.capture_candidate_group(parent, decision)
        self.assertIsNone(tree.candidate_group)
        tree._snapshot_frontier.assert_not_called()
        parent._children = [None, terminal] + children
        tree.capture_candidate_group(parent, decision)
        group = tree.candidate_group
        self.assertEqual(group['decision'], 7)
        self.assertEqual(group['parent_path'], [1])
        self.assertEqual([item['slot'] for item in group['candidates']], [2, 3, 4, 5])
        self.assertEqual([item['snapshot']['marker'] for item in group['candidates']], [0, 1, 2, 3])
        self.assertEqual(tree._snapshot_frontier.call_count, 4)
        tree.capture_candidate_group(parent, {'decision': 8, 'parent_path': []})
        self.assertIs(tree.candidate_group, group)
        self.assertEqual(tree._snapshot_frontier.call_count, 4)
        self.assertEqual(tree.budget.used, 0)

    def test_complete_frontier_multiplicity_and_depth(self):
        a, b = Molecule('a', 3), Molecule('b', 9)
        parent = node([a, a, b], stock={'b'}, ancestors={'root'})
        features = frontier_features(parent, 7, fingerprint_bits=8)
        self.assertEqual(features['frontier_size'], 3)
        self.assertEqual(features['unsolved_count'], 2)
        self.assertEqual([row['depth_remaining'] for row in features['molecules']], [7, 7, 1])
        self.assertEqual([row['in_stock'] for row in features['molecules']], [False, False, True])
        self.assertEqual(features['ancestor_keys'], frozenset({'root'}))
        self.assertEqual(len(features['ancestor_fingerprints']), 1)
        self.assertEqual(a.fingerprint.call_count, 2)
        self.assertEqual(b.fingerprint.call_count, 1)
        self.assertEqual(calibration_features(features, 10)[0], 2 / 3)
        self.assertFalse(any(row['ancestor_blacklisted'] for row in features['molecules']))
        a.fingerprint.assert_called_with(radius=2, nbits=8)

    def test_zero_theta_exact_and_state_dependent_shift(self):
        model = Mock(return_value=0.3)
        instance = node([Molecule('x', 1)])
        baseline = CalibratedValue(model, 10)
        self.assertEqual(baseline(instance, 2), 0.3)
        self.assertEqual(model.call_count, 1)
        shifted = CalibratedValue(model, 10, (0, 2, 0, 0))
        self.assertNotEqual(shifted(instance, 2), shifted(instance, 9))
        self.assertGreater(shifted(instance, 9), baseline(instance, 9))

    def test_opposite_calibration_perturbations_reverse_frontier_ranking(self):
        candidates = [node([Molecule('a', 1)]),
                      node([Molecule('b', 1), Molecule('stock', 1)], stock={'stock'})]
        baseline = lambda features: 0.5
        zero = CalibratedValue(baseline, 10, fingerprint_bits=8)
        positive = CalibratedValue(baseline, 10, (1, 0, 0, 0), fingerprint_bits=8)
        negative = CalibratedValue(baseline, 10, (-1, 0, 0, 0), fingerprint_bits=8)
        self.assertEqual([zero(candidate, 5) for candidate in candidates], [0.5, 0.5])
        self.assertGreater(positive(candidates[0], 5), positive(candidates[1], 5))
        self.assertLess(negative(candidates[0], 5), negative(candidates[1], 5))
        for candidate in candidates:
            self.assertAlmostEqual(positive(candidate, 5) + negative(candidate, 5), 1.0)

    def test_calibration_cannot_create_ranking_signal_from_identical_features_or_endpoints(self):
        candidates = [node([Molecule('a', 1)]), node([Molecule('b', 1)])]
        for probability in (0.0, 0.5, 1.0):
            for direction in (-1, 1):
                evaluator = CalibratedValue(lambda features: probability, 10,
                                            (direction, 0, 0, 0), fingerprint_bits=8)
                scores = [evaluator(candidate, 5) for candidate in candidates]
                self.assertEqual(scores[0], scores[1])
                if probability in (0.0, 1.0):
                    self.assertEqual(scores, [probability, probability])

    def test_calibration_backpropagation_changes_real_mcts_selection(self):
        import numpy as np
        from aizynthfinder.search.mcts.node import MctsNode

        candidates = [node([Molecule('a', 1)]),
                      node([Molecule('b', 1), Molecule('stock', 1)], stock={'stock'})]

        def selected(theta):
            # 已实例化的人工孩子：不展开反应，不加载或调用预测模型。
            parent = object.__new__(MctsNode)
            parent._config = types.SimpleNamespace(C=1.4)
            parent._children = candidates
            parent._children_actions = [None, None]
            parent._children_values = [0.0, 0.0]
            parent._children_visitations = [1, 1]
            evaluator = CalibratedValue(lambda features: 0.5, 10, theta,
                                        fingerprint_bits=8)
            for candidate in candidates:
                parent.backpropagate(candidate, evaluator(candidate, 5))
            self.assertEqual(parent._children_visitations, [2, 2])
            rng_state = np.random.get_state()
            try:
                np.random.seed(123)
                child = parent.promising_child()
                return candidates.index(child), parent._children_values[:]
            finally:
                np.random.set_state(rng_state)

        positive_index, positive_values = selected((1, 0, 0, 0))
        negative_index, negative_values = selected((-1, 0, 0, 0))
        self.assertEqual((positive_index, negative_index), (0, 1))
        self.assertGreater(positive_values[0], positive_values[1])
        self.assertLess(negative_values[0], negative_values[1])
        zero_index, zero_values = selected((0, 0, 0, 0))
        self.assertEqual(zero_values, [0.5, 0.5])
        self.assertEqual(selected((0, 0, 0, 0)), (zero_index, zero_values))

    def test_shared_encoder_frontier_and_context(self):
        a, b = Molecule('a', 3), Molecule('b', 5)
        a.fingerprint = Mock(side_effect=lambda radius, nbits: [1, 0, 1, 0])
        b.fingerprint = Mock(side_effect=lambda radius, nbits: [0, 1, 0, 1])
        single = frontier_features(node([a]), 3, fingerprint_bits=4)
        repeated = frontier_features(node([a, a]), 3, fingerprint_bits=4)
        paired = frontier_features(node([a, b]), 3, fingerprint_bits=4)
        context = frontier_features(node([a], ancestors={'root'}), 3, fingerprint_bits=4)
        network = FrontierValueNetwork(4, 8, 10)
        with torch.no_grad():
            network.encoder[0].weight.fill_(0.1)
            network.encoder[0].bias.fill_(0.2)
            network.readout[0].weight.fill_(0.1)
            network.readout[0].bias.fill_(0.2)
            network.readout[2].weight.fill_(0.1)
            network.readout[2].bias.fill_(0.2)
            values = [network(features).item() for features in (single, repeated, paired, context)]
        self.assertNotEqual(values[0], values[1])
        self.assertNotEqual(values[1], values[2])
        self.assertNotEqual(values[0], values[3])
        reordered = frontier_features(node([b, a]), 3, fingerprint_bits=4)
        self.assertEqual(network(paired).item(), network(reordered).item())
        self.assertNotEqual(network(single).item(), network(frontier_features(node([Molecule('a', 8)]), 3, fingerprint_bits=4)).item())
        self.assertEqual(network(single).shape, torch.Size([]))
        with torch.no_grad():
            budget_zero = network(frontier_features(node([a]), 0, fingerprint_bits=4)).item()
            budget_high = network(frontier_features(node([a]), 128, fingerprint_bits=4)).item()
            network.budget_slope.fill_(-100)
            budget_high_negative_parameter = network(frontier_features(node([a]), 128, fingerprint_bits=4)).item()
        self.assertGreater(budget_high, budget_zero)
        self.assertGreaterEqual(budget_high_negative_parameter, budget_zero)
        with torch.no_grad():
            network.budget_slope.fill_(0)
            network.budget_readout.weight.zero_()
            network.budget_readout.bias.zero_()
            network.budget_readout.weight[0, 0] = 1
            a_low = network(frontier_features(node([a]), 0, fingerprint_bits=4)).item()
            a_high = network(frontier_features(node([a]), 128, fingerprint_bits=4)).item()
            b_low = network(frontier_features(node([b]), 0, fingerprint_bits=4)).item()
            b_high = network(frontier_features(node([b]), 128, fingerprint_bits=4)).item()
        self.assertNotAlmostEqual(a_high - a_low, b_high - b_low)
        baseline = CalibratedValue(lambda features: network(features).item(), 10, fingerprint_bits=4)
        self.assertEqual(baseline(node([a]), 3), network(single).item())
        with self.assertRaises(ValueError):
            network(frontier_features(node([Molecule('fresh', 1)]), 3, fingerprint_bits=8))

    def test_supervised_objective_and_frozen_inference(self):
        network = FrontierValueNetwork(4, 8, 10)
        features = frontier_features(node([Molecule('a', 1)]), 2, fingerprint_bits=4)
        loss = supervised_loss(network, [(features, 1), (features, 0)])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in network.parameters()))
        with self.assertRaises(ValueError):
            supervised_loss(network, [])
        with self.assertRaises(ValueError):
            supervised_loss(network, [(features, 2)])
        predictor = freeze_baseline(network)
        self.assertFalse(network.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in network.parameters()))
        value = predictor(features)
        self.assertEqual(value, network(features).item())
        baseline = CalibratedValue(predictor, 10, fingerprint_bits=4)
        self.assertEqual(value, baseline(node([Molecule('a', 1)]), 2))

    def test_supervised_fit_is_offline_and_reduces_synthetic_loss(self):
        torch.manual_seed(7)
        network = FrontierValueNetwork(4, 8, 128)
        positive = frontier_features(node([Molecule('a', 1)]), 128, fingerprint_bits=4)
        negative = frontier_features(node([Molecule('b', 9), Molecule('c', 9)]), 0, fingerprint_bits=4)
        examples = [(positive, 1), (negative, 0)]
        initial = supervised_loss(network, examples).item()
        losses = fit_supervised_baseline(network, examples, epochs=20, learning_rate=0.01)
        self.assertEqual(len(losses), 20)
        self.assertLess(supervised_loss(network, examples).item(), initial)
        self.assertTrue(network.training)
        for epochs, rate in ((0, 0.01), (True, 0.01), (1, 0), (1, float('nan'))):
            with self.assertRaises(ValueError):
                fit_supervised_baseline(network, examples, epochs, rate)
        with self.assertRaises(ValueError):
            fit_supervised_baseline(network, [], 1, 0.01)

    def test_supervised_loader_binds_origin_censors_and_never_writes(self):
        from dfl_stage1 import runner
        snapshot = {"reason": "horizon", "root_calls_at_capture": 1,
                    "remaining_root_budget": 127, "molecules": [], "lineage_states": [[0]]}
        digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        collection = {"trial_id": "collect:0", "target": "CCO", "seed": 0,
                      "mode": "B", "frontiers": [snapshot]}
        label = {"trial_id": f"label:0:0:{digest}", "target": "CCO", "seed": 1,
                 "mode": "B", "snapshot_sha256": digest, "budget_limit": 128,
                 "protocol": {"snapshot_sha256": digest, "kind": "independent_frontier_continuation",
                              "mode": "B", "budget_limit": 128},
                 "prediction_calls": 5, "first_solution_calls": 5,
                 "solved": True, "stop_reason": "first_solution"}
        approval = {"budget": 128, "seeds": [0, 1]}
        fake_tree = types.SimpleNamespace(root=node([Molecule('x', 2)], ancestors={'root'}))
        session = types.SimpleNamespace(receipts=[collection, label], pending=set())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.jsonl"
            path.write_bytes(b"frozen receipt\n")
            before = path.read_bytes()
            with patch.object(runner, "_require_v1_runtime"), patch.object(
                    runner, "_approved_stage_split", return_value=({"train": ["CCO"]}, approval)), patch.object(
                    runner, "verify_assets"), patch.object(runner, "ApprovedSession", return_value=session), patch.object(
                    runner, "configure_v1", return_value=types.SimpleNamespace(
                        stock=Mock(), exclude_target_from_stock=False)), patch(
                    "dfl_stage1.search.BudgetedSearchTree.from_frontier", return_value=fake_tree) as restore, patch(
                    "aizynthfinder.chem.Molecule", return_value=object()):
                examples, audit = supervised_examples("contract", path, fingerprint_bits=4)
                self.assertEqual((audit["usable"], examples[0][1]), (1, 1))
                self.assertEqual(examples[0][0]["remaining_budget"], 128)
                self.assertEqual(restore.call_args.args[2], snapshot)
                grid_examples, grid_audit = supervised_examples("contract", path, fingerprint_bits=4,
                                                                budgets=(1, 4, 128))
                self.assertEqual([label for _, label in grid_examples], [0, 0, 1])
                self.assertEqual([features["remaining_budget"] for features, _ in grid_examples], [1, 4, 128])
                self.assertEqual(grid_audit["usable"], 3)
                label["first_solution_calls"] = 5
                grid_examples, _ = supervised_examples("contract", path, fingerprint_bits=4,
                                                       budgets=(1, 4, 128))
                self.assertEqual([outcome for _, outcome in grid_examples], [0, 0, 1])
                label["first_solution_calls"] = None
                with self.assertRaisesRegex(ValueError, "first-solution"):
                    supervised_examples("contract", path, fingerprint_bits=4, budgets=(4, 128))
                label["first_solution_calls"] = 5
                with self.assertRaises(ValueError):
                    supervised_examples("contract", path, fingerprint_bits=4, budgets=(0, 128))
                self.assertEqual(path.read_bytes(), before)
                second = dict(collection, trial_id="collect:1", frontiers=[snapshot])
                session.receipts.insert(1, second)
                label["trial_id"] = f"label:0:1:0:{digest}"
                examples, audit = supervised_examples("contract", path, fingerprint_bits=4)
                self.assertEqual((audit["usable"], audit["collection_roots"]), (1, 2))
                session.receipts.remove(second)
                label["trial_id"] = f"label:0:0:{digest}"
                label["stop_reason"], label["solved"] = "time_limit", False
                examples, audit = supervised_examples("contract", path, fingerprint_bits=4)
                self.assertEqual((len(examples), audit["excluded"]["time_limit"]), (0, 1))
                label["stop_reason"] = "iteration_limit"
                examples, audit = supervised_examples("contract", path, fingerprint_bits=4)
                self.assertEqual((len(examples), audit["excluded"]["other"]), (0, 1))
                label["prediction_calls"], label["stop_reason"] = 128, "budget_exhausted"
                self.assertEqual(supervised_examples("contract", path, fingerprint_bits=4)[0][0][1], 0)
                label["snapshot_sha256"] = "invalid"
                with self.assertRaisesRegex(ValueError, "snapshot or independent budget"):
                    supervised_examples("contract", path, fingerprint_bits=4)
                label["snapshot_sha256"] = digest
                label["target"] = "TEST"
                with self.assertRaisesRegex(ValueError, "outside training split"):
                    supervised_examples("contract", path, fingerprint_bits=4)
                label["target"] = "CCO"
                collection["mode"] = "A"
                with self.assertRaisesRegex(ValueError, "Invalid training collection origin"):
                    supervised_examples("contract", path, fingerprint_bits=4)
                self.assertEqual(path.read_bytes(), before)
                with self.assertRaises(FileNotFoundError):
                    supervised_examples("contract", Path(directory) / "missing.jsonl")
                self.assertFalse((Path(directory) / "missing.jsonl").exists())

    def test_terminal_probability_and_validation(self):
        instance = node([Molecule('x', 1)])
        for value in (0, 1):
            self.assertEqual(CalibratedValue(lambda _: value, 10, (1, 1, 1, 1))(instance, 3), value)
        with self.assertRaises(ValueError):
            CalibratedValue(lambda _: float('nan'), 10)(instance, 3)
        with self.assertRaises(ValueError):
            frontier_features(instance, -1)
        with self.assertRaises(ValueError):
            CalibratedValue(lambda _: 0.5, 0)
        with self.assertRaises(ValueError):
            CalibratedValue(lambda _: 0.5, 10, (0, 0))


if __name__ == '__main__':
    unittest.main()
