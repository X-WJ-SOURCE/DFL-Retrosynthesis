"""Adapters for the frozen AiZynthFinder 3.3.0 MCTS implementation."""
from time import monotonic
from math import isfinite

from aizynthfinder.chem import TreeMolecule
from aizynthfinder.search.mcts.node import MctsNode
from aizynthfinder.search.mcts.search import MctsSearchTree
from aizynthfinder.search.mcts.state import MctsState

from .budget import PredictionBudgetExhausted, SearchTimeLimitReached


class AtomicNode(MctsNode):
    def __init__(self, state, owner, config, parent=None):
        super().__init__(state, owner, config, parent)
        if owner is not None:
            owner.observe(self)
            owner._graph = None

    @classmethod
    def create_root(cls, smiles, tree, config):
        mol = TreeMolecule(parent=None, transform=0, smiles=smiles)
        return cls(MctsState([mol], config), tree, config)

    def _select_child(self, child_idx):
        tree = self.tree
        if tree is None or not getattr(tree, "collect_decisions", False):
            return super()._select_child(child_idx)
        # 只读取已有统计；不实例化候选，不读取反应产物，不额外采样。
        path = []
        current = self
        while current.parent is not None:
            path.append(current.parent._children.index(current))
            current = current.parent
        q = self._children_q()
        u = self._children_u()
        record = {
            "decision": len(tree.decisions), "iteration": tree.iterations,
            "prediction_calls": tree.budget.used,
            "parent_path": list(reversed(path)), "selected_slot": int(child_idx),
            "candidates": [
                {"slot": index, "instantiated": child is not None,
                 "value_sum": float(self._children_values[index]),
                 "visits": int(self._children_visitations[index]),
                 "prior": float(self._children_priors[index]),
                 "q": float(q[index]), "u": float(u[index])}
                for index, child in enumerate(self._children)],
            "status": "pending",
        }
        tree.decisions.append(record)
        if getattr(tree, "collect_candidate_group", False):
            tree.capture_candidate_group(self, record)
        try:
            child = super()._select_child(child_idx)
            record["status"] = "returned" if child is not None else "rejected"
            record["returned_slot"] = (next(index for index, candidate in
                enumerate(self._children) if candidate is child) if child is not None else None)
            return child
        except Exception:
            record["status"] = "exception"
            raise

    def expand(self):
        names = ("is_expanded", "is_expandable", "_children_actions",
                 "_children_priors", "_children_values", "_children_visitations", "_children")
        snapshot = {name: getattr(self, name) for name in names}
        try:
            super().expand()
        except Exception:
            for name, value in snapshot.items():
                setattr(self, name, value)
            raise
        finally:
            if self.tree is not None:
                self.tree._graph = None

    def _create_children_nodes(self, states, child_idx):
        # Upstream hardcodes MctsNode here, so preserve its logic with type(self).
        new_nodes = []
        first_child_idx = child_idx
        for state_index, state in enumerate(states):
            if state_index > 0:
                child_idx = self._expand_children_lists(first_child_idx, state_index)
            if self._filter_child_reaction(self._children_actions[child_idx]):
                self._children_values[child_idx] = -1e6
            else:
                self._children[child_idx] = type(self)(
                    state=state, owner=self.tree, config=self._config, parent=self
                )
                new_nodes.append(self._children[child_idx])
        return new_nodes


class BudgetedSearchTree(MctsSearchTree):
    def __init__(self, config, budget, root_smiles=None, mode="B", horizon=1,
                 evaluator=None):
        if mode not in ("A", "B", "C", "D"):
            raise ValueError("mode must be A, B, C or D")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if mode in ("C", "D") and evaluator is None:
            raise ValueError("C/D require an evaluator(node, remaining_budget)")
        self.budget = budget
        self.mode = mode
        self.horizon = horizon
        self.evaluator = evaluator or (lambda node, remaining: node.state.score)
        self.first_solution_calls = None
        self._first_solution_node = None
        self._stop_on_first = False
        self.stop_reason = None
        self.last_iteration = None
        self.iterations = 0
        self.value_calls = 0
        self.value_seconds = 0.0
        self.collect_decisions = False
        self.decisions = []
        self.collect_candidate_group = False
        self.candidate_group = None
        self.collect_frontiers = False
        self.frontiers = []
        super().__init__(config)
        if root_smiles is not None:
            self.root = AtomicNode.create_root(root_smiles, self, config)

    @classmethod
    def from_frontier(cls, config, budget, snapshot, mode="B", horizon=1, evaluator=None):
        """Rebuild a fresh continuation root with the captured lineage and stock context."""
        if snapshot.get("reason") != "horizon" or not snapshot.get("lineage_states"):
            raise ValueError("Only nonterminal horizon snapshots can be continued")
        molecules = []
        for record in snapshot["molecules"]:
            parent_id = record["parent"]
            if (parent_id is not None and (isinstance(parent_id, bool) or
                    not isinstance(parent_id, int) or not 0 <= parent_id < len(molecules))):
                raise ValueError("Invalid molecule ancestry in snapshot")
            mol = TreeMolecule(parent=molecules[parent_id] if parent_id is not None else None,
                               transform=record["transform"], smiles=record["smiles"])
            if mol.inchi_key != record["inchi_key"]:
                raise ValueError("Snapshot molecule identity changed")
            molecules.append(mol)
        tree = cls(config, budget, mode=mode, horizon=horizon, evaluator=evaluator)
        parent = None
        for indices in snapshot["lineage_states"]:
            if not isinstance(indices, list) or not indices or any(
                    isinstance(index, bool) or not isinstance(index, int) or
                    not 0 <= index < len(molecules) for index in indices):
                raise ValueError("Invalid frontier indices in snapshot")
            parent = AtomicNode(MctsState([molecules[index] for index in indices], config),
                                tree, config, parent=parent)
        if (parent.is_terminal() or list(parent.state.in_stock_list) != snapshot["stock_flags"] or
                sorted(parent.blacklist) != snapshot["blacklist"]):
            raise ValueError("Frozen stock or ancestor context differs from snapshot")
        tree.root = parent
        return tree

    def observe(self, node):
        if node.state.is_solved and self.first_solution_calls is None:
            self.first_solution_calls = self.budget.used
            self._first_solution_node = node

    def capture_candidate_group(self, parent, decision):
        if self.candidate_group is not None:
            return
        candidates = [(slot, child) for slot, child in enumerate(parent._children)
                      if child is not None and not child.is_terminal()][:4]
        if len(candidates) < 2:
            return
        self.candidate_group = {
            "decision": decision["decision"],
            "parent_path": list(decision["parent_path"]),
            "iteration": self.iterations, "prediction_calls": self.budget.used,
            "candidates": [
                {"slot": slot, "state_score": float(child.state.score),
                 "snapshot": self._snapshot_frontier(child)}
                for slot, child in candidates],
        }

    def _snapshot_frontier(self, leaf):
        molecules = []
        ids = {}

        def capture(mol):
            identity = id(mol)
            if identity not in ids:
                parent = capture(mol.parent) if mol.parent is not None else None
                ids[identity] = len(molecules)
                molecules.append({"smiles": mol.smiles, "transform": mol.transform,
                                  "parent": parent, "inchi_key": mol.inchi_key})
            return ids[identity]

        lineage = []
        node = leaf
        while node is not None:
            lineage.append(node)
            node = node.parent
        lineage.reverse()
        states = [[capture(mol) for mol in node.state.mols] for node in lineage]
        return {"molecules": molecules, "lineage_states": states,
                "stock_flags": list(leaf.state.in_stock_list),
                "blacklist": sorted(leaf.blacklist),
                "remaining_root_budget": self.budget.remaining,
                "root_calls_at_capture": self.budget.used,
                "iteration": self.iterations, "reason": "horizon"}

    def _finish(self, leaf, reason):
        self.observe(leaf)
        if self.collect_frontiers and reason == "horizon" and not leaf.is_terminal():
            self.frontiers.append(self._snapshot_frontier(leaf))
        if self.mode == "A":
            value = leaf.state.score
        elif leaf.state.is_solved:
            value = 1.0
        elif leaf.is_terminal():
            value = 0.0
        else:
            started = monotonic()
            try:
                value = self.evaluator(leaf, self.budget.remaining)
            finally:
                self.value_calls += 1
                self.value_seconds += monotonic() - started
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("value evaluator must return a finite probability in [0, 1]")
        self.budget.check_time()
        self.backpropagate(leaf, value)
        self.last_iteration = reason
        self.iterations += 1
        return self.first_solution_calls is not None

    def one_iteration(self):
        if self.stop_reason is not None:
            return self.first_solution_calls is not None
        self._graph = None
        try:
            self.budget.check_time()
            leaf = self.select_leaf()
            self.observe(leaf)
            completed = 0
            while True:
                self.budget.check_time()
                if self._stop_on_first and self._first_solution_node is not None:
                    return self._finish(self._first_solution_node, "solved")
                if leaf.is_terminal():
                    return self._finish(leaf, "solved" if leaf.state.is_solved else "terminal_failure")
                if self.mode != "A" and completed >= self.horizon:
                    return self._finish(leaf, "horizon")
                leaf.expand()
                completed += 1
                if leaf.is_terminal():
                    continue
                child = leaf.promising_child()
                if child is not None:
                    leaf = child
                    self.observe(leaf)
        except SearchTimeLimitReached:
            self.stop_reason = "time_limit"
            self.last_iteration = "time_limit"
            return self.first_solution_calls is not None
        except PredictionBudgetExhausted:
            self.stop_reason = "budget_exhausted"
            self.last_iteration = "budget_exhausted"
            return self.first_solution_calls is not None
        finally:
            self._graph = None

    def run(self, max_iterations, stop_on_first=True, time_limit_seconds=None):
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0:
            raise ValueError("max_iterations must be a nonnegative integer")
        if self.root is None:
            raise ValueError("Root of search tree is not defined")
        if time_limit_seconds is not None and (
                isinstance(time_limit_seconds, bool) or
                not isinstance(time_limit_seconds, (int, float)) or
                not isfinite(time_limit_seconds) or time_limit_seconds < 0):
            raise ValueError("time_limit_seconds must be finite and nonnegative")
        start = monotonic()
        self.budget.deadline = (None if time_limit_seconds is None else
                                start + time_limit_seconds)
        self._stop_on_first = stop_on_first
        self.observe(self.root)
        try:
            if stop_on_first and self.first_solution_calls is not None:
                self.stop_reason = "first_solution"
            for _ in range(max_iterations):
                if self.stop_reason is not None:
                    break
                self.one_iteration()
                if self.stop_reason is not None:
                    break
                self.budget.check_time()
                if stop_on_first and self.first_solution_calls is not None:
                    self.stop_reason = "first_solution"
                elif self.root.is_terminal():
                    self.stop_reason = "root_terminal"
            if self.stop_reason is None:
                self.budget.check_time()
                self.stop_reason = "iteration_limit"
        except SearchTimeLimitReached:
            self.stop_reason = "time_limit"
        except Exception:
            self.stop_reason = "error"
            raise
        return {"mode": self.mode, "horizon": self.horizon,
                "budget_limit": self.budget.limit, "prediction_calls": self.budget.used,
                "remaining_budget": self.budget.remaining,
                "solved": self.first_solution_calls is not None,
                "first_solution_calls": self.first_solution_calls,
                "stop_reason": self.stop_reason, "iterations": self.iterations,
                "value_calls": self.value_calls, "value_seconds": self.value_seconds,
                "time_limit_seconds": time_limit_seconds,
                "time_limit_reached": self.stop_reason == "time_limit",
                "elapsed_seconds": monotonic() - start}
