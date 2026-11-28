"""Complete-frontier value features and a frozen-baseline calibration interface."""
import math
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


def frontier_features(node, remaining_budget, fingerprint_bits=2048):
    if isinstance(remaining_budget, bool) or not isinstance(remaining_budget, int) or remaining_budget < 0:
        raise ValueError("remaining_budget must be a nonnegative integer")
    if isinstance(fingerprint_bits, bool) or not isinstance(fingerprint_bits, int) or fingerprint_bits <= 0:
        raise ValueError("fingerprint_bits must be a positive integer")
    state = node.state
    max_depth = node._config.max_transforms
    ancestor_keys = frozenset(node.parent.blacklist) if node.parent is not None else frozenset()
    ancestor_mols = {}
    parent = node.parent
    while parent is not None:
        for mol in parent.state.expandable_mols:
            ancestor_mols[mol.inchi_key] = mol
        parent = parent.parent
    rows = []
    for mol, stocked in zip(state.mols, state.in_stock_list):
        rows.append({"fingerprint": mol.fingerprint(radius=2, nbits=fingerprint_bits),
                     "in_stock": bool(stocked), "transform": mol.transform,
                     "depth_remaining": max_depth - mol.transform,
                     "ancestor_blacklisted": mol.inchi_key in ancestor_keys})
    # Keep repeated molecules as separate rows: closure is an AND over the frontier.
    return {"molecules": rows, "frontier_size": len(rows),
            "unsolved_count": sum(not row["in_stock"] for row in rows),
            "ancestor_keys": ancestor_keys,
            "ancestor_fingerprints": [ancestor_mols[key].fingerprint(radius=2, nbits=fingerprint_bits)
                                      for key in sorted(ancestor_mols)],
            "remaining_budget": remaining_budget}


def calibration_features(features, budget_scale):
    if isinstance(budget_scale, bool) or not isinstance(budget_scale, (int, float)) or not math.isfinite(budget_scale) or budget_scale <= 0:
        raise ValueError("budget_scale must be finite and positive")
    rows = features["molecules"]
    if not rows:
        raise ValueError("frontier cannot be empty")
    unsolved = [row for row in rows if not row["in_stock"]]
    min_remaining = min(row["depth_remaining"] for row in unsolved) if unsolved else 0
    # Fixed, state- and budget-dependent low-dimensional calibration features.
    return (len(unsolved) / len(rows),
            math.log1p(features["remaining_budget"]) / math.log1p(budget_scale),
            min_remaining / (1 + abs(min_remaining)),
            len(unsolved) * math.log1p(features["remaining_budget"]) / (len(rows) * math.log1p(budget_scale)))


class FrontierValueNetwork(nn.Module):
    """Shared molecular encoder with multiplicity-preserving frontier pooling."""

    def __init__(self, fingerprint_bits=2048, hidden_size=64, budget_scale=1):
        super().__init__()
        if isinstance(fingerprint_bits, bool) or not isinstance(fingerprint_bits, int) or fingerprint_bits <= 0:
            raise ValueError("fingerprint_bits must be a positive integer")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if isinstance(budget_scale, bool) or not isinstance(budget_scale, (int, float)) or not math.isfinite(budget_scale) or budget_scale <= 0:
            raise ValueError("budget_scale must be finite and positive")
        self.fingerprint_bits = fingerprint_bits
        self.budget_scale = budget_scale
        self.encoder = nn.Sequential(nn.Linear(fingerprint_bits + 4, hidden_size), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(hidden_size * 2 + 5, hidden_size),
                                     nn.ReLU(), nn.Linear(hidden_size, 1))
        # A state-dependent nonnegative slope allows budget-specific frontier ranking.
        self.budget_slope = nn.Parameter(torch.tensor(1.0))
        self.budget_readout = nn.Linear(hidden_size, 1)

    def forward(self, features):
        rows = features["molecules"]
        if not rows:
            raise ValueError("frontier cannot be empty")
        device = next(self.parameters()).device
        fingerprints = torch.as_tensor(
            [row["fingerprint"] for row in rows], dtype=torch.float32, device=device)
        if fingerprints.shape != (len(rows), self.fingerprint_bits):
            raise ValueError("frontier fingerprint width mismatch")
        row_scalars = torch.tensor([
            [float(row["in_stock"]), row["transform"], row["depth_remaining"],
             float(row["ancestor_blacklisted"])]
            for row in rows], dtype=torch.float32, device=device)
        embeddings = self.encoder(torch.cat((fingerprints, row_scalars), dim=1))
        # Sum rather than mean: a duplicated required precursor changes the AND state.
        frontier = embeddings.sum(dim=0)
        ancestor_fingerprints = features["ancestor_fingerprints"]
        if ancestor_fingerprints:
            ancestors = torch.as_tensor(ancestor_fingerprints, dtype=torch.float32, device=device)
            if ancestors.shape[1:] != (self.fingerprint_bits,):
                raise ValueError("ancestor fingerprint width mismatch")
            ancestor_scalars = torch.zeros((len(ancestors), 4), dtype=torch.float32, device=device)
            context = self.encoder(torch.cat((ancestors, ancestor_scalars), dim=1)).sum(dim=0)
        else:
            context = torch.zeros_like(frontier)
        depth = [row["depth_remaining"] for row in rows if not row["in_stock"]]
        scalars = torch.tensor([
            len(rows), len(depth), sum(row["in_stock"] for row in rows),
            min(depth) if depth else 0, len(ancestor_fingerprints),
        ], dtype=torch.float32, device=device)
        budget = math.log1p(features["remaining_budget"]) / math.log1p(self.budget_scale)
        state_vector = torch.cat((frontier, context, scalars))
        state_logit = self.readout(state_vector)[0]
        slope = torch.nn.functional.softplus(self.budget_slope + self.budget_readout(frontier + context)[0])
        return torch.sigmoid(state_logit + slope * budget)


def supervised_examples(contract_path, ledger_path, fingerprint_bits=2048, budgets=None):
    """Load complete training continuations, optionally at identifiable smaller budgets."""
    if budgets is not None and (not isinstance(budgets, (tuple, list)) or not budgets or
            any(isinstance(b, bool) or not isinstance(b, int) or not 1 <= b <= 128 for b in budgets) or
            len(set(budgets)) != len(budgets)):
        raise ValueError("budgets must be distinct integers between 1 and 128")
    from .budget import PredictionBudget
    from .runner import (_approved_stage_split, configure_v1, verify_assets,
                         ApprovedSession, _require_v1_runtime)
    _require_v1_runtime()
    from .search import BudgetedSearchTree

    split, approval = _approved_stage_split(contract_path)
    if not Path(ledger_path).is_file():
        raise FileNotFoundError("Existing experiment ledger required for read-only labels")
    verify_assets()
    session = ApprovedSession(approval, ledger_path)
    if session.pending:
        raise RuntimeError("Unresolved experiment reservation; audit before loading labels")
    collections = {}
    for receipt in session.receipts:
        if receipt.get("trial_id") in ("collect:0", "collect:1"):
            key = (receipt.get("target"), receipt.get("seed"), receipt.get("trial_id"))
            if (key[0] not in split["train"] or key[1] not in approval["seeds"] or
                    receipt.get("mode") != "B" or key in collections):
                raise ValueError("Invalid training collection origin")
            collections[key] = receipt
    examples = []
    excluded = {"time_limit": 0, "other": 0}
    config = None
    for receipt in session.receipts:
        trial_id = receipt.get("trial_id", "")
        if not trial_id.startswith("label:"):
            continue
        target, seed = receipt.get("target"), receipt.get("seed")
        if target not in split["train"] or seed not in approval["seeds"] or receipt.get("mode") != "B":
            raise ValueError("Continuation label outside training split")
        fields = trial_id.split(":")
        if (len(fields) == 4 and fields[1].isdigit() and fields[2].isdigit()):
            source_id, index, digest_in_id = "collect:0", int(fields[2]), fields[3]
        elif (len(fields) == 5 and fields[1].isdigit() and fields[2] == "1" and fields[3].isdigit()):
            source_id, index, digest_in_id = "collect:1", int(fields[3]), fields[4]
        else:
            raise ValueError("Malformed continuation label identity")
        source = collections.get((target, int(fields[1]), source_id))
        if source is None:
            raise ValueError("Missing collected training frontier")
        frontiers = source.get("frontiers")
        if not isinstance(frontiers, list) or index >= len(frontiers):
            raise ValueError("Missing collected frontier snapshot")
        snapshot = frontiers[index]
        digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
        protocol = receipt.get("protocol")
        if (digest_in_id != digest or receipt.get("snapshot_sha256") != digest or
                not isinstance(protocol, dict) or protocol.get("snapshot_sha256") != digest or
                protocol.get("kind") != "independent_frontier_continuation" or
                protocol.get("mode") != "B" or protocol.get("budget_limit") != approval["budget"] or
                receipt.get("budget_limit") != approval["budget"] or
                not isinstance(snapshot, dict) or snapshot.get("reason") != "horizon" or
                snapshot.get("root_calls_at_capture", -1) + snapshot.get("remaining_root_budget", -1) != approval["budget"]):
            raise ValueError("Continuation snapshot or independent budget mismatch")
        if receipt["stop_reason"] in ("time_limit", "error"):
            excluded["time_limit"] += 1
            continue
        if receipt["stop_reason"] not in ("first_solution", "root_terminal", "budget_exhausted", "iteration_limit"):
            excluded["other"] += 1
            continue
        if receipt["stop_reason"] == "iteration_limit" and not receipt["solved"] and receipt["prediction_calls"] < approval["budget"]:
            excluded["other"] += 1
            continue
        if (receipt["solved"] and receipt["stop_reason"] not in ("first_solution", "root_terminal") or
                not receipt["solved"] and receipt["stop_reason"] == "first_solution"):
            raise ValueError("Continuation success and stop reason disagree")
        if config is None:
            config = configure_v1(PredictionBudget(approval["budget"]))
        from aizynthfinder.chem import Molecule
        root = Molecule(smiles=target)
        config.stock.reset_exclusion_list()
        if config.exclude_target_from_stock and root in config.stock:
            config.stock.exclude(root)
        tree = BudgetedSearchTree.from_frontier(config, PredictionBudget(approval["budget"]), snapshot)
        if budgets is None:
            examples.append((frontier_features(tree.root, approval["budget"], fingerprint_bits),
                             int(receipt["solved"])))
        else:
            first = receipt.get("first_solution_calls")
            calls = receipt["prediction_calls"]
            if (receipt["solved"] and (isinstance(first, bool) or not isinstance(first, int) or
                    first != calls or not 0 <= first <= approval["budget"])):
                raise ValueError("Continuation first-solution call count is inconsistent")
            if not receipt["solved"] and (first is not None or calls != approval["budget"]):
                raise ValueError("Continuation failure does not certify smaller budgets")
            for b in budgets:
                examples.append((frontier_features(tree.root, b, fingerprint_bits),
                                 int(receipt["solved"] and first <= b)))
    return examples, {"usable": len(examples), "excluded": excluded,
                      "collection_roots": len(collections)}


def supervised_loss(network, examples):
    """Compute binary cross-entropy for pre-collected continuation outcomes."""
    if not examples:
        raise ValueError("examples must not be empty")
    predictions = []
    labels = []
    for features, outcome in examples:
        if isinstance(outcome, bool):
            outcome = int(outcome)
        if outcome not in (0, 1):
            raise ValueError("continuation outcome must be binary")
        predictions.append(network(features))
        labels.append(outcome)
    targets = torch.tensor(labels, dtype=predictions[0].dtype,
                           device=predictions[0].device)
    return nn.functional.binary_cross_entropy(torch.stack(predictions), targets)


def fit_supervised_baseline(network, examples, epochs, learning_rate):
    """Fit a value network to pre-collected, complete continuation outcomes only."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or
            not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")
    if not examples:
        raise ValueError("examples must not be empty")
    network.train()
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    losses = []
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = supervised_loss(network, examples)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def freeze_baseline(network):
    """Return a no-gradient predictor for both supervised and DFL search arms."""
    network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)

    def predict(features):
        with torch.no_grad():
            return network(features).item()

    return predict


class CalibratedValue:
    def __init__(self, frozen_baseline, budget_scale, theta=None, fingerprint_bits=2048):
        if not callable(frozen_baseline):
            raise ValueError("frozen_baseline must be callable")
        self.frozen_baseline = frozen_baseline
        self.budget_scale = budget_scale
        if isinstance(fingerprint_bits, bool) or not isinstance(fingerprint_bits, int) or fingerprint_bits <= 0:
            raise ValueError("fingerprint_bits must be a positive integer")
        self.fingerprint_bits = fingerprint_bits
        self.theta = tuple(theta if theta is not None else (0.0,) * 4)
        if len(self.theta) != 4 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in self.theta):
            raise ValueError("theta must have four finite components")
        calibration_features({"molecules": [{"in_stock": False, "depth_remaining": 0}], "remaining_budget": 0}, budget_scale)

    def __call__(self, node, remaining_budget):
        # Terminal states are scored by the search tree, never by this network.
        features = frontier_features(node, remaining_budget, self.fingerprint_bits)
        probability = float(self.frozen_baseline(features))
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("baseline must return a finite probability in [0, 1]")
        if not any(self.theta):
            return probability
        if probability == 0 or probability == 1:
            return probability
        offset = sum(x * y for x, y in zip(self.theta, calibration_features(features, self.budget_scale)))
        logit = math.log(probability) - math.log1p(-probability) + offset
        if logit >= 0:
            return 1 / (1 + math.exp(-logit))
        exp_logit = math.exp(logit)
        return exp_logit / (1 + exp_logit)
