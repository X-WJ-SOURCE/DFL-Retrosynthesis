"""Approved isolated multi-budget supervised baseline and eight paired B/C roots."""
import hashlib
import sys
from pathlib import Path

import torch

from dfl_stage1.runner import (
    ApprovedSession, DIAGNOSTIC_ORIGINAL_LEDGER, DIAGNOSTIC_ORIGINAL_LEDGER_SHA256,
    MULTIBUDGET_LEDGER_NAME, MULTIBUDGET_TRIAL_ID, V1, _approved_stage_split,
    diagnostic_validation_targets, prepare_multibudget_ledger,
)
from dfl_stage1.value import (
    CalibratedValue, FrontierValueNetwork, fit_supervised_baseline,
    freeze_baseline, supervised_examples, supervised_loss,
)

ROOT = V1.parent / "dfl-stage1"
CONTRACT = ROOT / "target_split_proposal.json"
MODEL_PATH = ROOT / "multibudget124-supervised.pt"
LEDGER_PATH = ROOT / MULTIBUDGET_LEDGER_NAME
SOURCE_HASH = DIAGNOSTIC_ORIGINAL_LEDGER_SHA256
BUDGETS = (8, 32, 64, 128)


def source_unchanged():
    if hashlib.sha256(DIAGNOSTIC_ORIGINAL_LEDGER.read_bytes()).hexdigest() != SOURCE_HASH:
        raise RuntimeError("Frozen source ledger changed")


def train():
    source_unchanged()
    if MODEL_PATH.exists():
        raise FileExistsError("Training checkpoint is immutable; refusing overwrite")
    torch.set_num_threads(1)
    examples, audit = supervised_examples(CONTRACT, DIAGNOSTIC_ORIGINAL_LEDGER,
                                          fingerprint_bits=128, budgets=BUDGETS)
    if audit["usable"] != 424 or audit["excluded"] != {"time_limit": 0, "other": 0}:
        raise RuntimeError("Expected exactly 106 certified continuation labels at four budgets")
    torch.manual_seed(124)
    network = FrontierValueNetwork(128, 64, 128)
    start_loss = supervised_loss(network, examples).item()
    losses = fit_supervised_baseline(network, examples, epochs=25, learning_rate=0.001)
    checkpoint = {"seed": 124, "epochs": 25, "learning_rate": 0.001,
                  "budgets": BUDGETS, "audit": audit, "source_ledger_sha256": SOURCE_HASH,
                  "start_loss": start_loss, "losses": losses,
                  "state_dict": network.state_dict()}
    with MODEL_PATH.open("xb") as stream:
        torch.save(checkpoint, stream)
    print("checkpoint", str(MODEL_PATH), "sha256",
          hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(), "audit", audit,
          "start_loss", start_loss, "end_loss", losses[-1], flush=True)


def validate(max_pairs):
    if max_pairs not in range(1, 9):
        raise ValueError("max_pairs must be 1..8")
    source_unchanged()
    torch.set_num_threads(1)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    if (checkpoint["seed"], checkpoint["epochs"], checkpoint["learning_rate"],
            tuple(checkpoint["budgets"]), checkpoint["audit"]["usable"],
            checkpoint["source_ledger_sha256"]) != (124, 25, 0.001, BUDGETS, 424, SOURCE_HASH):
        raise RuntimeError("Approved multi-budget training contract differs")
    network = FrontierValueNetwork(128, 64, 128)
    network.load_state_dict(checkpoint["state_dict"])
    evaluator = CalibratedValue(freeze_baseline(network), 128, fingerprint_bits=128)
    split, approval = _approved_stage_split(CONTRACT)
    targets = diagnostic_validation_targets(DIAGNOSTIC_ORIGINAL_LEDGER)
    ordered = [target for target in split["validation"] if target in targets]
    if len(ordered) != 8:
        raise RuntimeError("Validation target count differs")
    if not LEDGER_PATH.exists():
        prepare_multibudget_ledger(LEDGER_PATH)
    session = ApprovedSession(approval, LEDGER_PATH)
    if session.pending:
        raise RuntimeError("Unfinished reservation requires manual audit")
    for target in ordered[:max_pairs]:
        for mode in ("B", "C"):
            key = (target, 0, mode, MULTIBUDGET_TRIAL_ID)
            if key in session.completed:
                continue
            source_unchanged()
            receipt = session.run(target, 0, mode, evaluator=evaluator if mode == "C" else None,
                                  trial_id=MULTIBUDGET_TRIAL_ID, stage_call_limit=2048,
                                  stage_trial_prefix=MULTIBUDGET_TRIAL_ID)
            print("root", ordered.index(target), mode, "solved", receipt["solved"],
                  "calls", receipt["prediction_calls"], "first", receipt["first_solution_calls"],
                  "stop", receipt["stop_reason"], "value_calls", receipt["value_calls"],
                  "seconds", round(receipt["elapsed_seconds"], 2), flush=True)
            if receipt["stop_reason"] in ("time_limit", "error"):
                raise RuntimeError("Censored root: stop and audit before continuing")
    session._reload()
    receipts = [r for r in session.receipts if r["trial_id"] == MULTIBUDGET_TRIAL_ID]
    print("checkpoint_sha256", hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
          "receipts", len(receipts), "actual_calls", sum(r["prediction_calls"] for r in receipts),
          "reserved_calls", 128 * len(receipts), "total_reserved", session.reserved,
          "pending", len(session.pending), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train()
    elif len(sys.argv) == 3 and sys.argv[1] == "validate":
        validate(int(sys.argv[2]))
    else:
        raise ValueError("Usage: multibudget_validation.py train | validate <max_pairs 1..8>")
