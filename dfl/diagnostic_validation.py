"""Run only the approved seed-zero, eight-root B/C validation diagnostic."""
import hashlib
import sys
from pathlib import Path

import torch

from dfl_stage1.runner import (
    ApprovedSession, DIAGNOSTIC_LEDGER_NAME, DIAGNOSTIC_ORIGINAL_LEDGER,
    DIAGNOSTIC_ORIGINAL_LEDGER_SHA256, DIAGNOSTIC_TRIAL_ID, V1,
    _approved_stage_split, diagnostic_validation_targets,
)
from dfl_stage1.value import CalibratedValue, FrontierValueNetwork, freeze_baseline

MODEL_PATH = V1.parent / "dfl-stage1/diag128-supervised-seed124.pt"
MODEL_SHA256 = "51c003f7d7c913da1bc50cf9909525090b88e9a5670b37c3384fd5ec3142bf9b"
LEDGER_PATH = DIAGNOSTIC_ORIGINAL_LEDGER.with_name(DIAGNOSTIC_LEDGER_NAME)


def main(max_pairs):
    if max_pairs not in range(1, 9):
        raise ValueError("max_pairs must be 1..8")
    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != MODEL_SHA256:
        raise RuntimeError("Supervised weights changed")
    torch.set_num_threads(1)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    if (checkpoint["seed"], checkpoint["epochs"], checkpoint["learning_rate"],
            checkpoint["examples"]) != (124, 25, 0.001, 106):
        raise RuntimeError("Supervised training contract changed")
    network = FrontierValueNetwork(128, 64, 128)
    network.load_state_dict(checkpoint["state_dict"])
    evaluator = CalibratedValue(freeze_baseline(network), 128, fingerprint_bits=128)
    split, approval = _approved_stage_split(V1.parent / "dfl-stage1/target_split_proposal.json")
    targets = diagnostic_validation_targets(DIAGNOSTIC_ORIGINAL_LEDGER)
    ordered = [target for target in split["validation"] if target in targets]
    if len(ordered) != 8:
        raise RuntimeError("Diagnostic targets differ")
    session = ApprovedSession(approval, LEDGER_PATH)
    if session.pending:
        raise RuntimeError("Unfinished reservations require manual audit")
    for target in ordered[:max_pairs]:
        for mode in ("B", "C"):
            key = (target, 0, mode, DIAGNOSTIC_TRIAL_ID)
            if key in session.completed:
                continue
            if hashlib.sha256(DIAGNOSTIC_ORIGINAL_LEDGER.read_bytes()).hexdigest() != DIAGNOSTIC_ORIGINAL_LEDGER_SHA256:
                raise RuntimeError("Original ledger changed while diagnostic was running")
            receipt = session.run(target, 0, mode, evaluator=evaluator if mode == "C" else None,
                                  trial_id=DIAGNOSTIC_TRIAL_ID, stage_call_limit=2048,
                                  stage_trial_prefix=DIAGNOSTIC_TRIAL_ID)
            print("root", ordered.index(target), mode, "solved", receipt["solved"],
                  "calls", receipt["prediction_calls"], "first", receipt["first_solution_calls"],
                  "stop", receipt["stop_reason"], "value_calls", receipt["value_calls"],
                  "seconds", round(receipt["elapsed_seconds"], 2), flush=True)
            if receipt["stop_reason"] in ("time_limit", "error"):
                raise RuntimeError("Censored/errored root: stop and audit before continuing")
    session._reload()
    diagnostic = [r for r in session.receipts if r["trial_id"] == DIAGNOSTIC_TRIAL_ID]
    print("diagnostic_receipts", len(diagnostic), "diagnostic_calls",
          sum(r["prediction_calls"] for r in diagnostic), "total_used", session.used,
          "total_reserved", session.reserved, "pending", len(session.pending), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
