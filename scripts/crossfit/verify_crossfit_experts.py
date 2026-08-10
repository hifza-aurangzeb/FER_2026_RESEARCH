from __future__ import annotations

import json
from pathlib import Path

import torch


ROOT = Path(
    "/home/hifza/RRL_FER/"
    "audits/architecture_v11/"
    "crossfit_arbitration_s42"
)

FOLDS = ROOT / "folds"
EXPERTS = ROOT / "experts"

EXPECTED_GLOBAL_EPOCH = 35
EXPECTED_CRRF_EPOCH = 82


def load_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


print("=" * 110)
print("CROSS-FIT EXPERT TRAINING INTEGRITY")
print("=" * 110)

all_pass = True

for fold in range(1, 5):

    fold_dir = (
        FOLDS
        / f"fold_{fold}"
    )

    expert_dir = (
        EXPERTS
        / f"fold_{fold}"
    )

    train = set(
        load_json(
            fold_dir
            / "train_indices.json"
        )
    )

    monitor = set(
        load_json(
            fold_dir
            / "monitor_indices.json"
        )
    )

    holdout = set(
        load_json(
            fold_dir
            / "holdout_indices.json"
        )
    )

    # ================================================================
    # GLOBAL
    # ================================================================

    global_dir = (
        expert_dir
        / "global/F00"
    )

    global_ckpt_path = (
        global_dir
        / "checkpoints/"
          "last_checkpoint.pth"
    )

    global_contract_path = (
        global_dir
        / "crossfit_contract.json"
    )

    global_history_path = (
        global_dir
        / "history.jsonl"
    )

    if not (
        global_ckpt_path.is_file()
        and global_contract_path.is_file()
        and global_history_path.is_file()
    ):
        raise RuntimeError(
            f"Fold {fold}: incomplete GLOBAL output."
        )

    global_ckpt = torch.load(
        global_ckpt_path,
        map_location="cpu",
    )

    global_epoch = int(
        global_ckpt["epoch"]
    ) + 1

    global_history = [
        json.loads(line)
        for line
        in global_history_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    global_contract = load_json(
        global_contract_path
    )

    if global_epoch != EXPECTED_GLOBAL_EPOCH:
        raise RuntimeError(
            f"Fold {fold}: GLOBAL epoch={global_epoch}, "
            f"expected={EXPECTED_GLOBAL_EPOCH}."
        )

    if len(global_history) != EXPECTED_GLOBAL_EPOCH:
        raise RuntimeError(
            f"Fold {fold}: GLOBAL history="
            f"{len(global_history)}, expected 35."
        )

    if (
        global_contract[
            "train_holdout_overlap"
        ] != 0
    ):
        raise RuntimeError(
            f"Fold {fold}: GLOBAL train/holdout leakage."
        )

    if (
        global_contract[
            "monitor_holdout_overlap"
        ] != 0
    ):
        raise RuntimeError(
            f"Fold {fold}: GLOBAL monitor/holdout leakage."
        )

    # ================================================================
    # CRRF
    # ================================================================

    crrf_dir = (
        expert_dir
        / "crrf"
    )

    crrf_summary_path = (
        crrf_dir
        / "training_summary.json"
    )

    crrf_history_path = (
        crrf_dir
        / "history.jsonl"
    )

    crrf_ckpt_path = (
        crrf_dir
        / "checkpoints/"
          "last_checkpoint.pth"
    )

    if not (
        crrf_summary_path.is_file()
        and crrf_history_path.is_file()
        and crrf_ckpt_path.is_file()
    ):
        raise RuntimeError(
            f"Fold {fold}: incomplete CRRF output."
        )

    crrf_summary = load_json(
        crrf_summary_path
    )

    crrf_history = [
        json.loads(line)
        for line
        in crrf_history_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    crrf_ckpt = torch.load(
        crrf_ckpt_path,
        map_location="cpu",
    )

    crrf_epoch = int(
        crrf_ckpt["epoch"]
    ) + 1

    crrf_config = (
        crrf_summary[
            "config"
        ]
    )

    crrf_train = set(
        crrf_config[
            "train_indices"
        ]
    )

    crrf_monitor = set(
        crrf_config[
            "evaluation_indices"
        ]
    )

    if crrf_epoch != EXPECTED_CRRF_EPOCH:
        raise RuntimeError(
            f"Fold {fold}: CRRF epoch={crrf_epoch}, "
            f"expected={EXPECTED_CRRF_EPOCH}."
        )

    if len(crrf_history) != EXPECTED_CRRF_EPOCH:
        raise RuntimeError(
            f"Fold {fold}: CRRF history="
            f"{len(crrf_history)}, expected 82."
        )

    if bool(
        crrf_summary[
            "stopped_early"
        ]
    ):
        raise RuntimeError(
            f"Fold {fold}: CRRF stopped early."
        )

    if crrf_train != train:
        raise RuntimeError(
            f"Fold {fold}: CRRF train indices differ "
            "from frozen manifest."
        )

    if crrf_monitor != monitor:
        raise RuntimeError(
            f"Fold {fold}: CRRF monitor indices differ "
            "from frozen manifest."
        )

    if crrf_train & holdout:
        raise RuntimeError(
            f"Fold {fold}: CRRF train/holdout leakage."
        )

    if crrf_monitor & holdout:
        raise RuntimeError(
            f"Fold {fold}: CRRF monitor/holdout leakage."
        )

    if not monitor.issubset(
        train
    ):
        raise RuntimeError(
            f"Fold {fold}: monitor not inside train."
        )

    print(
        f"Fold {fold}: "
        f"GLOBAL=e{global_epoch:02d} "
        f"CRRF=e{crrf_epoch:02d} "
        f"train={len(train)} "
        f"monitor={len(monitor)} "
        f"holdout={len(holdout)} "
        f"leakage=0 "
        f"PASS"
    )


print()
print(
    "ALL FOUR CROSS-FIT EXPERT PAIRS: PASS"
)
print(
    "Official RAF-DB test used: NO"
)
print("=" * 110)
