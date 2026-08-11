#!/usr/bin/env python3

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REPO = Path("/home/hifza/POSTER_V2")
RESULTS_ROOT = REPO / "results"
LOGS_ROOT = REPO / "logs"

AGGREGATE_DIR = (
    REPO
    / "baseline_lock"
    / "posterv2_final_results"
)

LOCK_DIR = (
    REPO
    / "baseline_lock"
    / "posterv2_final_baseline_lock_v1"
)

PER_SEED_CSV = (
    AGGREGATE_DIR
    / "posterv2_per_seed_results.csv"
)

SUMMARY_FILES = [
    "posterv2_per_seed_results.csv",
    "posterv2_dataset_summary.csv",
    "posterv2_final_results_table.md",
    "posterv2_final_results.json",
    "aggregation_audit.txt",
]

SOURCE_CANDIDATES = [
    REPO / "aggregate_posterv2_final_results.py",
    REPO / "main_affectnet7_locked_full_eval.py",
    REPO / "main_affectnet8_locked_full_eval.py",
    REPO / "main_rafdb_official_code_full_eval.py",
    REPO / "main_fer2013_locked_full_eval.py",
    REPO / "main_expw_locked_full_eval.py",
    REPO / "datasets/affectnet_manifest.py",
    REPO / "datasets/affectnet8_manifest.py",
    REPO / "datasets/rafdb_manifest.py",
    REPO / "datasets/fer2013_manifest.py",
    REPO / "datasets/expw_manifest.py",
    REPO / "evaluation/fer_metrics.py",
    REPO / "models/PosterV2_7cls.py",
    REPO / "models/PosterV2_8cls.py",
    REPO / "models/pretrained_loader.py",
    REPO / "models/ir50.py",
    REPO / "models/mobilefacenet.py",
    REPO / "data_preprocessing/sam.py",
    REPO / "models/pretrain/ir50.pth",
    REPO / "models/pretrain/mobilefacenet_model_best.pth.tar",
]

PROTOCOL_PATHS = [
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "AffectNet/train_7class.csv"
    ),
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "AffectNet/val_7class.csv"
    ),
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "AffectNet/train_8class.csv"
    ),
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "AffectNet/val_8class.csv"
    ),
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "RAFDB/protocol_benchmark_v1/train.csv"
    ),
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "RAFDB/protocol_benchmark_v1/test.csv"
    ),
]

PROTOCOL_DIRECTORIES = [
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "FER2013_CANONICAL_v1/protocol_v1"
    ),
    Path(
        "/home/hifza/Datasets/FER_locked/"
        "ExpW/protocol_benchmark_v2"
    ),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def resolve_checkpoint(run_dir: Path):
    preferred = (
        run_dir
        / "checkpoints"
        / "best_accuracy.pth"
    )

    if preferred.is_file():
        return preferred

    candidates = sorted(
        run_dir.glob(
            "**/best_accuracy.pth"
        )
    )

    return candidates[0] if candidates else None


def read_exit_code(run_dir: Path):
    path = run_dir / "train_exit_code.txt"

    if not path.is_file():
        return None

    try:
        return int(path.read_text().strip())
    except ValueError:
        return None


def resolve_training_status(
    run_dir: Path,
    log_path: Path,
    checkpoint,
):
    if (
        run_dir
        / "TRAINING_COMPLETED"
    ).is_file():
        return "completed_marker"

    exit_code = read_exit_code(run_dir)

    log_text = ""

    if log_path.is_file():
        log_text = log_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

    legacy_evidence = (
        exit_code == 0
        and checkpoint is not None
        and checkpoint.is_file()
        and (
            "TRAIN_EXIT_CODE=0"
            in log_text
            or "RUN COMPLETED"
            in log_text
        )
    )

    if legacy_evidence:
        return "legacy_completed_evidence"

    if (
        run_dir
        / "TRAINING_FAILED"
    ).is_file():
        return "failed"

    return "unresolved"


if not PER_SEED_CSV.is_file():
    raise FileNotFoundError(
        PER_SEED_CSV
    )

if LOCK_DIR.exists():
    raise RuntimeError(
        f"Lock directory already exists: {LOCK_DIR}\n"
        "Refusing to overwrite an immutable lock."
    )

LOCK_DIR.mkdir(
    parents=True,
    exist_ok=False,
)

SUMMARY_DIR = LOCK_DIR / "summary"
SUMMARY_DIR.mkdir()

SOURCE_DIR = LOCK_DIR / "source_snapshot"
SOURCE_DIR.mkdir()

for filename in SUMMARY_FILES:
    source = AGGREGATE_DIR / filename

    if not source.is_file():
        raise FileNotFoundError(source)

    shutil.copy2(
        source,
        SUMMARY_DIR / filename,
    )


dataframe = pd.read_csv(
    PER_SEED_CSV
)

run_inventory = []
unresolved = []

for _, row in dataframe.iterrows():
    dataset = str(row["dataset"])
    seed = int(row["seed"])
    run_dir = Path(str(row["run_dir"]))
    metric_source = Path(
        str(row["metric_source"])
    )

    checkpoint = resolve_checkpoint(
        run_dir
    )

    epoch_metrics = (
        run_dir
        / "epoch_metrics.csv"
    )

    log_path = (
        LOGS_ROOT
        / f"{run_dir.name}.log"
    )

    status = resolve_training_status(
        run_dir,
        log_path,
        checkpoint,
    )

    if status == "unresolved":
        unresolved.append(
            f"{dataset} seed {seed}"
        )

    entry = {
        "dataset": dataset,
        "seed": seed,
        "run_dir": str(run_dir),
        "training_status": status,
        "train_exit_code": read_exit_code(
            run_dir
        ),
        "metric_source": str(metric_source),
        "metric_sha256": (
            sha256_file(metric_source)
            if metric_source.is_file()
            else None
        ),
        "checkpoint": (
            str(checkpoint)
            if checkpoint
            else None
        ),
        "checkpoint_sha256": (
            sha256_file(checkpoint)
            if checkpoint
            and checkpoint.is_file()
            else None
        ),
        "epoch_metrics": (
            str(epoch_metrics)
            if epoch_metrics.is_file()
            else None
        ),
        "epoch_metrics_sha256": (
            sha256_file(epoch_metrics)
            if epoch_metrics.is_file()
            else None
        ),
        "log": (
            str(log_path)
            if log_path.is_file()
            else None
        ),
        "log_sha256": (
            sha256_file(log_path)
            if log_path.is_file()
            else None
        ),
        "accuracy_pct": (
            None
            if pd.isna(row["accuracy_pct"])
            else float(row["accuracy_pct"])
        ),
        "macro_f1_pct": (
            None
            if pd.isna(row["macro_f1_pct"])
            else float(row["macro_f1_pct"])
        ),
        "balanced_accuracy_pct": (
            None
            if pd.isna(
                row["balanced_accuracy_pct"]
            )
            else float(
                row["balanced_accuracy_pct"]
            )
        ),
        "ece": (
            None
            if pd.isna(row["ece"])
            else float(row["ece"])
        ),
        "selected_epoch": (
            None
            if pd.isna(row["selected_epoch"])
            else int(row["selected_epoch"])
        ),
    }

    run_inventory.append(entry)


if unresolved:
    raise RuntimeError(
        "Cannot create final lock because "
        "the following runs are unresolved:\n"
        + "\n".join(unresolved)
    )


source_inventory = []

for source in SOURCE_CANDIDATES:
    if not source.is_file():
        source_inventory.append(
            {
                "path": str(source),
                "status": "missing",
                "sha256": None,
            }
        )
        continue

    relative_name = (
        str(source.relative_to(REPO))
        .replace("/", "__")
    )

    destination = (
        SOURCE_DIR
        / relative_name
    )

    shutil.copy2(
        source,
        destination,
    )

    source_inventory.append(
        {
            "path": str(source),
            "snapshot": str(
                destination.relative_to(
                    LOCK_DIR
                )
            ),
            "status": "included",
            "sha256": sha256_file(source),
        }
    )


protocol_files = list(
    path
    for path in PROTOCOL_PATHS
    if path.is_file()
)

for directory in PROTOCOL_DIRECTORIES:
    if not directory.is_dir():
        continue

    protocol_files.extend(
        path
        for path in directory.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in {
                ".csv",
                ".json",
                ".md",
                ".sha256",
                ".txt",
            }
        )
    )

protocol_files = sorted(
    set(protocol_files)
)

protocol_inventory = [
    {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    for path in protocol_files
]


metadata = {
    "lock_name": (
        "posterv2_final_baseline_lock_v1"
    ),
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "repository": str(REPO),
    "checkpoint_policy": {
        "primary": (
            "best validation/protocol accuracy"
        ),
        "FER2013": (
            "selected on PublicTest; "
            "reported on PrivateTest"
        ),
        "ExpW": (
            "selected on leakage-clean "
            "validation; reported on "
            "held-out test"
        ),
        "secondary": (
            "best Macro-F1 checkpoints "
            "remain diagnostic and are not "
            "used in the primary table"
        ),
    },
    "runs": run_inventory,
    "sources": source_inventory,
    "protocols": protocol_inventory,
    "notes": [
        (
            "RAF-DB seed 42 is a legacy "
            "completed run: exit code 0, "
            "epoch 200 completion, checkpoint "
            "and frozen evaluation are present, "
            "but the newer completion marker "
            "was not created."
        ),
        (
            "The RAF-DB seed 42 log contains "
            "a cosmetic AffectNet-7 completion "
            "banner inherited from an older "
            "launcher."
        ),
        (
            "Primary table Macro-F1 and "
            "balanced accuracy are computed "
            "from each seed's best-accuracy "
            "checkpoint, not from the separate "
            "best-Macro-F1 checkpoint."
        ),
    ],
}

metadata_path = (
    LOCK_DIR
    / "LOCK_METADATA.json"
)

metadata_path.write_text(
    json.dumps(
        metadata,
        indent=2,
        allow_nan=False,
    ),
    encoding="utf-8",
)


inventory_dataframe = pd.DataFrame(
    run_inventory
)

inventory_dataframe.to_csv(
    LOCK_DIR / "RUN_INVENTORY.csv",
    index=False,
)


all_lock_files = sorted(
    path
    for path in LOCK_DIR.rglob("*")
    if (
        path.is_file()
        and path.name
        != "LOCK_SHA256SUMS.txt"
    )
)

hash_lines = []

for path in all_lock_files:
    relative = path.relative_to(
        LOCK_DIR
    )

    hash_lines.append(
        f"{sha256_file(path)}  {relative}"
    )

(
    LOCK_DIR
    / "LOCK_SHA256SUMS.txt"
).write_text(
    "\n".join(hash_lines) + "\n",
    encoding="utf-8",
)

print("=" * 90)
print("POSTER++ FINAL BASELINE LOCK CREATED")
print("=" * 90)
print("Lock directory:", LOCK_DIR)
print("Runs locked:   ", len(run_inventory))
print("Protocols:     ", len(protocol_inventory))
print("Unresolved:    ", len(unresolved))
print()
print("Training status:")

for entry in run_inventory:
    print(
        f"  {entry['dataset']:12s} "
        f"seed {entry['seed']}: "
        f"{entry['training_status']}"
    )
