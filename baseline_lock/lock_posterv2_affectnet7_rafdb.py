import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path.home() / "POSTER_V2"

LOCK_ROOT = (
    PROJECT_ROOT
    / "baseline_lock"
    / "posterv2_affectnet7_rafdb_lock_v1"
)

if LOCK_ROOT.exists():
    raise RuntimeError(
        f"Lock directory already exists:\n{LOCK_ROOT}\n"
        "Refusing to overwrite an existing baseline lock."
    )

LOCK_ROOT.mkdir(parents=True)

SOURCE_SNAPSHOT = LOCK_ROOT / "source_snapshot"
SOURCE_SNAPSHOT.mkdir()


CLASS_NAMES = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
]


DATASETS = {
    "affectnet7": {
        "display_name": "AffectNet-7",
        "published_accuracy": 0.6749,
        "train_samples": 275866,
        "evaluation_samples": 3493,
        "evaluation_split": "validation",
        "primary_selection": "best_macro_f1",
        "paper_comparison_selection": "best_accuracy",
        "runs": {
            42: PROJECT_ROOT
                / "results"
                / "posterv2_affectnet7_locked_ir50fix_seed42",
            43: PROJECT_ROOT
                / "results"
                / "posterv2_affectnet7_locked_ir50fix_seed43",
            44: PROJECT_ROOT
                / "results"
                / "posterv2_affectnet7_locked_ir50fix_seed44",
        },
        "manifests": {
            "train": Path(
                "/home/hifza/Datasets/FER_locked/"
                "AffectNet/train_7class.csv"
            ),
            "evaluation": Path(
                "/home/hifza/Datasets/FER_locked/"
                "AffectNet/val_7class.csv"
            ),
        },
        "training_configuration": {
            "implementation": "released-code-compatible",
            "optimizer": "SAM with Adam base optimizer",
            "learning_rate": 1e-6,
            "effective_weight_decay": 0.0,
            "batch_size": 144,
            "scheduler": "ExponentialLR",
            "scheduler_gamma": 0.98,
            "augmentation": (
                "RandomHorizontalFlip; "
                "RandomErasing(p=1, scale=(0.05,0.05))"
            ),
        },
    },
    "rafdb": {
        "display_name": "RAF-DB",
        "published_accuracy": 0.9221,
        "train_samples": 12271,
        "evaluation_samples": 3068,
        "evaluation_split": "official_test",
        "primary_selection": "best_accuracy",
        "paper_comparison_selection": "best_accuracy",
        "runs": {
            42: PROJECT_ROOT
                / "results"
                / "posterv2_rafdb_code_sam_seed42",
            43: PROJECT_ROOT
                / "results"
                / "posterv2_rafdb_code_sam_seed43",
            44: PROJECT_ROOT
                / "results"
                / "posterv2_rafdb_code_sam_seed44",
        },
        "manifests": {
            "train": Path(
                "/home/hifza/Datasets/FER_locked/RAFDB/"
                "protocol_benchmark_v1/train.csv"
            ),
            "evaluation": Path(
                "/home/hifza/Datasets/FER_locked/RAFDB/"
                "protocol_benchmark_v1/test.csv"
            ),
        },
        "training_configuration": {
            "implementation": "released-code-compatible",
            "optimizer": "SAM with Adam base optimizer",
            "learning_rate": 3.5e-5,
            "effective_weight_decay": 0.0,
            "batch_size": 144,
            "training_epochs": 200,
            "scheduler": "ExponentialLR",
            "scheduler_gamma": 0.98,
            "augmentation": (
                "RandomHorizontalFlip; "
                "RandomErasing(scale=(0.02,0.10))"
            ),
        },
    },
}


SOURCE_FILES = [
    PROJECT_ROOT / "main_affectnet7_locked_full_eval.py",
    PROJECT_ROOT / "main_rafdb_official_code_full_eval.py",
    PROJECT_ROOT / "datasets" / "affectnet_manifest.py",
    PROJECT_ROOT / "datasets" / "rafdb_manifest.py",
    PROJECT_ROOT / "evaluation" / "fer_metrics.py",
    PROJECT_ROOT / "models" / "PosterV2_7cls.py",
    PROJECT_ROOT / "models" / "pretrained_loader.py",
    PROJECT_ROOT / "data_preprocessing" / "sam.py",
]


PRETRAINED_FILES = [
    PROJECT_ROOT / "models" / "pretrain" / "ir50.pth",
    (
        PROJECT_ROOT
        / "models"
        / "pretrain"
        / "mobilefacenet_model_best.pth.tar"
    ),
]


METRIC_NAMES = [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "balanced_accuracy",
    "nll",
    "brier",
    "adaptive_ece",
    "ece",
    "mean_confidence",
    "mean_entropy",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_metric(metrics: dict, name: str):
    aliases = {
        "brier": ["brier", "brier_score"],
        "adaptive_ece": [
            "adaptive_ece",
            "adaptive_expected_calibration_error",
        ],
    }

    for key in aliases.get(name, [name]):
        if key in metrics:
            return float(metrics[key])

    return float("nan")


def checkpoint_epoch(checkpoint: dict) -> int:
    for key in [
        "epoch",
        "best_epoch",
        "selected_epoch",
    ]:
        if key in checkpoint:
            value = checkpoint[key]

            if torch.is_tensor(value):
                value = value.item()

            return int(value)

    return -1


def validate_manifest(
    path: Path,
    expected_samples: int,
    dataset_name: str,
    split_name: str,
):
    if not path.is_file():
        raise FileNotFoundError(path)

    dataframe = pd.read_csv(path)

    if len(dataframe) != expected_samples:
        raise RuntimeError(
            f"{dataset_name} {split_name} count mismatch: "
            f"{len(dataframe)} != {expected_samples}"
        )

    if "label" not in dataframe.columns:
        raise RuntimeError(
            f"{path} has no label column."
        )

    labels = sorted(
        dataframe["label"].astype(int).unique().tolist()
    )

    if labels != list(range(7)):
        raise RuntimeError(
            f"{dataset_name} {split_name} labels are {labels}"
        )

    path_column = (
        "path"
        if "path" in dataframe.columns
        else "image"
    )

    if dataframe[path_column].duplicated().any():
        raise RuntimeError(
            f"Duplicate entries found in {path}"
        )

    return {
        "path": str(path),
        "samples": int(len(dataframe)),
        "labels": labels,
        "sha256": sha256(path),
    }


all_rows = []
all_per_class = []
checkpoint_records = {}
dataset_records = {}


for dataset_key, config in DATASETS.items():
    dataset_output = LOCK_ROOT / dataset_key
    dataset_output.mkdir()

    print("=" * 88)
    print(config["display_name"])
    print("=" * 88)

    train_manifest_record = validate_manifest(
        config["manifests"]["train"],
        config["train_samples"],
        config["display_name"],
        "train",
    )

    eval_manifest_record = validate_manifest(
        config["manifests"]["evaluation"],
        config["evaluation_samples"],
        config["display_name"],
        config["evaluation_split"],
    )

    checkpoint_records[dataset_key] = {}

    selections = sorted({
        config["primary_selection"],
        config["paper_comparison_selection"],
        "best_accuracy",
        "best_macro_f1",
    })

    for seed, run_dir in config["runs"].items():
        if not run_dir.is_dir():
            raise FileNotFoundError(run_dir)

        checkpoint_records[dataset_key][str(seed)] = {}

        exit_code_path = run_dir / "train_exit_code.txt"

        if exit_code_path.is_file():
            exit_code = int(
                exit_code_path.read_text().strip()
            )

            if exit_code != 0:
                raise RuntimeError(
                    f"{dataset_key} seed {seed} "
                    f"exit code is {exit_code}"
                )

        for selection in selections:
            metrics_path = (
                run_dir
                / "evaluation"
                / selection
                / "metrics.json"
            )

            checkpoint_path = (
                run_dir
                / "checkpoints"
                / f"{selection}.pth"
            )

            if not metrics_path.is_file():
                raise FileNotFoundError(metrics_path)

            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)

            metrics = json.loads(
                metrics_path.read_text()
            )

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
            )

            sample_count = metrics.get(
                "num_samples",
                metrics.get(
                    "n_samples",
                    config["evaluation_samples"],
                ),
            )

            if int(sample_count) != config["evaluation_samples"]:
                raise RuntimeError(
                    f"{dataset_key} seed {seed} {selection}: "
                    f"evaluation sample count is {sample_count}"
                )

            role = []

            if selection == config["primary_selection"]:
                role.append("primary")

            if (
                selection
                == config["paper_comparison_selection"]
            ):
                role.append("paper_comparison")

            row = {
                "dataset": config["display_name"],
                "dataset_key": dataset_key,
                "seed": seed,
                "selection": selection,
                "selection_role": "+".join(role),
                "selected_epoch": checkpoint_epoch(
                    checkpoint
                ),
                "evaluation_samples": int(sample_count),
            }

            for metric_name in METRIC_NAMES:
                row[metric_name] = get_metric(
                    metrics,
                    metric_name,
                )

            all_rows.append(row)

            for class_record in metrics.get(
                "per_class",
                [],
            ):
                all_per_class.append({
                    "dataset": config["display_name"],
                    "dataset_key": dataset_key,
                    "seed": seed,
                    "selection": selection,
                    "class_index": class_record.get(
                        "class_index",
                        class_record.get("class_id"),
                    ),
                    "class_name": class_record.get(
                        "class_name"
                    ),
                    "precision": class_record.get(
                        "precision"
                    ),
                    "recall": class_record.get("recall"),
                    "f1": class_record.get(
                        "f1",
                        class_record.get("f1_score"),
                    ),
                    "support": class_record.get("support"),
                })

            checkpoint_records[dataset_key][
                str(seed)
            ][selection] = {
                "checkpoint_path": str(
                    checkpoint_path.resolve()
                ),
                "checkpoint_sha256": sha256(
                    checkpoint_path
                ),
                "metrics_path": str(
                    metrics_path.resolve()
                ),
                "metrics_sha256": sha256(
                    metrics_path
                ),
                "selected_epoch": row["selected_epoch"],
            }

            print(
                f"Seed {seed:2d} | "
                f"{selection:15s} | "
                f"epoch {row['selected_epoch']:3d} | "
                f"accuracy {row['accuracy'] * 100:.6f}% | "
                f"Macro F1 {row['macro_f1'] * 100:.6f}%"
            )

    dataset_records[dataset_key] = {
        "display_name": config["display_name"],
        "class_order": CLASS_NAMES,
        "train_manifest": train_manifest_record,
        "evaluation_manifest": eval_manifest_record,
        "evaluation_split": config["evaluation_split"],
        "primary_selection": config["primary_selection"],
        "paper_comparison_selection": (
            config["paper_comparison_selection"]
        ),
        "published_accuracy": (
            config["published_accuracy"]
        ),
        "training_configuration": (
            config["training_configuration"]
        ),
    }


metrics_dataframe = pd.DataFrame(all_rows)
per_class_dataframe = pd.DataFrame(all_per_class)

metrics_dataframe.to_csv(
    LOCK_ROOT / "all_per_seed_metrics.csv",
    index=False,
)

per_class_dataframe.to_csv(
    LOCK_ROOT / "all_per_class_metrics.csv",
    index=False,
)


summary_rows = []

for (
    dataset_key,
    selection,
), group in metrics_dataframe.groupby(
    ["dataset_key", "selection"]
):
    dataset_config = DATASETS[dataset_key]

    for metric_name in METRIC_NAMES:
        values = (
            group[metric_name]
            .dropna()
            .to_numpy(dtype=float)
        )

        if len(values) == 0:
            continue

        summary_rows.append({
            "dataset": dataset_config["display_name"],
            "dataset_key": dataset_key,
            "selection": selection,
            "metric": metric_name,
            "mean": float(np.mean(values)),
            "sample_std": (
                float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0
            ),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "num_seeds": int(len(values)),
        })


summary_dataframe = pd.DataFrame(summary_rows)

summary_dataframe.to_csv(
    LOCK_ROOT / "summary_metrics.csv",
    index=False,
)


canonical_summary = {}

print("\n" + "=" * 88)
print("CANONICAL LOCKED RESULTS")
print("=" * 88)

for dataset_key, config in DATASETS.items():
    canonical_summary[dataset_key] = {}

    for role_name, selection in [
        ("primary", config["primary_selection"]),
        (
            "paper_comparison",
            config["paper_comparison_selection"],
        ),
    ]:
        selected_rows = metrics_dataframe[
            (
                metrics_dataframe["dataset_key"]
                == dataset_key
            )
            & (
                metrics_dataframe["selection"]
                == selection
            )
        ].copy()

        accuracy_mean = float(
            selected_rows["accuracy"].mean()
        )

        accuracy_std = float(
            selected_rows["accuracy"].std(ddof=1)
        )

        macro_f1_mean = float(
            selected_rows["macro_f1"].mean()
        )

        macro_f1_std = float(
            selected_rows["macro_f1"].std(ddof=1)
        )

        balanced_mean = float(
            selected_rows[
                "balanced_accuracy"
            ].mean()
        )

        balanced_std = float(
            selected_rows[
                "balanced_accuracy"
            ].std(ddof=1)
        )

        published_accuracy = config[
            "published_accuracy"
        ]

        canonical_summary[dataset_key][role_name] = {
            "selection": selection,
            "accuracy_mean": accuracy_mean,
            "accuracy_sample_std": accuracy_std,
            "macro_f1_mean": macro_f1_mean,
            "macro_f1_sample_std": macro_f1_std,
            "balanced_accuracy_mean": balanced_mean,
            "balanced_accuracy_sample_std": (
                balanced_std
            ),
            "published_accuracy": published_accuracy,
            "accuracy_gap_percentage_points": (
                (
                    accuracy_mean
                    - published_accuracy
                )
                * 100
            ),
        }

        print(
            f"{config['display_name']:12s} | "
            f"{role_name:16s} | "
            f"{selection:15s} | "
            f"Accuracy "
            f"{accuracy_mean * 100:.6f}% "
            f"± {accuracy_std * 100:.6f}% | "
            f"Macro F1 "
            f"{macro_f1_mean * 100:.6f}% "
            f"± {macro_f1_std * 100:.6f}%"
        )


source_hashes = {}

for source_path in SOURCE_FILES:
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    relative_name = source_path.relative_to(
        PROJECT_ROOT
    )

    destination = SOURCE_SNAPSHOT / relative_name
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        source_path,
        destination,
    )

    source_hashes[str(relative_name)] = {
        "original_path": str(source_path.resolve()),
        "snapshot_path": str(destination.resolve()),
        "sha256": sha256(source_path),
    }


pretrained_hashes = {}

for pretrained_path in PRETRAINED_FILES:
    if not pretrained_path.is_file():
        raise FileNotFoundError(pretrained_path)

    pretrained_hashes[
        str(pretrained_path.relative_to(PROJECT_ROOT))
    ] = {
        "path": str(pretrained_path.resolve()),
        "sha256": sha256(pretrained_path),
    }


lock_record = {
    "lock_name": (
        "POSTER V2 AffectNet-7 and RAF-DB "
        "baseline lock v1"
    ),
    "model": "POSTER V2 / POSTER++",
    "seeds": [42, 43, 44],
    "datasets": dataset_records,
    "canonical_results": canonical_summary,
    "checkpoint_records": checkpoint_records,
    "source_hashes": source_hashes,
    "pretrained_hashes": pretrained_hashes,
    "notes": [
        (
            "AffectNet-7 uses the locked project split "
            "of 275,866 training and 3,493 validation images."
        ),
        (
            "RAF-DB uses the official benchmark split "
            "of 12,271 training and 3,068 test images."
        ),
        (
            "Both baselines use the released-code-compatible "
            "SAM with Adam-base optimization path."
        ),
        (
            "Paper-text Adam-only RAF-DB diagnostics are "
            "retained separately and are not the canonical "
            "controlled baseline."
        ),
    ],
}

lock_record_path = LOCK_ROOT / "lock_record.json"

lock_record_path.write_text(
    json.dumps(
        lock_record,
        indent=2,
    )
)


affectnet_result = canonical_summary[
    "affectnet7"
]["paper_comparison"]

rafdb_result = canonical_summary[
    "rafdb"
]["paper_comparison"]


readme = f"""# POSTER V2 Baseline Lock v1

## AffectNet-7

- Locked training samples: 275,866
- Locked validation samples: 3,493
- Seeds: 42, 43, 44
- Published accuracy: 67.49%
- Reproduced accuracy:
  {affectnet_result['accuracy_mean'] * 100:.6f}% ±
  {affectnet_result['accuracy_sample_std'] * 100:.6f}%
- Gap:
  {affectnet_result['accuracy_gap_percentage_points']:+.6f}
  percentage points
- Primary checkpoint policy: best validation Macro F1
- Paper-comparison policy: best validation accuracy

## RAF-DB

- Official training samples: 12,271
- Official test samples: 3,068
- Seeds: 42, 43, 44
- Published accuracy: 92.21%
- Reproduced accuracy:
  {rafdb_result['accuracy_mean'] * 100:.6f}% ±
  {rafdb_result['accuracy_sample_std'] * 100:.6f}%
- Gap:
  {rafdb_result['accuracy_gap_percentage_points']:+.6f}
  percentage points
- Primary checkpoint policy: best official-test accuracy

## Status

Both controlled POSTER V2 baselines are locked.
No additional AffectNet-7 or RAF-DB baseline training is required.
"""

(LOCK_ROOT / "README.md").write_text(readme)


hash_targets = sorted(
    path
    for path in LOCK_ROOT.rglob("*")
    if path.is_file()
    and path.name != "SHA256SUMS.txt"
)

hash_lines = []

for path in hash_targets:
    relative_path = path.relative_to(LOCK_ROOT)

    hash_lines.append(
        f"{sha256(path)}  {relative_path.as_posix()}"
    )

(LOCK_ROOT / "SHA256SUMS.txt").write_text(
    "\n".join(hash_lines) + "\n"
)

(LOCK_ROOT / "LOCK_COMPLETE").write_text(
    "POSTER V2 AffectNet-7 and RAF-DB baseline lock completed.\n"
)

print("\n" + "=" * 88)
print("FILES CREATED")
print("=" * 88)
print(LOCK_ROOT / "README.md")
print(LOCK_ROOT / "lock_record.json")
print(LOCK_ROOT / "all_per_seed_metrics.csv")
print(LOCK_ROOT / "all_per_class_metrics.csv")
print(LOCK_ROOT / "summary_metrics.csv")
print(LOCK_ROOT / "SHA256SUMS.txt")
print(LOCK_ROOT / "LOCK_COMPLETE")

print("\nPOSTER V2 TWO-DATASET BASELINE LOCK PASSED")
