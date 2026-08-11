"""Aggregate the Phase 4S internal-validation scale screen."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch


ROOT = Path(
    "audits/phase4/"
    "phase4s_internal_scale_screen_e12_s42"
)

SCALES = (
    "0.064",
    "0.128",
    "0.256",
)

EXPECTED_EPOCHS = 12
EXPECTED_EVALUATION_COUNT = 1842
FORBIDDEN_TEST_COUNT = 3068


def load_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def find_training_summary(
    directory: Path,
) -> tuple[Path, Mapping[str, Any]]:
    candidates = []

    for path in directory.rglob("*.json"):
        try:
            payload = load_json(path)
        except Exception:
            continue

        if not isinstance(payload, Mapping):
            continue

        required = {
            "best_accuracy",
            "best_macro_f1",
            "completed_epoch_count",
        }

        if required.issubset(payload):
            candidates.append(
                (path, payload)
            )

    if not candidates:
        raise RuntimeError(
            f"No training summary found in {directory}"
        )

    candidates.sort(
        key=lambda item: (
            "summary" not in item[0].name.lower(),
            len(str(item[0])),
        )
    )

    return candidates[0]


def walk_sample_counts(
    value: Any,
) -> Iterable[int]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if (
                key == "sample_count"
                and isinstance(child, int)
            ):
                yield child

            yield from walk_sample_counts(child)

    elif isinstance(value, list):
        for child in value:
            yield from walk_sample_counts(child)


def collect_sample_counts(
    directory: Path,
) -> set[int]:
    counts: set[int] = set()

    for path in directory.rglob("*.json"):
        try:
            payload = load_json(path)
        except Exception:
            continue

        counts.update(
            walk_sample_counts(payload)
        )

    for path in directory.rglob("*.jsonl"):
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines():
            line = line.strip()

            if not line:
                continue

            try:
                payload = json.loads(line)
            except Exception:
                continue

            counts.update(
                walk_sample_counts(payload)
            )

    return counts


def scalar_from_checkpoint(
    checkpoint_path: Path,
) -> dict[str, float]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    found: dict[str, float] = {}

    def visit(
        value: Any,
        prefix: str,
    ) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                child_prefix = (
                    f"{prefix}.{key}"
                    if prefix
                    else str(key)
                )

                if (
                    str(key).endswith(
                        "fusion.raw_scale"
                    )
                    or str(key) == "raw_scale"
                ):
                    if torch.is_tensor(child):
                        if child.numel() == 1:
                            raw = float(
                                child.detach().item()
                            )

                            scale = math.log1p(
                                math.exp(raw)
                            )

                            found[
                                child_prefix
                            ] = scale

                visit(
                    child,
                    child_prefix,
                )

        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(
                    child,
                    f"{prefix}[{index}]",
                )

    visit(checkpoint, "")

    return found


def resolve_checkpoint(
    directory: Path,
    summary: Mapping[str, Any],
    key: str,
) -> Path:
    value = summary.get(key)

    if value:
        path = Path(str(value))

        if not path.is_absolute():
            if path.exists():
                return path

            candidate = (
                Path.cwd()
                / path
            )

            if candidate.exists():
                return candidate

    filename = (
        "best_macro_f1.pth"
        if key == "best_macro_f1_checkpoint"
        else "best_accuracy.pth"
    )

    matches = list(
        directory.rglob(filename)
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Could not resolve {filename} in "
            f"{directory}; matches={matches}"
        )

    return matches[0]


def main() -> None:
    ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    for scale_text in SCALES:
        candidate_root = (
            ROOT
            / f"gamma_{scale_text}"
        )

        if not candidate_root.exists():
            raise RuntimeError(
                f"Missing candidate: {candidate_root}"
            )

        summary_path, summary = (
            find_training_summary(
                candidate_root
            )
        )

        completed_epochs = int(
            summary["completed_epoch_count"]
        )

        if completed_epochs != EXPECTED_EPOCHS:
            raise RuntimeError(
                f"Scale {scale_text}: expected "
                f"{EXPECTED_EPOCHS} epochs, got "
                f"{completed_epochs}."
            )

        if summary.get("status") != "PASS":
            raise RuntimeError(
                f"Scale {scale_text}: training status "
                f"is {summary.get('status')!r}."
            )

        config = summary.get(
            "config",
            {}
        )

        requested_scale = float(
            config.get(
                "initial_residual_scale",
                scale_text,
            )
        )

        if abs(
            requested_scale
            - float(scale_text)
        ) > 1e-8:
            raise RuntimeError(
                f"Scale-lock mismatch for {scale_text}: "
                f"{requested_scale}"
            )

        if (
            config.get(
                "evaluation_split_override"
            )
            != "train"
        ):
            raise RuntimeError(
                f"Scale {scale_text}: evaluation split "
                "was not the locked training manifest."
            )

        train_indices = config.get(
            "train_indices"
        )

        evaluation_indices = config.get(
            "evaluation_indices"
        )

        if len(train_indices or []) != 10429:
            raise RuntimeError(
                f"Scale {scale_text}: invalid subtrain "
                "index count."
            )

        if len(evaluation_indices or []) != 1842:
            raise RuntimeError(
                f"Scale {scale_text}: invalid internal "
                "validation index count."
            )

        sample_counts = collect_sample_counts(
            candidate_root
        )

        if (
            EXPECTED_EVALUATION_COUNT
            not in sample_counts
        ):
            raise RuntimeError(
                f"Scale {scale_text}: no full "
                "1,842-sample internal evaluation found."
            )

        if FORBIDDEN_TEST_COUNT in sample_counts:
            raise RuntimeError(
                f"Scale {scale_text}: official RAF-DB "
                "test count detected."
            )

        macro_checkpoint = resolve_checkpoint(
            candidate_root,
            summary,
            "best_macro_f1_checkpoint",
        )

        checkpoint_scales = (
            scalar_from_checkpoint(
                macro_checkpoint
            )
        )

        student_scales = [
            value
            for key, value
            in checkpoint_scales.items()
            if "teacher" not in key.lower()
        ]

        checkpoint_scale = (
            student_scales[0]
            if student_scales
            else (
                next(
                    iter(
                        checkpoint_scales.values()
                    ),
                    float("nan"),
                )
            )
        )

        rows.append(
            {
                "requested_initial_scale": (
                    float(scale_text)
                ),
                "checkpoint_scale": (
                    checkpoint_scale
                ),
                "best_accuracy": float(
                    summary["best_accuracy"]
                ),
                "best_macro_f1": float(
                    summary["best_macro_f1"]
                ),
                "completed_epochs": (
                    completed_epochs
                ),
                "evaluation_split": (
                    config.get(
                        "evaluation_split_override"
                    )
                ),
                "subtrain_count": len(
                    train_indices
                ),
                "internal_validation_count": len(
                    evaluation_indices
                ),
                "official_test_count_detected": (
                    FORBIDDEN_TEST_COUNT
                    in sample_counts
                ),
                "best_macro_f1_checkpoint": str(
                    macro_checkpoint
                ),
                "training_summary": str(
                    summary_path
                ),
            }
        )

    ranked = sorted(
        rows,
        key=lambda row: (
            -row["best_macro_f1"],
            -row["best_accuracy"],
            row["requested_initial_scale"],
        ),
    )

    for rank, row in enumerate(
        ranked,
        start=1,
    ):
        row["clean_rank"] = rank

    csv_path = (
        ROOT
        / "phase4s_scale_screen.csv"
    )

    json_path = (
        ROOT
        / "phase4s_scale_screen.json"
    )

    markdown_path = (
        ROOT
        / "phase4s_scale_screen.md"
    )

    fieldnames = [
        "clean_rank",
        "requested_initial_scale",
        "checkpoint_scale",
        "best_accuracy",
        "best_macro_f1",
        "completed_epochs",
        "evaluation_split",
        "subtrain_count",
        "internal_validation_count",
        "official_test_count_detected",
        "best_macro_f1_checkpoint",
        "training_summary",
    ]

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(ranked)

    json_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "scientific_status": (
                    "INTERNAL_SCALE_SCREEN_"
                    "NOT_FINAL_SELECTION"
                ),
                "selection_split": (
                    "locked RAF-DB internal validation"
                ),
                "official_test_used": False,
                "rows": ranked,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 4S Internal Scale Screen",
        "",
        "| Rank | Initial scale | Checkpoint scale "
        "| Accuracy (%) | Macro-F1 (%) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in ranked:
        lines.append(
            "| "
            f"{row['clean_rank']} | "
            f"{row['requested_initial_scale']:.3f} | "
            f"{row['checkpoint_scale']:.6f} | "
            f"{100.0 * row['best_accuracy']:.4f} | "
            f"{100.0 * row['best_macro_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "This table is an internal-validation "
            "clean-metric screen only. It does not "
            "constitute final hyperparameter selection.",
            "",
            "FINAL STATUS: PASS",
        ]
    )

    markdown_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(markdown_path.read_text(
        encoding="utf-8"
    ))

    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print("PHASE 4S AGGREGATION: PASS")


if __name__ == "__main__":
    main()
