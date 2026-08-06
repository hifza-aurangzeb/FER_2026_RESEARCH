"""Create and verify a locked stratified RAF-DB internal split."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
from torch.utils.data import Subset

import rrlfer.training.recipes as recipes_module
from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
    build_locked_evaluation_loader,
)


OUTPUT_ROOT = Path(
    "audits/phase4/"
    "phase4r_internal_validation/"
    "rafdb_split_s20260806"
)

PROTOCOL_KEY = "rafdb"
SPLIT_SEED = 20260806
VALIDATION_FRACTION = 0.15


def resolve_recipe(protocol_key: str) -> Any:
    """Resolve the frozen recipe without assuming one API name."""

    callable_candidates = (
        "get_frozen_training_recipe",
        "get_training_recipe",
        "get_recipe",
        "resolve_recipe",
    )

    for name in callable_candidates:
        function = getattr(
            recipes_module,
            name,
            None,
        )

        if not callable(function):
            continue

        try:
            return function(protocol_key)
        except (KeyError, TypeError, ValueError):
            continue

    mapping_candidates = (
        "FROZEN_TRAINING_RECIPES",
        "TRAINING_RECIPES",
        "RECIPES",
    )

    for name in mapping_candidates:
        mapping = getattr(
            recipes_module,
            name,
            None,
        )

        if isinstance(mapping, Mapping):
            if protocol_key in mapping:
                return mapping[protocol_key]

    available = sorted(
        name
        for name in dir(recipes_module)
        if "recipe" in name.lower()
    )

    raise RuntimeError(
        "Could not resolve the RAF-DB frozen recipe. "
        f"Recipe-related symbols: {available}"
    )


def unwrap_subset(
    dataset: Any,
) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Return base dataset and composed subset indices."""

    composed_indices: Optional[Tuple[int, ...]] = None
    current = dataset

    while isinstance(current, Subset):
        current_indices = tuple(
            int(index)
            for index in current.indices
        )

        if composed_indices is None:
            composed_indices = current_indices
        else:
            composed_indices = tuple(
                current_indices[index]
                for index in composed_indices
            )

        current = current.dataset

    return current, composed_indices


def sequence_attribute(
    dataset: Any,
    names: Sequence[str],
) -> Optional[Sequence[Any]]:
    """Find a dataset sequence attribute with matching length."""

    candidates = [dataset]

    for nested_name in (
        "dataset",
        "base_dataset",
        "source_dataset",
    ):
        nested = getattr(
            dataset,
            nested_name,
            None,
        )

        if nested is not None:
            candidates.append(nested)

    for candidate in candidates:
        for name in names:
            value = getattr(
                candidate,
                name,
                None,
            )

            if value is None:
                continue

            try:
                if len(value) == len(candidate):
                    return value
            except TypeError:
                continue

    return None


def scalar_from_record(
    record: Any,
    keys: Sequence[str],
) -> Optional[Any]:
    """Extract a named scalar from mappings or record objects."""

    if is_dataclass(record):
        record = asdict(record)

    if isinstance(record, Mapping):
        lowered = {
            str(key).lower(): value
            for key, value in record.items()
        }

        for key in keys:
            if key.lower() in lowered:
                return lowered[key.lower()]

    for key in keys:
        if hasattr(record, key):
            return getattr(record, key)

    if isinstance(record, (tuple, list)):
        if len(record) >= 2:
            for candidate in reversed(record):
                if isinstance(
                    candidate,
                    (
                        int,
                        bool,
                    ),
                ):
                    return candidate

                if (
                    torch.is_tensor(candidate)
                    and candidate.numel() == 1
                ):
                    return candidate.item()

    return None


def normalize_scalar(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(
                "Expected scalar tensor, got "
                f"shape={tuple(value.shape)}"
            )

        value = value.item()

    return value


def extract_labels(dataset: Any) -> Tuple[int, ...]:
    """Extract labels without relying on transformed image iteration."""

    base, subset_indices = unwrap_subset(dataset)

    label_sequence = sequence_attribute(
        base,
        (
            "targets",
            "labels",
            "y",
        ),
    )

    labels: Optional[Tuple[int, ...]] = None

    if label_sequence is not None:
        labels = tuple(
            int(normalize_scalar(value))
            for value in label_sequence
        )

    if labels is None:
        records = sequence_attribute(
            base,
            (
                "records",
                "manifest_records",
                "samples",
                "entries",
                "items",
            ),
        )

        if records is not None:
            extracted = []

            for index, record in enumerate(records):
                value = scalar_from_record(
                    record,
                    (
                        "label",
                        "target",
                        "class_index",
                        "class_id",
                        "expression_label",
                        "emotion_label",
                    ),
                )

                if value is None:
                    raise RuntimeError(
                        "Could not extract label from "
                        f"record {index}: {record!r}"
                    )

                extracted.append(
                    int(normalize_scalar(value))
                )

            labels = tuple(extracted)

    if labels is None:
        attributes = sorted(
            vars(base).keys()
        )

        raise RuntimeError(
            "Could not locate labels without loading "
            "transformed samples. Dataset type: "
            f"{type(base).__module__}."
            f"{type(base).__name__}; "
            f"attributes={attributes}"
        )

    if subset_indices is not None:
        labels = tuple(
            labels[index]
            for index in subset_indices
        )

    if len(labels) != len(dataset):
        raise RuntimeError(
            "Label count does not match dataset length: "
            f"{len(labels)} vs {len(dataset)}"
        )

    return labels


def extract_identities(
    dataset: Any,
) -> Tuple[str, ...]:
    """Extract stable sample identities for leakage auditing."""

    base, subset_indices = unwrap_subset(dataset)

    records = sequence_attribute(
        base,
        (
            "records",
            "manifest_records",
            "samples",
            "entries",
            "items",
        ),
    )

    if records is None:
        attributes = sorted(
            vars(base).keys()
        )

        raise RuntimeError(
            "Could not locate manifest records for "
            "cross-split identity verification. "
            f"Dataset={type(base).__name__}; "
            f"attributes={attributes}"
        )

    identities = []

    for index, record in enumerate(records):
        value = scalar_from_record(
            record,
            (
                "image_path",
                "path",
                "filepath",
                "file_path",
                "relative_path",
                "sample_id",
                "image_id",
                "filename",
                "file_name",
            ),
        )

        if value is None:
            raise RuntimeError(
                "Could not extract a stable identity "
                f"from record {index}: {record!r}"
            )

        identities.append(
            str(value)
        )

    if subset_indices is not None:
        identities = [
            identities[index]
            for index in subset_indices
        ]

    if len(identities) != len(dataset):
        raise RuntimeError(
            "Identity count does not match dataset "
            f"length: {len(identities)} vs {len(dataset)}"
        )

    return tuple(identities)


def make_stratified_split(
    labels: Sequence[int],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Create deterministic per-class subtrain/validation indices."""

    by_class: dict[int, list[int]] = defaultdict(list)

    for index, label in enumerate(labels):
        by_class[int(label)].append(index)

    subtrain = []
    validation = []

    for label in sorted(by_class):
        class_indices = list(
            by_class[label]
        )

        rng = random.Random(
            SPLIT_SEED
            + 1009 * int(label)
        )

        rng.shuffle(class_indices)

        validation_count = int(
            round(
                len(class_indices)
                * VALIDATION_FRACTION
            )
        )

        validation_count = max(
            1,
            validation_count,
        )

        validation_count = min(
            len(class_indices) - 1,
            validation_count,
        )

        validation.extend(
            class_indices[:validation_count]
        )

        subtrain.extend(
            class_indices[validation_count:]
        )

    return (
        tuple(sorted(subtrain)),
        tuple(sorted(validation)),
    )


def class_counts(
    labels: Sequence[int],
    indices: Sequence[int],
) -> dict[str, int]:
    counts = Counter(
        int(labels[index])
        for index in indices
    )

    return {
        str(label): int(count)
        for label, count in sorted(
            counts.items()
        )
    }


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def write_json(
    path: Path,
    value: Any,
) -> None:
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    recipe = resolve_recipe(
        PROTOCOL_KEY
    )

    bundle = build_locked_dataloaders(
        recipe=recipe,
        seed=42,
        batch_size=1,
        workers=0,
        train_indices=None,
        evaluation_split=None,
        evaluation_indices=None,
        pin_memory=False,
    )

    train_dataset = bundle.train_dataset

    _, test_dataset, _ = (
        build_locked_evaluation_loader(
            protocol_key=PROTOCOL_KEY,
            split="test",
            batch_size=1,
            workers=0,
            seed=42,
            indices=None,
            pin_memory=False,
        )
    )

    labels = extract_labels(
        train_dataset
    )

    train_identities = extract_identities(
        train_dataset
    )

    test_identities = extract_identities(
        test_dataset
    )

    subtrain_indices, validation_indices = (
        make_stratified_split(labels)
    )

    # Determinism check.
    repeated_subtrain, repeated_validation = (
        make_stratified_split(labels)
    )

    if (
        repeated_subtrain != subtrain_indices
        or repeated_validation
        != validation_indices
    ):
        raise RuntimeError(
            "Deterministic split regeneration failed."
        )

    subtrain_set = set(
        subtrain_indices
    )

    validation_set = set(
        validation_indices
    )

    expected_indices = set(
        range(len(labels))
    )

    overlap = (
        subtrain_set
        & validation_set
    )

    coverage = (
        subtrain_set
        | validation_set
    )

    if overlap:
        raise RuntimeError(
            "Subtrain/internal-validation overlap: "
            f"{len(overlap)} indices."
        )

    if coverage != expected_indices:
        missing = expected_indices - coverage
        extra = coverage - expected_indices

        raise RuntimeError(
            "Internal split coverage failure: "
            f"missing={len(missing)}, "
            f"extra={len(extra)}"
        )

    if (
        len(subtrain_set)
        != len(subtrain_indices)
        or len(validation_set)
        != len(validation_indices)
    ):
        raise RuntimeError(
            "Duplicate indices found."
        )

    train_identity_set = set(
        train_identities
    )

    test_identity_set = set(
        test_identities
    )

    cross_official_overlap = (
        train_identity_set
        & test_identity_set
    )

    if cross_official_overlap:
        preview = sorted(
            cross_official_overlap
        )[:10]

        raise RuntimeError(
            "Locked RAF-DB train/test identity "
            "overlap detected: "
            f"count={len(cross_official_overlap)}, "
            f"examples={preview}"
        )

    all_class_counts = class_counts(
        labels,
        range(len(labels)),
    )

    subtrain_class_counts = class_counts(
        labels,
        subtrain_indices,
    )

    validation_class_counts = class_counts(
        labels,
        validation_indices,
    )

    if (
        set(all_class_counts)
        != set(validation_class_counts)
    ):
        raise RuntimeError(
            "Not all classes are represented in "
            "the internal validation split."
        )

    subtrain_path = (
        OUTPUT_ROOT
        / "rafdb_subtrain_indices_s20260806.json"
    )

    validation_path = (
        OUTPUT_ROOT
        / "rafdb_internal_val_indices_s20260806.json"
    )

    summary_path = (
        OUTPUT_ROOT
        / "rafdb_internal_split_summary.json"
    )

    write_json(
        subtrain_path,
        list(subtrain_indices),
    )

    write_json(
        validation_path,
        list(validation_indices),
    )

    summary = {
        "status": "PASS",
        "protocol_key": PROTOCOL_KEY,
        "source_split": "train",
        "official_test_excluded_from_tuning": True,
        "split_seed": SPLIT_SEED,
        "validation_fraction_requested": (
            VALIDATION_FRACTION
        ),
        "total_train_samples": len(labels),
        "subtrain_samples": len(
            subtrain_indices
        ),
        "internal_validation_samples": len(
            validation_indices
        ),
        "actual_validation_fraction": (
            len(validation_indices)
            / len(labels)
        ),
        "class_counts_full": all_class_counts,
        "class_counts_subtrain": (
            subtrain_class_counts
        ),
        "class_counts_internal_validation": (
            validation_class_counts
        ),
        "subtrain_internal_overlap_count": (
            len(overlap)
        ),
        "complete_train_coverage": (
            coverage == expected_indices
        ),
        "official_train_test_identity_overlap": (
            len(cross_official_overlap)
        ),
        "train_identity_count": len(
            train_identity_set
        ),
        "official_test_identity_count": len(
            test_identity_set
        ),
        "subtrain_indices_sha256": sha256_json(
            list(subtrain_indices)
        ),
        "internal_validation_indices_sha256": (
            sha256_json(
                list(validation_indices)
            )
        ),
    }

    write_json(
        summary_path,
        summary,
    )

    checksum_path = (
        OUTPUT_ROOT
        / "rafdb_internal_split_sha256.txt"
    )

    files = (
        subtrain_path,
        validation_path,
        summary_path,
    )

    checksum_lines = []

    for path in files:
        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        checksum_lines.append(
            f"{digest}  {path.name}"
        )

    checksum_path.write_text(
        "\n".join(checksum_lines)
        + "\n",
        encoding="utf-8",
    )

    print(
        "===== PHASE 4R RAF-DB INTERNAL SPLIT ====="
    )
    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
    )
    print()
    print(
        f"Subtrain indices: {subtrain_path}"
    )
    print(
        "Internal validation indices: "
        f"{validation_path}"
    )
    print(
        f"Summary: {summary_path}"
    )
    print(
        f"SHA256 lock: {checksum_path}"
    )
    print("FINAL STATUS: PASS")


if __name__ == "__main__":
    main()
