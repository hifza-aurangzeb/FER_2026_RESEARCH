"""Manifest-backed datasets for the locked RRL-FER protocols."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from .crrf_views import (
    CRRFTwoViewOutput,
    CRRFTwoViewTransform,
)


@dataclass(frozen=True)
class LockedProtocolSplit:
    """Schema and path contract for one locked dataset split."""

    key: str
    dataset: str
    protocol: str
    split: str
    manifest_path: Path
    path_column: str
    label_column: str
    sample_id_column: str
    class_name_column: Optional[str]
    num_classes: int
    image_root: Optional[Path] = None


@dataclass(frozen=True)
class LockedManifestRecord:
    """Compact validated representation of one manifest row."""

    sample_id: str
    image_path: Path
    label: int
    class_name: str
    manifest_row: int


class LockedFERCRRFSample(NamedTuple):
    """One training sample returned to the DataLoader."""

    views: CRRFTwoViewOutput
    label: int
    sample_id: str
    image_path: str


DATASET_ROOT = Path("/home/hifza/Datasets")
AUDIT_ROOT = DATASET_ROOT / "DATASET_AUDITS"
LOCKED_ROOT = DATASET_ROOT / "FER_locked"


LOCKED_PROTOCOLS: Dict[
    Tuple[str, str],
    LockedProtocolSplit,
] = {
    (
        "affectnet7",
        "train",
    ): LockedProtocolSplit(
        key="affectnet7",
        dataset="AffectNet",
        protocol="7class",
        split="train",
        manifest_path=(
            AUDIT_ROOT
            / "affectnet"
            / "affectnet_locked_7class_train_manifest.csv"
        ),
        path_column="absolute_path",
        label_column="locked_label",
        sample_id_column="split_id",
        class_name_column=None,
        num_classes=7,
    ),
    (
        "affectnet7",
        "val",
    ): LockedProtocolSplit(
        key="affectnet7",
        dataset="AffectNet",
        protocol="7class",
        split="val",
        manifest_path=(
            AUDIT_ROOT
            / "affectnet"
            / "affectnet_locked_7class_val_manifest.csv"
        ),
        path_column="absolute_path",
        label_column="locked_label",
        sample_id_column="split_id",
        class_name_column=None,
        num_classes=7,
    ),
    (
        "affectnet8",
        "train",
    ): LockedProtocolSplit(
        key="affectnet8",
        dataset="AffectNet",
        protocol="8class",
        split="train",
        manifest_path=(
            AUDIT_ROOT
            / "affectnet"
            / "affectnet_locked_8class_train_manifest.csv"
        ),
        path_column="absolute_path",
        label_column="locked_label",
        sample_id_column="split_id",
        class_name_column=None,
        num_classes=8,
    ),
    (
        "affectnet8",
        "val",
    ): LockedProtocolSplit(
        key="affectnet8",
        dataset="AffectNet",
        protocol="8class",
        split="val",
        manifest_path=(
            AUDIT_ROOT
            / "affectnet"
            / "affectnet_locked_8class_val_manifest.csv"
        ),
        path_column="absolute_path",
        label_column="locked_label",
        sample_id_column="split_id",
        class_name_column=None,
        num_classes=8,
    ),
    (
        "rafdb",
        "train",
    ): LockedProtocolSplit(
        key="rafdb",
        dataset="RAF-DB",
        protocol="RAFDB_BENCHMARK_v1",
        split="train",
        manifest_path=(
            LOCKED_ROOT
            / "RAFDB"
            / "protocol_benchmark_v1"
            / "train.csv"
        ),
        path_column="path",
        label_column="label",
        sample_id_column="image",
        class_name_column="class_name",
        num_classes=7,
        image_root=LOCKED_ROOT / "RAFDB" / "DATASET",
    ),
    (
        "rafdb",
        "test",
    ): LockedProtocolSplit(
        key="rafdb",
        dataset="RAF-DB",
        protocol="RAFDB_BENCHMARK_v1",
        split="test",
        manifest_path=(
            LOCKED_ROOT
            / "RAFDB"
            / "protocol_benchmark_v1"
            / "test.csv"
        ),
        path_column="path",
        label_column="label",
        sample_id_column="image",
        class_name_column="class_name",
        num_classes=7,
        image_root=LOCKED_ROOT / "RAFDB" / "DATASET",
    ),
    (
        "fer2013",
        "train",
    ): LockedProtocolSplit(
        key="fer2013",
        dataset="FER2013",
        protocol="FER2013_CANONICAL_v1.0",
        split="train",
        manifest_path=(
            LOCKED_ROOT
            / "FER2013_CANONICAL_v1"
            / "protocol_v1"
            / "train.csv"
        ),
        path_column="path",
        label_column="label",
        sample_id_column="path",
        class_name_column="class_name",
        num_classes=7,
        image_root=(
            LOCKED_ROOT
            / "FER2013_CANONICAL_v1"
        ),
    ),
    (
        "fer2013",
        "val",
    ): LockedProtocolSplit(
        key="fer2013",
        dataset="FER2013",
        protocol="FER2013_CANONICAL_v1.0",
        split="val",
        manifest_path=(
            LOCKED_ROOT
            / "FER2013_CANONICAL_v1"
            / "protocol_v1"
            / "val.csv"
        ),
        path_column="path",
        label_column="label",
        sample_id_column="path",
        class_name_column="class_name",
        num_classes=7,
        image_root=(
            LOCKED_ROOT
            / "FER2013_CANONICAL_v1"
        ),
    ),
    (
        "fer2013",
        "test",
    ): LockedProtocolSplit(
        key="fer2013",
        dataset="FER2013",
        protocol="FER2013_CANONICAL_v1.0",
        split="test",
        manifest_path=(
            LOCKED_ROOT
            / "FER2013_CANONICAL_v1"
            / "protocol_v1"
            / "test.csv"
        ),
        path_column="path",
        label_column="label",
        sample_id_column="path",
        class_name_column="class_name",
        num_classes=7,
        image_root=(
            LOCKED_ROOT
            / "FER2013_CANONICAL_v1"
        ),
    ),
    (
        "expw_v2",
        "train",
    ): LockedProtocolSplit(
        key="expw_v2",
        dataset="ExpW",
        protocol="ExpW_BENCHMARK_v2.0",
        split="train",
        manifest_path=(
            LOCKED_ROOT
            / "ExpW"
            / "protocol_benchmark_v2"
            / "train.csv"
        ),
        path_column="current_absolute_path",
        label_column="label",
        sample_id_column="source_split_id",
        class_name_column="class_name",
        num_classes=7,
    ),
    (
        "expw_v2",
        "val",
    ): LockedProtocolSplit(
        key="expw_v2",
        dataset="ExpW",
        protocol="ExpW_BENCHMARK_v2.0",
        split="val",
        manifest_path=(
            LOCKED_ROOT
            / "ExpW"
            / "protocol_benchmark_v2"
            / "val.csv"
        ),
        path_column="current_absolute_path",
        label_column="label",
        sample_id_column="source_split_id",
        class_name_column="class_name",
        num_classes=7,
    ),
    (
        "expw_v2",
        "test",
    ): LockedProtocolSplit(
        key="expw_v2",
        dataset="ExpW",
        protocol="ExpW_BENCHMARK_v2.0",
        split="test",
        manifest_path=(
            LOCKED_ROOT
            / "ExpW"
            / "protocol_benchmark_v2"
            / "test.csv"
        ),
        path_column="current_absolute_path",
        label_column="label",
        sample_id_column="source_split_id",
        class_name_column="class_name",
        num_classes=7,
    ),
}


def get_locked_protocol_split(
    key: str,
    split: str,
) -> LockedProtocolSplit:
    """Return one explicit locked split contract."""

    normalized_key = key.strip().lower()
    normalized_split = split.strip().lower()

    lookup_key = (
        normalized_key,
        normalized_split,
    )

    if lookup_key not in LOCKED_PROTOCOLS:
        available = ", ".join(
            f"{dataset_key}:{dataset_split}"
            for dataset_key, dataset_split
            in sorted(LOCKED_PROTOCOLS)
        )

        raise KeyError(
            f"Unknown locked split {lookup_key}. "
            f"Available: {available}"
        )

    return LOCKED_PROTOCOLS[lookup_key]


def _resolve_image_path(
    raw_path: str,
    specification: LockedProtocolSplit,
) -> Path:
    path = Path(raw_path)

    if path.is_absolute():
        return path

    if specification.image_root is None:
        raise ValueError(
            f"{specification.key}:{specification.split} "
            "contains relative image paths but has no image root."
        )

    return specification.image_root / path


def load_locked_manifest_records(
    specification: LockedProtocolSplit,
    *,
    max_samples: Optional[int] = None,
) -> List[LockedManifestRecord]:
    """Read and validate a locked CSV manifest."""

    if max_samples is not None and max_samples <= 0:
        raise ValueError(
            "max_samples must be positive when supplied."
        )

    manifest_path = specification.manifest_path

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Locked manifest does not exist: {manifest_path}"
        )

    records: List[LockedManifestRecord] = []
    seen_sample_ids = set()

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(
                f"Manifest has no header: {manifest_path}"
            )

        required_columns = {
            specification.path_column,
            specification.label_column,
            specification.sample_id_column,
        }

        if specification.class_name_column is not None:
            required_columns.add(
                specification.class_name_column
            )

        missing_columns = (
            required_columns - set(reader.fieldnames)
        )

        if missing_columns:
            raise ValueError(
                f"{manifest_path} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        for manifest_row, row in enumerate(
            reader,
            start=2,
        ):
            if (
                "split" in row
                and row["split"].strip().lower()
                != specification.split
            ):
                raise ValueError(
                    f"Unexpected split at {manifest_path}:"
                    f"{manifest_row}: {row['split']!r}"
                )

            if (
                "protocol" in row
                and row["protocol"].strip()
                and row["protocol"].strip()
                != specification.protocol
            ):
                raise ValueError(
                    f"Unexpected protocol at {manifest_path}:"
                    f"{manifest_row}: {row['protocol']!r}"
                )

            sample_id = row[
                specification.sample_id_column
            ].strip()

            if not sample_id:
                raise ValueError(
                    f"Empty sample ID at {manifest_path}:"
                    f"{manifest_row}"
                )

            if sample_id in seen_sample_ids:
                raise ValueError(
                    f"Duplicate sample ID {sample_id!r} "
                    f"in {manifest_path}"
                )

            seen_sample_ids.add(sample_id)

            try:
                label = int(
                    row[specification.label_column]
                )
            except ValueError as error:
                raise ValueError(
                    f"Invalid label at {manifest_path}:"
                    f"{manifest_row}"
                ) from error

            if not (
                0 <= label < specification.num_classes
            ):
                raise ValueError(
                    f"Out-of-range label {label} at "
                    f"{manifest_path}:{manifest_row}"
                )

            raw_path = row[
                specification.path_column
            ].strip()

            if not raw_path:
                raise ValueError(
                    f"Empty image path at {manifest_path}:"
                    f"{manifest_row}"
                )

            class_name = ""

            if specification.class_name_column is not None:
                class_name = row[
                    specification.class_name_column
                ].strip()

            records.append(
                LockedManifestRecord(
                    sample_id=sample_id,
                    image_path=_resolve_image_path(
                        raw_path,
                        specification,
                    ),
                    label=label,
                    class_name=class_name,
                    manifest_row=manifest_row,
                )
            )

            if (
                max_samples is not None
                and len(records) >= max_samples
            ):
                break

    if not records:
        raise ValueError(
            f"Manifest contains no records: {manifest_path}"
        )

    return records


class LockedFERCRRFDataset(Dataset):
    """Manifest-backed two-view CRRF training dataset."""

    def __init__(
        self,
        *,
        protocol_key: str,
        split: str,
        transform: CRRFTwoViewTransform,
        base_seed: int,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.specification = get_locked_protocol_split(
            protocol_key,
            split,
        )

        self.transform = transform
        self.base_seed = int(base_seed)
        self.epoch = 0

        self.records = load_locked_manifest_records(
            self.specification,
            max_samples=max_samples,
        )

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError(
                "Dataset epoch must be non-negative."
            )

        self.epoch = int(epoch)

    def augmentation_seed(self, index: int) -> int:
        if index < 0 or index >= len(self):
            raise IndexError(index)

        modulus = 2**63 - 1

        return int(
            (
                self.base_seed
                + self.epoch * 1_000_003
                + index * 97
            )
            % modulus
        )

    def __getitem__(
        self,
        index: int,
    ) -> LockedFERCRRFSample:
        record = self.records[index]

        if not record.image_path.is_file():
            raise FileNotFoundError(
                "Locked image is missing. "
                f"sample_id={record.sample_id}, "
                f"path={record.image_path}, "
                f"manifest={self.specification.manifest_path}, "
                f"row={record.manifest_row}"
            )

        try:
            with Image.open(record.image_path) as image:
                image = image.convert("RGB")

                generator = torch.Generator()
                generator.manual_seed(
                    self.augmentation_seed(index)
                )

                views = self.transform(
                    image,
                    generator=generator,
                )

        except Exception as error:
            raise RuntimeError(
                "Unable to load locked FER image. "
                f"sample_id={record.sample_id}, "
                f"path={record.image_path}"
            ) from error

        return LockedFERCRRFSample(
            views=views,
            label=record.label,
            sample_id=record.sample_id,
            image_path=str(record.image_path),
        )
