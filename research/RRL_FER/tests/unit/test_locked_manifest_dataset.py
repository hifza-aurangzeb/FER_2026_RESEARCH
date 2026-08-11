"""Tests for locked manifest-backed FER datasets."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import default_collate

from rrlfer.data import (
    CRRFTwoViewTransform,
    CRRFViewPolicy,
    LockedFERCRRFDataset,
    LockedProtocolSplit,
    get_locked_protocol_split,
    load_locked_manifest_records,
)


class TestLockedManifestRecords(unittest.TestCase):
    def test_absolute_and_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_root = root / "images"
            image_root.mkdir()

            image_path = image_root / "sample.png"

            Image.new(
                "RGB",
                (16, 16),
                color=(100, 120, 140),
            ).save(image_path)

            manifest = root / "manifest.csv"

            with manifest.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "split",
                        "path",
                        "label",
                        "image",
                        "class_name",
                    ],
                )

                writer.writeheader()
                writer.writerow(
                    {
                        "split": "train",
                        "path": "sample.png",
                        "label": "2",
                        "image": "sample.png",
                        "class_name": "sad",
                    }
                )

            specification = LockedProtocolSplit(
                key="temporary",
                dataset="Temporary",
                protocol="temporary",
                split="train",
                manifest_path=manifest,
                path_column="path",
                label_column="label",
                sample_id_column="image",
                class_name_column="class_name",
                num_classes=7,
                image_root=image_root,
            )

            records = load_locked_manifest_records(
                specification
            )

            self.assertEqual(len(records), 1)
            self.assertEqual(
                records[0].image_path,
                image_path,
            )
            self.assertEqual(records[0].label, 2)
            self.assertEqual(
                records[0].class_name,
                "sad",
            )

    def test_registry_uses_locked_protocols(self) -> None:
        affectnet = get_locked_protocol_split(
            "affectnet7",
            "train",
        )

        fer2013 = get_locked_protocol_split(
            "fer2013",
            "val",
        )

        expw = get_locked_protocol_split(
            "expw_v2",
            "test",
        )

        self.assertEqual(
            affectnet.label_column,
            "locked_label",
        )

        self.assertEqual(
            fer2013.protocol,
            "FER2013_CANONICAL_v1.0",
        )

        self.assertEqual(
            expw.protocol,
            "ExpW_BENCHMARK_v2.0",
        )


class TestRealLockedDataset(unittest.TestCase):
    @staticmethod
    def _policy() -> CRRFViewPolicy:
        return CRRFViewPolicy(
            horizontal_flip_probability=0.0,
            brightness_jitter=0.0,
            contrast_jitter=0.0,
            saturation_jitter=0.0,
            erase_probability=0.0,
            blur_probability=0.0,
        )

    def test_real_affectnet_records_and_collation(
        self,
    ) -> None:
        transform = CRRFTwoViewTransform(
            image_size=(32, 32),
            field_size=(14, 14),
            student_policy=self._policy(),
            teacher_policy=self._policy(),
        )

        dataset = LockedFERCRRFDataset(
            protocol_key="affectnet7",
            split="train",
            transform=transform,
            base_seed=42,
            max_samples=2,
        )

        first = dataset[0]
        second = dataset[1]

        batch = default_collate(
            [first, second]
        )

        self.assertEqual(
            tuple(batch.views.student.image.shape),
            (2, 3, 32, 32),
        )

        self.assertEqual(
            tuple(batch.label.shape),
            (2,),
        )

        self.assertEqual(
            dataset.augmentation_seed(0),
            dataset.augmentation_seed(0),
        )

        initial_seed = dataset.augmentation_seed(0)

        dataset.set_epoch(1)

        self.assertNotEqual(
            initial_seed,
            dataset.augmentation_seed(0),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
