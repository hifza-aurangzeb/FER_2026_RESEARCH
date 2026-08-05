"""Regression tests for FER2013 canonical sample identity."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from rrlfer.data import (
    LockedProtocolSplit,
    get_locked_protocol_split,
    load_locked_manifest_records,
)


class TestFER2013ManifestIdentity(unittest.TestCase):
    def test_registry_uses_path_for_all_splits(
        self,
    ) -> None:
        for split in ("train", "val", "test"):
            specification = (
                get_locked_protocol_split(
                    "fer2013",
                    split,
                )
            )

            self.assertEqual(
                specification.sample_id_column,
                "path",
            )

    def test_repeated_filename_is_valid_when_paths_differ(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
                        "row_index",
                        "path",
                        "image",
                        "label",
                        "class_name",
                    ],
                )

                writer.writeheader()

                writer.writerow(
                    {
                        "split": "train",
                        "row_index": "0",
                        "path": (
                            "train/happy/"
                            "Training_52789098.jpg"
                        ),
                        "image": (
                            "Training_52789098.jpg"
                        ),
                        "label": "1",
                        "class_name": "happy",
                    }
                )

                writer.writerow(
                    {
                        "split": "train",
                        "row_index": "1",
                        "path": (
                            "train/neutral/"
                            "Training_52789098.jpg"
                        ),
                        "image": (
                            "Training_52789098.jpg"
                        ),
                        "label": "0",
                        "class_name": "neutral",
                    }
                )

            specification = LockedProtocolSplit(
                key="temporary_fer2013",
                dataset="FER2013",
                protocol="temporary",
                split="train",
                manifest_path=manifest,
                path_column="path",
                label_column="label",
                sample_id_column="path",
                class_name_column="class_name",
                num_classes=7,
                image_root=root,
            )

            records = load_locked_manifest_records(
                specification
            )

            self.assertEqual(len(records), 2)

            self.assertNotEqual(
                records[0].sample_id,
                records[1].sample_id,
            )

            self.assertEqual(
                records[0].image_path,
                root
                / "train"
                / "happy"
                / "Training_52789098.jpg",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
