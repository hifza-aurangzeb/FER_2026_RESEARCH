"""Tests for validated locked POSTER++ and RRL-P construction."""

from __future__ import annotations

import gc
import json
import tempfile
import unittest
from pathlib import Path

from rrlfer.models.model_factory import (
    INITIALIZATION_LOCK_PATH,
    build_locked_posterv2_baseline,
    build_locked_rrl_poster,
    load_posterv2_initialization_lock,
    validate_posterv2_initialization_lock,
)


class TestInitializationLock(unittest.TestCase):
    def test_lock_contract(self) -> None:
        lock = load_posterv2_initialization_lock()

        self.assertEqual(
            lock["lock_version"],
            "posterv2_component_initialization_v1",
        )

        self.assertTrue(
            lock["contract"][
                "same_active_ir50_state_across_variants"
            ]
        )

        self.assertEqual(
            set(
                lock["contract"][
                    "allowed_unused_cross_variant_differences"
                ]
            ),
            {
                "output_layer.3.weight",
                "output_layer.3.bias",
            },
        )

        self.assertEqual(
            lock["contract"][
                "unexpected_active_differences"
            ],
            [],
        )

    def test_tampered_lock_is_rejected(self) -> None:
        lock = json.loads(
            INITIALIZATION_LOCK_PATH.read_text(
                encoding="utf-8"
            )
        )

        lock["contract"][
            "unexpected_active_differences"
        ] = ["body.0.res_layer.0.weight"]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock.json"

            path.write_text(
                json.dumps(lock),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_posterv2_initialization_lock(
                    path
                )


class TestValidatedModelFactory(unittest.TestCase):
    def test_locked_files_validate(self) -> None:
        lock = (
            validate_posterv2_initialization_lock()
        )

        self.assertIn(
            "mobilefacenet",
            lock["weights"],
        )

        self.assertIn(
            "ir50",
            lock["weights"],
        )

    def test_build_real_seven_class_rrl_poster(
        self,
    ) -> None:
        model, metadata = build_locked_rrl_poster(
            num_classes=7,
            device="cpu",
            crrf_enabled=True,
        )

        self.assertEqual(
            metadata.num_classes,
            7,
        )

        self.assertTrue(
            metadata.active_ir50_contract_verified
        )

        self.assertEqual(
            set(metadata.unused_ir50_differences),
            {
                "output_layer.3.weight",
                "output_layer.3.bias",
            },
        )

        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter
                in model.bridge.baseline.face_landback.parameters()
            )
        )

        del model
        gc.collect()

    def test_build_real_eight_class_baseline(
        self,
    ) -> None:
        baseline, metadata = (
            build_locked_posterv2_baseline(
                num_classes=8,
                device="cpu",
            )
        )

        self.assertEqual(
            metadata.num_classes,
            8,
        )

        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter
                in baseline.face_landback.parameters()
            )
        )

        del baseline
        gc.collect()

    def test_invalid_class_count_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            build_locked_posterv2_baseline(
                num_classes=6
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
