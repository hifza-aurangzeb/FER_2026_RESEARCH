"""Unit tests for the consolidated RRL-P training stack."""

from __future__ import annotations

import unittest

import torch

from rrlfer.data.loader_factory import (
    build_inverse_frequency_weights,
)
from rrlfer.training.metrics import (
    ClassificationMetricAccumulator,
)
from rrlfer.training.recipes import (
    FROZEN_TRAINING_RECIPES,
    get_frozen_training_recipe,
)


class TestFrozenRecipes(unittest.TestCase):
    def test_registered_protocols(self) -> None:
        self.assertEqual(
            set(FROZEN_TRAINING_RECIPES),
            {
                "affectnet7",
                "affectnet8",
                "rafdb",
                "fer2013",
                "expw_v2",
            },
        )

    def test_affectnet_recipes(self) -> None:
        for key in (
            "affectnet7",
            "affectnet8",
        ):
            recipe = get_frozen_training_recipe(
                key
            )

            self.assertEqual(
                recipe.learning_rate,
                1e-6,
            )

            self.assertEqual(
                recipe.patience,
                15,
            )

            self.assertEqual(
                recipe.sampling_policy,
                "inverse_frequency_replacement",
            )

    def test_small_dataset_recipes(self) -> None:
        for key in (
            "rafdb",
            "fer2013",
            "expw_v2",
        ):
            recipe = get_frozen_training_recipe(
                key
            )

            self.assertEqual(
                recipe.learning_rate,
                3.5e-5,
            )

            self.assertEqual(
                recipe.patience,
                200,
            )

            self.assertEqual(
                recipe.sampling_policy,
                "shuffle",
            )

    def test_shared_training_contract(self) -> None:
        for recipe in (
            FROZEN_TRAINING_RECIPES.values()
        ):
            self.assertEqual(
                recipe.epochs,
                200,
            )

            self.assertEqual(
                recipe.batch_size,
                144,
            )

            self.assertEqual(
                recipe.workers,
                4,
            )

            self.assertEqual(
                recipe.weight_decay,
                0.0,
            )

            self.assertEqual(
                recipe.sam_rho,
                0.05,
            )

            self.assertEqual(
                recipe.scheduler_gamma,
                0.98,
            )


class TestSamplingWeights(unittest.TestCase):
    def test_inverse_frequency_weights(
        self,
    ) -> None:
        weights = build_inverse_frequency_weights(
            [0, 0, 0, 1]
        )

        self.assertEqual(
            weights.dtype,
            torch.float64,
        )

        torch.testing.assert_close(
            weights,
            torch.tensor(
                [
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0,
                ],
                dtype=torch.float64,
            ),
            atol=0.0,
            rtol=0.0,
        )


class TestClassificationMetrics(unittest.TestCase):
    def test_perfect_predictions(self) -> None:
        accumulator = (
            ClassificationMetricAccumulator(
                num_classes=3
            )
        )

        logits = torch.tensor(
            [
                [10.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 10.0],
            ]
        )

        labels = torch.tensor(
            [0, 1, 2]
        )

        accumulator.update(
            logits,
            labels,
        )

        result = accumulator.compute()

        self.assertEqual(
            result["accuracy"],
            1.0,
        )

        self.assertEqual(
            result["macro_f1"],
            1.0,
        )

        self.assertEqual(
            result["weighted_f1"],
            1.0,
        )

    def test_known_confusion_matrix(
        self,
    ) -> None:
        accumulator = (
            ClassificationMetricAccumulator(
                num_classes=2
            )
        )

        logits = torch.tensor(
            [
                [4.0, 1.0],
                [4.0, 1.0],
                [1.0, 4.0],
                [1.0, 4.0],
            ]
        )

        labels = torch.tensor(
            [0, 1, 1, 1]
        )

        accumulator.update(
            logits,
            labels,
        )

        result = accumulator.compute()

        self.assertEqual(
            result["accuracy"],
            0.75,
        )

        self.assertEqual(
            result["raw_confusion_matrix"],
            [
                [1, 0],
                [1, 2],
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
