"""Frozen POSTER++ training recipes used by RRL-FER.

These values are extracted from the locked POSTER++ training references.
Architecture-specific CRRF hyperparameters are intentionally kept outside
this registry because they are RRL-P experimental settings rather than
baseline reproduction settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class FrozenTrainingRecipe:
    protocol_key: str
    num_classes: int
    train_split: str
    validation_split: str
    final_test_split: Optional[str]

    epochs: int
    patience: int
    batch_size: int
    workers: int

    learning_rate: float
    weight_decay: float
    sam_rho: float
    scheduler_gamma: float

    sampling_policy: str
    source_sha256: str


FROZEN_TRAINING_RECIPES: Dict[
    str,
    FrozenTrainingRecipe,
] = {
    "affectnet7": FrozenTrainingRecipe(
        protocol_key="affectnet7",
        num_classes=7,
        train_split="train",
        validation_split="val",
        final_test_split=None,
        epochs=200,
        patience=15,
        batch_size=144,
        workers=4,
        learning_rate=1e-6,
        weight_decay=0.0,
        sam_rho=0.05,
        scheduler_gamma=0.98,
        sampling_policy="inverse_frequency_replacement",
        source_sha256=(
            "9a7bd8103f968d46069bba9baa01889d6"
            "ab31b9ba4769b55ffdf516dfdf4b20f"
        ),
    ),
    "affectnet8": FrozenTrainingRecipe(
        protocol_key="affectnet8",
        num_classes=8,
        train_split="train",
        validation_split="val",
        final_test_split=None,
        epochs=200,
        patience=15,
        batch_size=144,
        workers=4,
        learning_rate=1e-6,
        weight_decay=0.0,
        sam_rho=0.05,
        scheduler_gamma=0.98,
        sampling_policy="inverse_frequency_replacement",
        source_sha256=(
            "1a7ce9e02bba83c5459a44f2f51c8496"
            "febcc1457f86d0442c59dec5792342fe"
        ),
    ),
    "rafdb": FrozenTrainingRecipe(
        protocol_key="rafdb",
        num_classes=7,
        train_split="train",
        validation_split="test",
        final_test_split="test",
        epochs=200,
        patience=200,
        batch_size=144,
        workers=4,
        learning_rate=3.5e-5,
        weight_decay=0.0,
        sam_rho=0.05,
        scheduler_gamma=0.98,
        sampling_policy="shuffle",
        source_sha256=(
            "78d027119cf160a3223b0e865ae9c830e"
            "bc57168fb87655ff5dd8ab9c642fcfa"
        ),
    ),
    "fer2013": FrozenTrainingRecipe(
        protocol_key="fer2013",
        num_classes=7,
        train_split="train",
        validation_split="val",
        final_test_split="test",
        epochs=200,
        patience=200,
        batch_size=144,
        workers=4,
        learning_rate=3.5e-5,
        weight_decay=0.0,
        sam_rho=0.05,
        scheduler_gamma=0.98,
        sampling_policy="shuffle",
        source_sha256=(
            "f283dd41a01c5436b7ee15953119fd713"
            "5f7ce2b5ede2cc93e256ea9ec4a78c7"
        ),
    ),
    "expw_v2": FrozenTrainingRecipe(
        protocol_key="expw_v2",
        num_classes=7,
        train_split="train",
        validation_split="val",
        final_test_split="test",
        epochs=200,
        patience=200,
        batch_size=144,
        workers=4,
        learning_rate=3.5e-5,
        weight_decay=0.0,
        sam_rho=0.05,
        scheduler_gamma=0.98,
        sampling_policy="shuffle",
        source_sha256=(
            "e50c47db7ef403008c6545ae6e76b6f7"
            "62b715574e9e79fd388cf1fa4ba2da38"
        ),
    ),
}

_RECIPE_ALIASES = {
    "affectnet-7": "affectnet7",
    "affectnet_7": "affectnet7",
    "affectnet-8": "affectnet8",
    "affectnet_8": "affectnet8",
    "raf-db": "rafdb",
    "raf_db": "rafdb",
    "expw": "expw_v2",
}


def get_frozen_training_recipe(
    protocol_key: str,
) -> FrozenTrainingRecipe:
    normalized = protocol_key.strip().lower()
    normalized = _RECIPE_ALIASES.get(
        normalized,
        normalized,
    )

    if normalized not in FROZEN_TRAINING_RECIPES:
        available = ", ".join(
            sorted(FROZEN_TRAINING_RECIPES)
        )

        raise KeyError(
            f"Unknown frozen training recipe "
            f"{protocol_key!r}. Available: {available}"
        )

    return FROZEN_TRAINING_RECIPES[normalized]
