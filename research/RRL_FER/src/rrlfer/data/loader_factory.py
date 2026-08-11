"""Deterministic DataLoader construction for locked FER protocols."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import (
    DataLoader,
    Dataset,
    Subset,
    WeightedRandomSampler,
)

from .locked_manifest import LockedFERCRRFDataset
from .posterv2_preprocessing import (
    build_posterv2_crrf_pair_transform,
)
from rrlfer.training.recipes import FrozenTrainingRecipe


@dataclass
class LockedDataLoaderBundle:
    train_loader: DataLoader
    evaluation_loader: DataLoader
    train_dataset: Dataset
    evaluation_dataset: Dataset
    train_indices: Optional[Tuple[int, ...]]
    evaluation_indices: Optional[Tuple[int, ...]]
    evaluation_split: str


def seed_data_worker(worker_id: int) -> None:
    del worker_id

    worker_seed = torch.initial_seed() % (2**32)

    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_inverse_frequency_weights(
    labels: Sequence[int],
) -> Tensor:
    if not labels:
        raise ValueError(
            "Cannot build sampler weights for an empty label list."
        )

    label_tensor = torch.tensor(
        list(labels),
        dtype=torch.long,
    )

    if bool((label_tensor < 0).any()):
        raise ValueError(
            "Labels must be non-negative."
        )

    counts = torch.bincount(label_tensor)

    if bool((counts[label_tensor] <= 0).any()):
        raise AssertionError(
            "Encountered a non-positive class count."
        )

    weights = (
        1.0
        / counts[label_tensor].to(
            dtype=torch.float64
        )
    )

    return weights


def _dataset_labels(
    dataset: Dataset,
) -> List[int]:
    if isinstance(dataset, Subset):
        base = dataset.dataset

        if not hasattr(base, "records"):
            raise TypeError(
                "Subset base dataset has no manifest records."
            )

        return [
            int(base.records[index].label)
            for index in dataset.indices
        ]

    if not hasattr(dataset, "records"):
        raise TypeError(
            "Locked FER dataset has no manifest records."
        )

    return [
        int(record.label)
        for record in dataset.records
    ]


def _apply_subset(
    dataset: Dataset,
    indices: Optional[Sequence[int]],
) -> Tuple[Dataset, Optional[Tuple[int, ...]]]:
    if indices is None:
        return dataset, None

    normalized = tuple(
        int(index)
        for index in indices
    )

    if not normalized:
        raise ValueError(
            "A requested subset may not be empty."
        )

    dataset_length = len(dataset)

    for index in normalized:
        if not 0 <= index < dataset_length:
            raise IndexError(
                f"Subset index {index} is outside "
                f"[0, {dataset_length})."
            )

    return Subset(dataset, normalized), normalized


def set_locked_dataset_epoch(
    dataset: Dataset,
    epoch: int,
) -> None:
    if isinstance(dataset, Subset):
        set_locked_dataset_epoch(
            dataset.dataset,
            epoch,
        )
        return

    setter = getattr(
        dataset,
        "set_epoch",
        None,
    )

    if callable(setter):
        setter(int(epoch))


def _common_loader_arguments(
    *,
    workers: int,
    pin_memory: bool,
) -> dict:
    arguments = {
        "num_workers": workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_data_worker,
    }

    if workers > 0:
        # Workers are intentionally recreated for each DataLoader
        # iteration so dataset.set_epoch(epoch) propagates into the
        # worker-side dataset copies.
        arguments["prefetch_factor"] = 2

    return arguments


def build_locked_evaluation_loader(
    *,
    protocol_key: str,
    split: str,
    batch_size: int,
    workers: int,
    seed: int,
    indices: Optional[Sequence[int]] = None,
    pin_memory: bool = True,
) -> Tuple[
    DataLoader,
    Dataset,
    Optional[Tuple[int, ...]],
]:
    transform = build_posterv2_crrf_pair_transform(
        protocol_key
    )

    dataset: Dataset = LockedFERCRRFDataset(
        protocol_key=protocol_key,
        split=split,
        transform=transform,
        base_seed=int(seed) + 100_000,
    )

    dataset, normalized_indices = _apply_subset(
        dataset,
        indices,
    )

    generator = torch.Generator()
    generator.manual_seed(
        int(seed) + 200_000
    )

    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        generator=generator,
        **_common_loader_arguments(
            workers=int(workers),
            pin_memory=bool(pin_memory),
        ),
    )

    return loader, dataset, normalized_indices


def build_locked_dataloaders(
    *,
    recipe: FrozenTrainingRecipe,
    seed: int,
    batch_size: Optional[int] = None,
    workers: Optional[int] = None,
    train_indices: Optional[
        Sequence[int]
    ] = None,
    evaluation_split: Optional[str] = None,
    evaluation_indices: Optional[
        Sequence[int]
    ] = None,
    pin_memory: bool = True,
) -> LockedDataLoaderBundle:
    resolved_batch_size = int(
        recipe.batch_size
        if batch_size is None
        else batch_size
    )

    resolved_workers = int(
        recipe.workers
        if workers is None
        else workers
    )

    if resolved_batch_size <= 0:
        raise ValueError(
            "batch_size must be positive."
        )

    if resolved_workers < 0:
        raise ValueError(
            "workers may not be negative."
        )

    resolved_evaluation_split = (
        recipe.validation_split
        if evaluation_split is None
        else str(evaluation_split)
    )

    train_transform = (
        build_posterv2_crrf_pair_transform(
            recipe.protocol_key
        )
    )

    train_dataset: Dataset = (
        LockedFERCRRFDataset(
            protocol_key=recipe.protocol_key,
            split=recipe.train_split,
            transform=train_transform,
            base_seed=int(seed),
        )
    )

    train_dataset, normalized_train_indices = (
        _apply_subset(
            train_dataset,
            train_indices,
        )
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(int(seed))

    common = _common_loader_arguments(
        workers=resolved_workers,
        pin_memory=bool(pin_memory),
    )

    if (
        recipe.sampling_policy
        == "inverse_frequency_replacement"
    ):
        labels = _dataset_labels(
            train_dataset
        )

        weights = (
            build_inverse_frequency_weights(
                labels
            )
        )

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
            generator=train_generator,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=resolved_batch_size,
            sampler=sampler,
            shuffle=False,
            drop_last=False,
            **common,
        )

    elif recipe.sampling_policy == "shuffle":
        train_loader = DataLoader(
            train_dataset,
            batch_size=resolved_batch_size,
            shuffle=True,
            drop_last=False,
            generator=train_generator,
            **common,
        )

    else:
        raise ValueError(
            "Unknown sampling policy: "
            f"{recipe.sampling_policy}"
        )

    (
        evaluation_loader,
        evaluation_dataset,
        normalized_evaluation_indices,
    ) = build_locked_evaluation_loader(
        protocol_key=recipe.protocol_key,
        split=resolved_evaluation_split,
        batch_size=resolved_batch_size,
        workers=resolved_workers,
        seed=int(seed),
        indices=evaluation_indices,
        pin_memory=bool(pin_memory),
    )

    return LockedDataLoaderBundle(
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        train_dataset=train_dataset,
        evaluation_dataset=evaluation_dataset,
        train_indices=normalized_train_indices,
        evaluation_indices=(
            normalized_evaluation_indices
        ),
        evaluation_split=(
            resolved_evaluation_split
        ),
    )
