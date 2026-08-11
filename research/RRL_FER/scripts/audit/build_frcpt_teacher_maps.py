"""Build frozen e82 supervision maps for F-RCPT Gate B.

This script performs ZERO training.

It constructs:

1. Frozen training regional-counterargument targets.
2. Matched global-hard-negative control targets.
3. Fixed internal-validation salvage subset.
4. Fixed label-blind counterargument subset.
5. Predeclared Gate-B statistical contract.

The official RAF-DB test split is never accessed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from rrlfer.data.loader_factory import (
    build_locked_evaluation_loader,
)
from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


# =============================================================================
# LOCKED CONFIG
# =============================================================================

ROOT = Path("/home/hifza/RRL_FER")

OUT = (
    ROOT
    / "audits/architecture_v11/"
      "frcpt_gate_b"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINT = (
    ROOT
    / "audits/architecture_v11/"
      "v23_effectiveness_seed42/"
      "rrlp_v23_s42_e200/"
      "checkpoints/best_accuracy.pth"
)

DEVICE = torch.device("cuda:0")

EPS = 1e-8

PAIRWISE_WEIGHT = 0.25

FORMAL_GATE_EPOCH = 40

TRAJECTORY_EPOCHS = [
    20,
    30,
    40,
]

BOOTSTRAP_REPLICATES = 10_000

CHECKPOINT_EXPECTED_EPOCH = 82


# =============================================================================
# UTILITIES
# =============================================================================

def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def json_write(
    path: Path,
    value,
) -> None:
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def normalized_index_tuple(
    *,
    indices,
    dataset_length: int,
):
    if indices is None:
        return tuple(
            range(
                dataset_length
            )
        )

    return tuple(
        int(value)
        for value in indices
    )


# =============================================================================
# MODEL OUTPUT COLLECTION
# =============================================================================

@torch.inference_mode()
def collect_clean_split(
    *,
    model,
    loader,
    dataset_indices,
    split_name: str,
):
    model.eval()

    labels_store = []
    global_prob_store = []
    regional_prob_store = []
    reliability_store = []

    seen = 0

    for batch_index, batch in enumerate(
        loader,
        start=1,
    ):
        image = (
            batch.views.teacher.image
            .to(
                DEVICE,
                non_blocking=True,
            )
        )

        support = (
            batch.views.teacher.valid_support
            .to(
                DEVICE,
                non_blocking=True,
            )
        )

        labels = (
            batch.label.to(
                DEVICE,
                dtype=torch.long,
                non_blocking=True,
            )
        )

        output = model(
            image,
            face_support=support,
            enable_crrf=True,
            enable_classification_fusion=False,
            enable_decision_rectifier=True,
            detach_reliability_for_fusion=True,
        )

        if output.crrf is None:
            raise RuntimeError(
                "CRRF output missing."
            )

        if output.rectifier is None:
            raise RuntimeError(
                "Regional rectifier output missing."
            )

        labels_store.append(
            labels.cpu()
        )

        global_prob_store.append(
            torch.softmax(
                output.baseline_logits,
                dim=-1,
            ).cpu()
        )

        regional_prob_store.append(
            output.rectifier
            .regional_probabilities
            .cpu()
        )

        reliability_store.append(
            output.crrf
            .effective_reliability
            .cpu()
        )

        seen += int(
            labels.shape[0]
        )

        if (
            batch_index == 1
            or batch_index % 20 == 0
        ):
            print(
                f"[{split_name}] "
                f"batch={batch_index}/"
                f"{len(loader)} "
                f"seen={seen}"
            )

    labels = torch.cat(
        labels_store,
        dim=0,
    ).long()

    global_prob = torch.cat(
        global_prob_store,
        dim=0,
    ).float()

    regional_prob = torch.cat(
        regional_prob_store,
        dim=0,
    ).float()

    reliability = torch.cat(
        reliability_store,
        dim=0,
    ).float()

    if labels.shape[0] != len(
        dataset_indices
    ):
        raise RuntimeError(
            f"{split_name}: collected "
            f"{labels.shape[0]} samples but "
            f"have {len(dataset_indices)} "
            "dataset indices."
        )

    return {
        "dataset_indices": torch.tensor(
            dataset_indices,
            dtype=torch.long,
        ),
        "labels": labels,
        "global_probabilities": (
            global_prob
        ),
        "regional_probabilities": (
            regional_prob
        ),
        "reliability": reliability,
    }


# =============================================================================
# PROPOSAL CONSTRUCTION
# =============================================================================

def construct_counterarguments(
    collected,
):
    dataset_indices = (
        collected[
            "dataset_indices"
        ]
    )

    labels = (
        collected[
            "labels"
        ]
    )

    p0 = (
        collected[
            "global_probabilities"
        ]
    )

    pr = (
        collected[
            "regional_probabilities"
        ]
    )

    rho = (
        collected[
            "reliability"
        ]
    )

    n, regions, classes = (
        pr.shape
    )

    global_class = (
        p0.argmax(
            dim=1
        )
    )

    # -----------------------------------------------------------------
    # Mean-reliable-margin score.
    #
    # S[k] =
    #   sum_r normalized_rho[r] *
    #   (p_region[r,k] - p_region[r,g])
    #
    # This reproduces the proposal family already validated in the
    # challenger audit.
    # -----------------------------------------------------------------

    rho_sum = rho.sum(
        dim=1,
        keepdim=True,
    )

    rho_normalized = (
        rho
        / (
            rho_sum
            + EPS
        )
    )

    global_expanded = (
        global_class
        .view(
            n,
            1,
            1,
        )
        .expand(
            n,
            regions,
            1,
        )
    )

    p_region_global = (
        pr.gather(
            2,
            global_expanded,
        )
        .squeeze(2)
    )

    regional_margin = (
        pr
        - p_region_global
        .unsqueeze(2)
    )

    raw_class_scores = (
        rho_normalized
        .unsqueeze(2)
        * regional_margin
    ).sum(
        dim=1
    )

    candidate_scores = (
        raw_class_scores.clone()
    )

    candidate_scores.scatter_(
        1,
        global_class.unsqueeze(1),
        -1.0e4,
    )

    rcpt_candidate = (
        candidate_scores.argmax(
            dim=1
        )
    )

    rcpt_candidate_score = (
        raw_class_scores.gather(
            1,
            rcpt_candidate.unsqueeze(1),
        )
        .squeeze(1)
    )

    true_class_score = (
        raw_class_scores.gather(
            1,
            labels.unsqueeze(1),
        )
        .squeeze(1)
    )

    # Frozen counterargument strength:
    #
    # c_i = [S(k*) - S(y)]_+
    #
    # On the mature training teacher g == y, so this reduces to
    # [S(k*)]_+, but we retain the general definition.
    rcpt_strength = (
        rcpt_candidate_score
        - true_class_score
    ).clamp_min(
        0.0
    )

    # Never treat the true label itself as a hard negative.
    rcpt_active = (
        (rcpt_strength > 0.0)
        & (
            rcpt_candidate
            != labels
        )
    )

    # -----------------------------------------------------------------
    # Generic global hard-negative control.
    #
    # k_G = strongest non-ground-truth class from frozen global model.
    # -----------------------------------------------------------------

    global_hn_probabilities = (
        p0.clone()
    )

    global_hn_probabilities.scatter_(
        1,
        labels.unsqueeze(1),
        -1.0,
    )

    global_hn_candidate = (
        global_hn_probabilities.argmax(
            dim=1
        )
    )

    global_hn_strength = (
        p0.gather(
            1,
            global_hn_candidate
            .unsqueeze(1),
        )
        .squeeze(1)
    )

    return {
        "dataset_indices": (
            dataset_indices
        ),
        "labels": labels,

        "global_class": (
            global_class
        ),

        "global_probabilities": (
            p0
        ),

        "raw_class_scores": (
            raw_class_scores
        ),

        "rcpt_candidate": (
            rcpt_candidate
        ),

        "rcpt_candidate_score": (
            rcpt_candidate_score
        ),

        "true_class_score": (
            true_class_score
        ),

        "rcpt_strength": (
            rcpt_strength
        ),

        "rcpt_active": (
            rcpt_active
        ),

        "global_hn_candidate": (
            global_hn_candidate
        ),

        "global_hn_strength": (
            global_hn_strength
        ),
    }


# =============================================================================
# TRAINING MAP
# =============================================================================

def make_training_map(
    proposals,
):
    dataset_indices = (
        proposals[
            "dataset_indices"
        ]
    )

    labels = (
        proposals[
            "labels"
        ]
    )

    global_class = (
        proposals[
            "global_class"
        ]
    )

    rcpt_candidate = (
        proposals[
            "rcpt_candidate"
        ]
    )

    rcpt_candidate_score = (
        proposals[
            "rcpt_candidate_score"
        ]
    )

    true_class_score = (
        proposals[
            "true_class_score"
        ]
    )

    rcpt_strength = (
        proposals[
            "rcpt_strength"
        ]
    )

    rcpt_active = (
        proposals[
            "rcpt_active"
        ].clone()
    )

    global_hn_candidate = (
        proposals[
            "global_hn_candidate"
        ]
    )

    global_hn_strength = (
        proposals[
            "global_hn_strength"
        ]
    )

    active_count = int(
        rcpt_active.sum().item()
    )

    if active_count <= 0:
        raise RuntimeError(
            "Frozen RCPT map has zero "
            "active training examples."
        )

    # -----------------------------------------------------------------
    # Global-HN fairness matching:
    #
    # Give the generic hard-negative arm exactly M supervised samples,
    # where M is the number of active RCPT examples.
    # -----------------------------------------------------------------

    order = torch.argsort(
        global_hn_strength,
        descending=True,
    )

    global_hn_active = torch.zeros_like(
        rcpt_active
    )

    global_hn_active[
        order[
            :active_count
        ]
    ] = True

    # -----------------------------------------------------------------
    # Normalize positive weights separately to mean one.
    # -----------------------------------------------------------------

    rcpt_positive_mean = (
        rcpt_strength[
            rcpt_active
        ].mean()
    )

    global_positive_mean = (
        global_hn_strength[
            global_hn_active
        ].mean()
    )

    rcpt_weight = torch.zeros_like(
        rcpt_strength
    )

    rcpt_weight[
        rcpt_active
    ] = (
        rcpt_strength[
            rcpt_active
        ]
        / rcpt_positive_mean
    )

    global_hn_weight = torch.zeros_like(
        global_hn_strength
    )

    global_hn_weight[
        global_hn_active
    ] = (
        global_hn_strength[
            global_hn_active
        ]
        / global_positive_mean
    )

    rows = []

    for position in range(
        len(
            dataset_indices
        )
    ):
        rows.append(
            {
                "dataset_index": int(
                    dataset_indices[
                        position
                    ].item()
                ),

                "label": int(
                    labels[
                        position
                    ].item()
                ),

                "teacher_global_class": int(
                    global_class[
                        position
                    ].item()
                ),

                "rcpt_candidate": int(
                    rcpt_candidate[
                        position
                    ].item()
                ),

                "rcpt_candidate_score": float(
                    rcpt_candidate_score[
                        position
                    ].item()
                ),

                "rcpt_true_class_score": float(
                    true_class_score[
                        position
                    ].item()
                ),

                "rcpt_strength": float(
                    rcpt_strength[
                        position
                    ].item()
                ),

                "rcpt_active": bool(
                    rcpt_active[
                        position
                    ].item()
                ),

                "rcpt_weight": float(
                    rcpt_weight[
                        position
                    ].item()
                ),

                "global_hn_candidate": int(
                    global_hn_candidate[
                        position
                    ].item()
                ),

                "global_hn_strength": float(
                    global_hn_strength[
                        position
                    ].item()
                ),

                "global_hn_active": bool(
                    global_hn_active[
                        position
                    ].item()
                ),

                "global_hn_weight": float(
                    global_hn_weight[
                        position
                    ].item()
                ),
            }
        )

    # Hard correctness contracts.
    active_rcpt_candidates = (
        rcpt_candidate[
            rcpt_active
        ]
    )

    active_rcpt_labels = (
        labels[
            rcpt_active
        ]
    )

    if bool(
        (
            active_rcpt_candidates
            == active_rcpt_labels
        ).any()
    ):
        raise RuntimeError(
            "An active RCPT target uses the "
            "ground-truth class as its negative."
        )

    if int(
        global_hn_active.sum().item()
    ) != active_count:
        raise RuntimeError(
            "Global-HN active-count matching failed."
        )

    if not torch.allclose(
        rcpt_weight[
            rcpt_active
        ].mean(),
        torch.tensor(
            1.0,
            dtype=(
                rcpt_weight.dtype
            ),
        ),
        atol=1e-6,
        rtol=0.0,
    ):
        raise RuntimeError(
            "RCPT normalized active weight "
            "does not have mean one."
        )

    if not torch.allclose(
        global_hn_weight[
            global_hn_active
        ].mean(),
        torch.tensor(
            1.0,
            dtype=(
                global_hn_weight.dtype
            ),
        ),
        atol=1e-6,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Global-HN normalized active weight "
            "does not have mean one."
        )

    summary = {
        "sample_count": int(
            len(rows)
        ),

        "teacher_global_accuracy": float(
            (
                global_class
                == labels
            )
            .float()
            .mean()
            .item()
        ),

        "teacher_global_errors": int(
            (
                global_class
                != labels
            )
            .sum()
            .item()
        ),

        "rcpt_active_count": (
            active_count
        ),

        "rcpt_active_fraction": float(
            active_count
            / len(rows)
        ),

        "rcpt_positive_strength_mean": float(
            rcpt_strength[
                rcpt_active
            ].mean().item()
        ),

        "rcpt_positive_strength_median": float(
            rcpt_strength[
                rcpt_active
            ].median().item()
        ),

        "rcpt_active_weight_mean": float(
            rcpt_weight[
                rcpt_active
            ].mean().item()
        ),

        "global_hn_active_count": int(
            global_hn_active
            .sum()
            .item()
        ),

        "global_hn_active_fraction": float(
            global_hn_active
            .float()
            .mean()
            .item()
        ),

        "global_hn_active_weight_mean": float(
            global_hn_weight[
                global_hn_active
            ].mean().item()
        ),

        "rcpt_candidate_histogram": {
            str(key): int(value)
            for key, value
            in sorted(
                Counter(
                    rcpt_candidate[
                        rcpt_active
                    ].tolist()
                ).items()
            )
        },

        "global_hn_candidate_histogram": {
            str(key): int(value)
            for key, value
            in sorted(
                Counter(
                    global_hn_candidate[
                        global_hn_active
                    ].tolist()
                ).items()
            )
        },
    }

    return (
        rows,
        summary,
    )


# =============================================================================
# FIXED VALIDATION SUBSETS
# =============================================================================

def make_validation_sets(
    proposals,
):
    dataset_indices = (
        proposals[
            "dataset_indices"
        ]
    )

    labels = (
        proposals[
            "labels"
        ]
    )

    global_class = (
        proposals[
            "global_class"
        ]
    )

    rcpt_candidate = (
        proposals[
            "rcpt_candidate"
        ]
    )

    rcpt_candidate_score = (
        proposals[
            "rcpt_candidate_score"
        ]
    )

    global_wrong = (
        global_class
        != labels
    )

    salvage = (
        global_wrong
        & (
            rcpt_candidate
            == labels
        )
    )

    # Label-blind regional counterargument set:
    #
    # Does the frozen CRRF field positively support some alternative
    # against the global prediction?
    counter = (
        rcpt_candidate_score
        > 0.0
    )

    salvage_indices = (
        dataset_indices[
            salvage
        ]
        .tolist()
    )

    counter_indices = (
        dataset_indices[
            counter
        ]
        .tolist()
    )

    global_accuracy = float(
        (
            global_class
            == labels
        )
        .float()
        .mean()
        .item()
    )

    result = {
        "sample_count": int(
            len(
                dataset_indices
            )
        ),

        "teacher_global_accuracy": (
            global_accuracy
        ),

        "teacher_global_errors": int(
            global_wrong.sum().item()
        ),

        "salvage_definition": (
            "teacher_global_wrong AND "
            "frozen_rcpt_candidate_equals_label"
        ),

        "salvage_count": int(
            salvage.sum().item()
        ),

        "salvage_dataset_indices": [
            int(value)
            for value
            in salvage_indices
        ],

        "counterargument_definition": (
            "frozen_rcpt_candidate_score > 0; "
            "label not used"
        ),

        "counterargument_count": int(
            counter.sum().item()
        ),

        "counterargument_dataset_indices": [
            int(value)
            for value
            in counter_indices
        ],
    }

    return result


# =============================================================================
# MAIN
# =============================================================================

if not CHECKPOINT.is_file():
    raise FileNotFoundError(
        CHECKPOINT
    )

checkpoint_sha256 = sha256_file(
    CHECKPOINT
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
)

checkpoint_epoch = int(
    checkpoint["epoch"]
    + 1
)

if checkpoint_epoch != (
    CHECKPOINT_EXPECTED_EPOCH
):
    raise RuntimeError(
        "Unexpected frozen teacher epoch: "
        f"{checkpoint_epoch}; expected "
        f"{CHECKPOINT_EXPECTED_EPOCH}."
    )

config = checkpoint[
    "config"
]

recipe = (
    get_frozen_training_recipe(
        checkpoint[
            "recipe"
        ][
            "protocol_key"
        ]
    )
)

if recipe.protocol_key != "rafdb":
    raise RuntimeError(
        "F-RCPT Gate B is currently locked "
        "to RAF-DB."
    )


# -----------------------------------------------------------------------------
# Build current source model.
# A v2.3 checkpoint may be loaded into v2.4 source; the only allowed missing
# tensor in that situation is the non-trainable outcome_prior buffer.
# -----------------------------------------------------------------------------

model, _ = (
    build_locked_rrl_poster(
        num_classes=(
            recipe.num_classes
        ),
        device=DEVICE,
        crrf_enabled=True,
        initial_residual_scale=float(
            config[
                "initial_residual_scale"
            ]
        ),
        classification_fusion_enabled=False,
        decision_rectifier_enabled=True,
    )
)

incompatible = model.load_state_dict(
    checkpoint[
        "student_state"
    ],
    strict=False,
)

missing = list(
    incompatible.missing_keys
)

unexpected = list(
    incompatible.unexpected_keys
)

allowed_missing = (
    []
    if not missing
    else [
        "rectifier.outcome_prior"
    ]
)

if (
    missing != allowed_missing
    or unexpected
):
    raise RuntimeError(
        "Unexpected checkpoint/source state "
        "mismatch: "
        f"missing={missing}, "
        f"unexpected={unexpected}"
    )

model.eval()


# -----------------------------------------------------------------------------
# Deterministic clean subtrain loader.
# -----------------------------------------------------------------------------

(
    train_loader,
    train_dataset,
    train_indices,
) = build_locked_evaluation_loader(
    protocol_key=(
        recipe.protocol_key
    ),
    split=recipe.train_split,
    batch_size=int(
        config[
            "batch_size"
        ]
    ),
    workers=2,
    seed=int(
        config[
            "seed"
        ]
    ),
    indices=(
        config[
            "train_indices"
        ]
    ),
    pin_memory=True,
)

train_indices = (
    normalized_index_tuple(
        indices=train_indices,
        dataset_length=len(
            train_dataset
        ),
    )
)

if len(train_dataset) != 10429:
    raise RuntimeError(
        "Expected 10,429 subtrain samples; "
        f"found {len(train_dataset)}."
    )


# -----------------------------------------------------------------------------
# Deterministic internal-validation loader.
# -----------------------------------------------------------------------------

evaluation_split = (
    config[
        "evaluation_split_override"
    ]
)

if evaluation_split is None:
    raise RuntimeError(
        "Frozen teacher checkpoint does not "
        "record an evaluation split."
    )

(
    validation_loader,
    validation_dataset,
    validation_indices,
) = build_locked_evaluation_loader(
    protocol_key=(
        recipe.protocol_key
    ),
    split=(
        evaluation_split
    ),
    batch_size=int(
        config[
            "batch_size"
        ]
    ),
    workers=2,
    seed=int(
        config[
            "seed"
        ]
    ),
    indices=(
        config[
            "evaluation_indices"
        ]
    ),
    pin_memory=True,
)

validation_indices = (
    normalized_index_tuple(
        indices=validation_indices,
        dataset_length=len(
            validation_dataset
        ),
    )
)

if len(validation_dataset) != 1842:
    raise RuntimeError(
        "Expected 1,842 internal-validation "
        f"samples; found {len(validation_dataset)}."
    )


print()
print("=" * 100)
print("F-RCPT FROZEN E82 TEACHER MAP")
print("=" * 100)

print(
    "checkpoint:",
    CHECKPOINT,
)

print(
    "checkpoint epoch:",
    checkpoint_epoch,
)

print(
    "checkpoint sha256:",
    checkpoint_sha256,
)

print()
print(
    "Collecting deterministic subtrain..."
)

train_collected = collect_clean_split(
    model=model,
    loader=train_loader,
    dataset_indices=(
        train_indices
    ),
    split_name="subtrain",
)

train_proposals = (
    construct_counterarguments(
        train_collected
    )
)

(
    training_rows,
    training_summary,
) = make_training_map(
    train_proposals
)


print()
print(
    "Collecting deterministic "
    "internal validation..."
)

validation_collected = (
    collect_clean_split(
        model=model,
        loader=validation_loader,
        dataset_indices=(
            validation_indices
        ),
        split_name=(
            "internal_validation"
        ),
    )
)

validation_proposals = (
    construct_counterarguments(
        validation_collected
    )
)

validation_sets = (
    make_validation_sets(
        validation_proposals
    )
)


# -----------------------------------------------------------------------------
# Hard protocol protection.
# -----------------------------------------------------------------------------

if validation_sets[
    "sample_count"
] != 1842:
    raise RuntimeError(
        "Validation set contract failure."
    )

if training_summary[
    "sample_count"
] != 10429:
    raise RuntimeError(
        "Training map contract failure."
    )


teacher_map = {
    "schema_version": 1,

    "name": (
        "F-RCPT frozen e82 "
        "RAF-DB teacher map"
    ),

    "official_test_used": False,

    "checkpoint": str(
        CHECKPOINT
    ),

    "checkpoint_sha256": (
        checkpoint_sha256
    ),

    "checkpoint_epoch": int(
        checkpoint_epoch
    ),

    "protocol_key": (
        recipe.protocol_key
    ),

    "training_seed": int(
        config[
            "seed"
        ]
    ),

    "pairwise_lambda": float(
        PAIRWISE_WEIGHT
    ),

    "definitions": {
        "regional_candidate": (
            "mean reliability-normalized "
            "regional probability margin"
        ),

        "regional_strength": (
            "max(0, "
            "S_rcpt_candidate - "
            "S_true_class)"
        ),

        "global_hn_candidate": (
            "highest frozen-global probability "
            "among non-ground-truth classes"
        ),

        "weight_normalization": (
            "active weights normalized to "
            "mean one separately per arm"
        ),

        "global_hn_support_matching": (
            "top-M frozen global-hard-negative "
            "samples, M equal to RCPT active "
            "training count"
        ),
    },

    "summary": (
        training_summary
    ),

    "rows": (
        training_rows
    ),
}


gate_contract = {
    "schema_version": 1,

    "name": (
        "F-RCPT Gate-B decision contract"
    ),

    "official_test_used": False,

    "arms": {
        "C0": "CRRF control / no pairwise loss",
        "C1": "matched frozen global hard negative",
        "C2": "frozen CRRF regional counterargument",
    },

    "pairwise_lambda": float(
        PAIRWISE_WEIGHT
    ),

    "trajectory_epochs": (
        TRAJECTORY_EPOCHS
    ),

    "formal_decision_epoch": int(
        FORMAL_GATE_EPOCH
    ),

    "paired_bootstrap_replicates": int(
        BOOTSTRAP_REPLICATES
    ),

    "primary_causal_gate": {
        "comparison": "C2 versus C0",
        "subset": "fixed salvage subset",
        "metric": (
            "mean per-sample true-label "
            "NLL delta: C2 - C0"
        ),
        "pass_rule": (
            "paired-bootstrap 95% CI "
            "upper bound < 0"
        ),
    },

    "salvage_decision_gate": {
        "pass_rule": (
            "C2 correct count >= C0 "
            "on fixed salvage subset"
        ),
        "preferred_margin": 2,
    },

    "full_validation_accuracy_protection": {
        "minimum_delta_pp_C2_minus_C0": -0.10,
    },

    "full_validation_macro_f1_protection": {
        "minimum_delta_pp_C2_minus_C0": -0.20,
    },

    "regional_specificity": {
        "comparison": "C2 versus C1",
        "primary_domains": [
            "full internal validation",
            "fixed label-blind "
            "counterargument subset",
        ],
        "note": (
            "Do not use the label-defined "
            "salvage subset to establish "
            "regional specificity."
        ),
    },

    "mechanism_isolation": (
        "Evaluation uses protected global "
        "logits only. No inference-time "
        "rectification or pairwise adjustment."
    ),

    "validation_sets": (
        validation_sets
    ),
}


teacher_map_path = (
    OUT
    / "frcpt_frozen_teacher_map_e82_s42.json"
)

gate_contract_path = (
    OUT
    / "frcpt_gate_b_contract_v1.json"
)

json_write(
    teacher_map_path,
    teacher_map,
)

json_write(
    gate_contract_path,
    gate_contract,
)

teacher_map_sha = sha256_file(
    teacher_map_path
)

gate_contract_sha = sha256_file(
    gate_contract_path
)

checksum_path = (
    OUT
    / "FRCPT_GATE_B_SHA256SUMS.txt"
)

checksum_path.write_text(
    (
        f"{checkpoint_sha256}  "
        f"{CHECKPOINT}\n"
        f"{teacher_map_sha}  "
        f"{teacher_map_path}\n"
        f"{gate_contract_sha}  "
        f"{gate_contract_path}\n"
    ),
    encoding="utf-8",
)


print()
print("=" * 100)
print("TRAINING MAP")
print("=" * 100)

for key, value in (
    training_summary.items()
):
    print(
        f"{key}: {value}"
    )

print()
print("=" * 100)
print("FIXED VALIDATION SETS")
print("=" * 100)

print(
    "validation samples:",
    validation_sets[
        "sample_count"
    ],
)

print(
    "teacher global accuracy:",
    validation_sets[
        "teacher_global_accuracy"
    ],
)

print(
    "teacher global errors:",
    validation_sets[
        "teacher_global_errors"
    ],
)

print(
    "salvage count:",
    validation_sets[
        "salvage_count"
    ],
)

print(
    "label-blind counterargument count:",
    validation_sets[
        "counterargument_count"
    ],
)

print()
print("=" * 100)
print("LOCKED FILES")
print("=" * 100)

print(
    teacher_map_path
)

print(
    gate_contract_path
)

print(
    checksum_path
)

print()
print(
    "teacher map sha256:",
    teacher_map_sha,
)

print(
    "gate contract sha256:",
    gate_contract_sha,
)

print()
print(
    "OFFICIAL RAF-DB TEST USED: NO"
)

print(
    "F-RCPT FROZEN TEACHER MAP: PASS"
)

print("=" * 100)
