"""Formal evaluator for F-RCPT Gate B.

This script performs ZERO training.

It evaluates the three matched Gate-B arms using ONLY protected global
POSTER++ logits on the locked RAF-DB internal-validation split.

Formal pre-registered quantities:
- fixed 51-sample salvage subset;
- fixed 332-sample label-blind counterargument subset;
- 10,000 paired bootstrap replicates;
- primary causal statistic:
      mean [NLL(C2) - NLL(C0)] on fixed salvage samples;
- primary pass:
      upper endpoint of 95% paired-bootstrap CI < 0;
- full-validation protection:
      C2-C0 accuracy >= -0.10 pp;
      C2-C0 Macro-F1 >= -0.20 pp;
- salvage decision protection:
      C2 correct count >= C0 correct count.

The official RAF-DB test set is never loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
)

from torch.utils.data import Subset

from rrlfer.data.loader_factory import (
    build_locked_evaluation_loader,
)

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)


ROOT = Path("/home/hifza/RRL_FER")

SPLIT_ROOT = (
    ROOT
    / "audits/phase4/"
      "phase4r_internal_validation/"
      "rafdb_split_s20260806"
)

VAL_INDICES_FILE = (
    SPLIT_ROOT
    / "rafdb_internal_val_indices_s20260806.json"
)

CONTRACT_FILE = (
    ROOT
    / "audits/architecture_v11/"
      "frcpt_gate_b/"
      "frcpt_gate_b_contract_v2.json"
)

CONTRACT_SHA256 = (
    "19d19e7916190a81d3cb339f8032bfcb"
    "860e529ed11b7e5bc548329e8d21c426"
)

NUM_CLASSES = 7
SEED = 42

EXPECTED_VAL = 1842
EXPECTED_SALVAGE = 51
EXPECTED_COUNTER = 332

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20260809

EPS = 1e-12


def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_index_list(
    path: Path,
    *,
    expected_count: int,
):
    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        payload,
        list,
    ):
        raise RuntimeError(
            f"Index file is not a list: {path}"
        )

    values = tuple(
        int(value)
        for value in payload
    )

    if len(values) != expected_count:
        raise RuntimeError(
            f"Unexpected index count in {path}: "
            f"{len(values)} versus {expected_count}."
        )

    if len(set(values)) != len(values):
        raise RuntimeError(
            f"Duplicate indices in {path}."
        )

    return values


def percentile_ci(
    values,
):
    lower, upper = np.percentile(
        np.asarray(
            values,
            dtype=np.float64,
        ),
        [
            2.5,
            97.5,
        ],
    )

    return [
        float(lower),
        float(upper),
    ]


def paired_bootstrap_mean_delta(
    delta: np.ndarray,
):
    delta = np.asarray(
        delta,
        dtype=np.float64,
    )

    if delta.ndim != 1:
        raise ValueError(
            "Bootstrap delta must be 1-D."
        )

    if delta.size == 0:
        raise ValueError(
            "Bootstrap delta is empty."
        )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    means = np.empty(
        BOOTSTRAPS,
        dtype=np.float64,
    )

    n = int(
        delta.size
    )

    for iteration in range(
        BOOTSTRAPS
    ):
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        means[
            iteration
        ] = float(
            delta[
                indices
            ].mean()
        )

    return {
        "sample_count": n,

        "replicates": (
            BOOTSTRAPS
        ),

        "seed": (
            BOOTSTRAP_SEED
        ),

        "point_mean": float(
            delta.mean()
        ),

        "point_median": float(
            np.median(
                delta
            )
        ),

        "ci95": (
            percentile_ci(
                means
            )
        ),

        "bootstrap_mean": float(
            means.mean()
        ),
    }


def verify_contract():
    if not CONTRACT_FILE.is_file():
        raise FileNotFoundError(
            CONTRACT_FILE
        )

    actual_sha = sha256_file(
        CONTRACT_FILE
    )

    if actual_sha != CONTRACT_SHA256:
        raise RuntimeError(
            "Gate-B contract SHA changed: "
            f"{actual_sha}"
        )

    contract = json.loads(
        CONTRACT_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        contract.get(
            "official_test_used"
        )
        is not False
    ):
        raise RuntimeError(
            "Gate-B contract does not explicitly "
            "state official_test_used=False."
        )

    if int(
        contract[
            "formal_decision_epoch"
        ]
    ) != 40:
        raise RuntimeError(
            "Formal Gate-B epoch changed."
        )

    if int(
        contract[
            "paired_bootstrap_replicates"
        ]
    ) != BOOTSTRAPS:
        raise RuntimeError(
            "Bootstrap replicate count changed."
        )

    if abs(
        float(
            contract[
                "pairwise_lambda"
            ]
        )
        - 0.25
    ) > 1e-12:
        raise RuntimeError(
            "Pairwise lambda changed."
        )

    primary_rule = (
        contract[
            "primary_causal_gate"
        ][
            "pass_rule"
        ]
    )

    if primary_rule != (
        "paired-bootstrap 95% CI "
        "upper bound < 0"
    ):
        raise RuntimeError(
            "Primary causal gate changed."
        )

    sets = (
        contract[
            "validation_sets"
        ]
    )

    salvage = tuple(
        int(value)
        for value in (
            sets[
                "salvage_dataset_indices"
            ]
        )
    )

    counter = tuple(
        int(value)
        for value in (
            sets[
                "counterargument_dataset_indices"
            ]
        )
    )

    if len(
        salvage
    ) != EXPECTED_SALVAGE:
        raise RuntimeError(
            "Fixed salvage subset changed: "
            f"{len(salvage)}"
        )

    if len(
        counter
    ) != EXPECTED_COUNTER:
        raise RuntimeError(
            "Fixed counterargument subset changed: "
            f"{len(counter)}"
        )

    if len(
        set(
            salvage
        )
    ) != EXPECTED_SALVAGE:
        raise RuntimeError(
            "Duplicate salvage indices."
        )

    if len(
        set(
            counter
        )
    ) != EXPECTED_COUNTER:
        raise RuntimeError(
            "Duplicate counterargument indices."
        )

    return (
        contract,
        set(
            salvage
        ),
        set(
            counter
        ),
    )


def build_validation_loader(
    *,
    workers: int,
    batch_size: int,
):
    indices = load_index_list(
        VAL_INDICES_FILE,
        expected_count=(
            EXPECTED_VAL
        ),
    )

    (
        loader,
        dataset,
        normalized_indices,
    ) = (
        build_locked_evaluation_loader(
            protocol_key="rafdb",
            split="train",

            batch_size=batch_size,
            workers=workers,

            seed=SEED,

            indices=indices,

            pin_memory=(
                torch.cuda.is_available()
            ),
        )
    )

    if len(
        dataset
    ) != EXPECTED_VAL:
        raise RuntimeError(
            "Internal-validation dataset "
            "size changed."
        )

    if not isinstance(
        dataset,
        Subset,
    ):
        raise RuntimeError(
            "Expected internal validation "
            "to be a Subset."
        )

    base_indices = tuple(
        int(value)
        for value in (
            dataset.indices
        )
    )

    if base_indices != indices:
        raise RuntimeError(
            "Evaluation subset order differs "
            "from the locked index file."
        )

    if (
        normalized_indices is None
        or tuple(
            normalized_indices
        )
        != indices
    ):
        raise RuntimeError(
            "Normalized validation-index "
            "contract failed."
        )

    return (
        loader,
        dataset,
        base_indices,
    )


def build_model(
    *,
    device: torch.device,
):
    model, _ = (
        build_locked_rrl_poster(
            num_classes=NUM_CLASSES,

            device=device,

            crrf_enabled=True,

            initial_residual_scale=0.128,

            classification_fusion_enabled=False,

            decision_rectifier_enabled=False,
        )
    )

    return model


@torch.inference_mode()
def collect_checkpoint(
    *,
    checkpoint_path: Path,
    expected_arm: str,
    expected_epoch: int,
    loader,
    dataset,
    base_indices,
    device: torch.device,
):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            checkpoint_path
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if (
        checkpoint.get(
            "architecture"
        )
        != "RRL-P-F-RCPT-GateB"
    ):
        raise RuntimeError(
            "Unexpected checkpoint architecture: "
            f"{checkpoint.get('architecture')}"
        )

    if (
        checkpoint.get(
            "arm"
        )
        != expected_arm
    ):
        raise RuntimeError(
            "Checkpoint arm mismatch: "
            f"{checkpoint.get('arm')} "
            f"versus {expected_arm}."
        )

    observed_epoch = int(
        checkpoint[
            "epoch"
        ]
        + 1
    )

    if observed_epoch != expected_epoch:
        raise RuntimeError(
            "Checkpoint epoch mismatch: "
            f"{observed_epoch} versus "
            f"{expected_epoch}."
        )

    provenance = (
        checkpoint[
            "provenance"
        ]
    )

    if int(
        provenance[
            "seed"
        ]
    ) != SEED:
        raise RuntimeError(
            "Checkpoint seed changed."
        )

    if abs(
        float(
            provenance[
                "lambda_pair"
            ]
        )
        - 0.25
    ) > 1e-12:
        raise RuntimeError(
            "Checkpoint pairwise lambda changed."
        )

    if (
        provenance[
            "sampling_policy"
        ]
        != "shuffle"
    ):
        raise RuntimeError(
            "Checkpoint sampling policy changed."
        )

    model = build_model(
        device=device
    )

    model.load_state_dict(
        checkpoint[
            "student_state"
        ],
        strict=True,
    )

    model.eval()

    labels_store = []
    probabilities_store = []
    logits_store = []
    index_store = []

    cursor = 0

    for batch_index, collated in enumerate(
        loader,
        start=1,
    ):
        batch_size = int(
            collated.label.shape[0]
        )

        batch_indices = (
            base_indices[
                cursor:
                cursor
                + batch_size
            ]
        )

        if len(
            batch_indices
        ) != batch_size:
            raise RuntimeError(
                "Validation cursor overflow."
            )

        # Verify deterministic loader order using stable sample IDs.
        for offset, base_index in enumerate(
            batch_indices
        ):
            expected_sample_id = str(
                dataset.dataset.records[
                    base_index
                ].sample_id
            )

            observed_sample_id = str(
                collated.sample_id[
                    offset
                ]
            )

            if (
                observed_sample_id
                != expected_sample_id
            ):
                raise RuntimeError(
                    "Evaluation sample-order "
                    "contract failed: "
                    f"base_index={base_index}, "
                    f"observed={observed_sample_id}, "
                    f"expected={expected_sample_id}."
                )

            expected_label = int(
                dataset.dataset.records[
                    base_index
                ].label
            )

            observed_label = int(
                collated.label[
                    offset
                ].item()
            )

            if observed_label != expected_label:
                raise RuntimeError(
                    "Evaluation label mismatch: "
                    f"base_index={base_index}, "
                    f"observed={observed_label}, "
                    f"expected={expected_label}."
                )

        image = (
            collated.views
            .teacher
            .image
            .to(
                device,
                non_blocking=True,
            )
        )

        support = (
            collated.views
            .teacher
            .valid_support
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = (
            collated.label.to(
                device,
                dtype=torch.long,
                non_blocking=True,
            )
        )

        output = model(
            image,

            face_support=support,

            enable_crrf=True,

            enable_classification_fusion=False,

            enable_decision_rectifier=False,

            detach_reliability_for_fusion=True,
        )

        if output.rectifier is not None:
            raise RuntimeError(
                "Formal Gate-B evaluation "
                "activated the retired rectifier."
            )

        if not torch.equal(
            output.logits,
            output.baseline_logits,
        ):
            maximum = float(
                (
                    output.logits
                    - output.baseline_logits
                )
                .abs()
                .max()
                .item()
            )

            raise RuntimeError(
                "Formal Gate-B evaluation "
                "is not global-only. "
                f"max_abs={maximum:.12g}"
            )

        logits = (
            output.baseline_logits
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        labels_store.append(
            labels.cpu()
        )

        logits_store.append(
            logits.cpu()
        )

        probabilities_store.append(
            probabilities.cpu()
        )

        index_store.extend(
            batch_indices
        )

        cursor += (
            batch_size
        )

        if (
            batch_index == 1
            or batch_index % 10 == 0
        ):
            print(
                f"  {expected_arm}: "
                f"batch={batch_index}/"
                f"{len(loader)}",
                flush=True,
            )

    if cursor != EXPECTED_VAL:
        raise RuntimeError(
            "Evaluation sample count changed: "
            f"{cursor}"
        )

    labels = torch.cat(
        labels_store
    ).numpy()

    probabilities = torch.cat(
        probabilities_store
    ).numpy()

    logits = torch.cat(
        logits_store
    ).numpy()

    indices = np.asarray(
        index_store,
        dtype=np.int64,
    )

    return {
        "labels": labels,
        "probabilities": (
            probabilities
        ),
        "logits": logits,
        "dataset_indices": (
            indices
        ),
        "checkpoint_sha256": (
            sha256_file(
                checkpoint_path
            )
        ),
    }


def subset_summary(
    *,
    collected,
    mask,
):
    y = collected[
        "labels"
    ][
        mask
    ]

    p = collected[
        "probabilities"
    ][
        mask
    ]

    if len(
        y
    ) == 0:
        raise RuntimeError(
            "Requested evaluation subset "
            "is empty."
        )

    pred = p.argmax(
        axis=1
    )

    true_probability = p[
        np.arange(
            len(y)
        ),
        y,
    ]

    nll = -np.log(
        np.clip(
            true_probability,
            EPS,
            1.0,
        )
    )

    return {
        "sample_count": int(
            len(y)
        ),

        "accuracy": float(
            accuracy_score(
                y,
                pred,
            )
        ),

        "macro_f1": float(
            f1_score(
                y,
                pred,

                labels=list(
                    range(
                        NUM_CLASSES
                    )
                ),

                average="macro",

                zero_division=0,
            )
        ),

        "correct_count": int(
            (
                pred == y
            ).sum()
        ),

        "mean_nll": float(
            nll.mean()
        ),

        "mean_true_probability": float(
            true_probability.mean()
        ),

        "per_class_recall": [
            float(value)
            for value in (
                recall_score(
                    y,
                    pred,

                    labels=list(
                        range(
                            NUM_CLASSES
                        )
                    ),

                    average=None,

                    zero_division=0,
                )
            )
        ],
    }


def nll_vector(
    collected,
):
    y = collected[
        "labels"
    ]

    p = collected[
        "probabilities"
    ]

    true_probability = p[
        np.arange(
            len(y)
        ),
        y,
    ]

    return -np.log(
        np.clip(
            true_probability,
            EPS,
            1.0,
        )
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--runs-root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--checkpoint-name",
        required=True,
        help=(
            "Filename inside each arm's "
            "checkpoints directory, e.g. "
            "last_checkpoint.pth or "
            "epoch_020.pth."
        ),
    )

    parser.add_argument(
        "--expected-epoch",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=144,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.expected_epoch not in (
        1,
        20,
        30,
        40,
    ):
        raise ValueError(
            "Evaluator expected epoch must be "
            "one of 1/20/30/40."
        )

    (
        contract,
        salvage_set,
        counter_set,
    ) = verify_contract()

    device = torch.device(
        args.device
    )

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable."
            )

        torch.cuda.set_device(
            device
        )

    (
        loader,
        dataset,
        base_indices,
    ) = build_validation_loader(
        workers=args.workers,
        batch_size=args.batch_size,
    )

    arms = (
        "control",
        "global_hn",
        "frozen_rcpt",
    )

    collected = {}

    print()
    print("=" * 100)
    print("F-RCPT FORMAL GATE-B EVALUATION")
    print("=" * 100)

    print(
        "expected epoch :",
        args.expected_epoch,
    )

    print(
        "checkpoint     :",
        args.checkpoint_name,
    )

    print(
        "salvage N      :",
        len(
            salvage_set
        ),
    )

    print(
        "counter N      :",
        len(
            counter_set
        ),
    )

    print(
        "bootstrap      :",
        BOOTSTRAPS,
    )

    print(
        "official test  : NO"
    )

    print()

    for arm in arms:
        checkpoint_path = (
            args.runs_root
            / arm
            / "checkpoints"
            / args.checkpoint_name
        )

        print(
            f"Collecting {arm}:"
        )

        collected[
            arm
        ] = collect_checkpoint(
            checkpoint_path=(
                checkpoint_path
            ),

            expected_arm=arm,

            expected_epoch=(
                args.expected_epoch
            ),

            loader=loader,

            dataset=dataset,

            base_indices=(
                base_indices
            ),

            device=device,
        )

    # Every arm must evaluate the exact same examples and labels.
    reference_indices = collected[
        "control"
    ][
        "dataset_indices"
    ]

    reference_labels = collected[
        "control"
    ][
        "labels"
    ]

    for arm in arms[
        1:
    ]:
        if not np.array_equal(
            collected[
                arm
            ][
                "dataset_indices"
            ],
            reference_indices,
        ):
            raise RuntimeError(
                "Arm evaluation-index mismatch."
            )

        if not np.array_equal(
            collected[
                arm
            ][
                "labels"
            ],
            reference_labels,
        ):
            raise RuntimeError(
                "Arm evaluation-label mismatch."
            )

    full_mask = np.ones(
        EXPECTED_VAL,
        dtype=bool,
    )

    salvage_mask = np.asarray(
        [
            int(index)
            in salvage_set

            for index
            in reference_indices
        ],
        dtype=bool,
    )

    counter_mask = np.asarray(
        [
            int(index)
            in counter_set

            for index
            in reference_indices
        ],
        dtype=bool,
    )

    if int(
        salvage_mask.sum()
    ) != EXPECTED_SALVAGE:
        raise RuntimeError(
            "Fixed salvage mask does not "
            "contain 51 samples."
        )

    if int(
        counter_mask.sum()
    ) != EXPECTED_COUNTER:
        raise RuntimeError(
            "Fixed counterargument mask does "
            "not contain 332 samples."
        )

    summaries = {}

    for arm in arms:
        summaries[
            arm
        ] = {
            "full_validation": (
                subset_summary(
                    collected=(
                        collected[
                            arm
                        ]
                    ),
                    mask=full_mask,
                )
            ),

            "fixed_salvage": (
                subset_summary(
                    collected=(
                        collected[
                            arm
                        ]
                    ),
                    mask=salvage_mask,
                )
            ),

            "fixed_counterargument": (
                subset_summary(
                    collected=(
                        collected[
                            arm
                        ]
                    ),
                    mask=counter_mask,
                )
            ),

            "checkpoint_sha256": (
                collected[
                    arm
                ][
                    "checkpoint_sha256"
                ]
            ),
        }

    # ================================================================
    # PRIMARY PRE-REGISTERED CAUSAL GATE
    # ================================================================

    c0_nll = nll_vector(
        collected[
            "control"
        ]
    )

    c1_nll = nll_vector(
        collected[
            "global_hn"
        ]
    )

    c2_nll = nll_vector(
        collected[
            "frozen_rcpt"
        ]
    )

    salvage_delta = (
        c2_nll[
            salvage_mask
        ]
        - c0_nll[
            salvage_mask
        ]
    )

    primary_bootstrap = (
        paired_bootstrap_mean_delta(
            salvage_delta
        )
    )

    primary_pass = bool(
        primary_bootstrap[
            "ci95"
        ][
            1
        ]
        < 0.0
    )

    # ================================================================
    # PROTECTION GATES
    # ================================================================

    c0_full = summaries[
        "control"
    ][
        "full_validation"
    ]

    c1_full = summaries[
        "global_hn"
    ][
        "full_validation"
    ]

    c2_full = summaries[
        "frozen_rcpt"
    ][
        "full_validation"
    ]

    accuracy_delta_pp = float(
        100.0
        * (
            c2_full[
                "accuracy"
            ]
            - c0_full[
                "accuracy"
            ]
        )
    )

    macro_f1_delta_pp = float(
        100.0
        * (
            c2_full[
                "macro_f1"
            ]
            - c0_full[
                "macro_f1"
            ]
        )
    )

    accuracy_protection_pass = bool(
        accuracy_delta_pp
        >= -0.10
    )

    macro_f1_protection_pass = bool(
        macro_f1_delta_pp
        >= -0.20
    )

    c0_salvage = summaries[
        "control"
    ][
        "fixed_salvage"
    ]

    c2_salvage = summaries[
        "frozen_rcpt"
    ][
        "fixed_salvage"
    ]

    salvage_correct_delta = int(
        c2_salvage[
            "correct_count"
        ]
        - c0_salvage[
            "correct_count"
        ]
    )

    salvage_decision_pass = bool(
        salvage_correct_delta
        >= 0
    )

    salvage_preferred_margin = bool(
        salvage_correct_delta
        >= 2
    )

    # ================================================================
    # REGIONAL-SPECIFICITY SUPPORTING EVIDENCE
    #
    # No post-hoc threshold is introduced here. We report the exact
    # C2-C1 directional quantities on the two predeclared domains.
    # ================================================================

    c1_counter = summaries[
        "global_hn"
    ][
        "fixed_counterargument"
    ]

    c2_counter = summaries[
        "frozen_rcpt"
    ][
        "fixed_counterargument"
    ]

    regional_specificity = {
        "full_validation_C2_minus_C1_accuracy_pp": float(
            100.0
            * (
                c2_full[
                    "accuracy"
                ]
                - c1_full[
                    "accuracy"
                ]
            )
        ),

        "full_validation_C2_minus_C1_macro_f1_pp": float(
            100.0
            * (
                c2_full[
                    "macro_f1"
                ]
                - c1_full[
                    "macro_f1"
                ]
            )
        ),

        "counterargument_C2_minus_C1_accuracy_pp": float(
            100.0
            * (
                c2_counter[
                    "accuracy"
                ]
                - c1_counter[
                    "accuracy"
                ]
            )
        ),

        "counterargument_C2_minus_C1_mean_nll": float(
            c2_counter[
                "mean_nll"
            ]
            - c1_counter[
                "mean_nll"
            ]
        ),
    }

    preregistered_numeric_gate_pass = bool(
        primary_pass
        and salvage_decision_pass
        and accuracy_protection_pass
        and macro_f1_protection_pass
    )

    result = {
        "status": "PASS",

        "evaluation_epoch": int(
            args.expected_epoch
        ),

        "formal_decision_epoch": 40,

        "is_formal_decision_epoch": bool(
            args.expected_epoch
            == 40
        ),

        "official_test_used": False,

        "contract_path": str(
            CONTRACT_FILE
        ),

        "contract_sha256": (
            CONTRACT_SHA256
        ),

        "checkpoint_name": (
            args.checkpoint_name
        ),

        "summaries": (
            summaries
        ),

        "primary_causal_gate": {
            "definition": (
                "NLL(C2)-NLL(C0) on fixed "
                "51-sample salvage subset"
            ),

            "bootstrap": (
                primary_bootstrap
            ),

            "pass": (
                primary_pass
            ),
        },

        "protection_gates": {
            "C2_minus_C0_accuracy_pp": (
                accuracy_delta_pp
            ),

            "accuracy_minimum_pp": -0.10,

            "accuracy_pass": (
                accuracy_protection_pass
            ),

            "C2_minus_C0_macro_f1_pp": (
                macro_f1_delta_pp
            ),

            "macro_f1_minimum_pp": -0.20,

            "macro_f1_pass": (
                macro_f1_protection_pass
            ),

            "salvage_correct_delta_C2_minus_C0": (
                salvage_correct_delta
            ),

            "salvage_decision_pass": (
                salvage_decision_pass
            ),

            "salvage_preferred_margin_plus_2": (
                salvage_preferred_margin
            ),
        },

        "regional_specificity": (
            regional_specificity
        ),

        "preregistered_numeric_gate_pass": (
            preregistered_numeric_gate_pass
        ),
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # ================================================================
    # HUMAN-READABLE REPORT
    # ================================================================

    print()
    print("=" * 110)
    print("F-RCPT GATE-B MATRIX")
    print("=" * 110)

    print(
        f"{'Arm':14s} "
        f"{'FullAcc%':>10s} "
        f"{'FullMF1%':>10s} "
        f"{'SalvAcc%':>10s} "
        f"{'SalvNLL':>10s} "
        f"{'SalvCorrect':>12s} "
        f"{'CtrAcc%':>10s} "
        f"{'CtrNLL':>10s}"
    )

    for arm in arms:
        full = summaries[
            arm
        ][
            "full_validation"
        ]

        salvage = summaries[
            arm
        ][
            "fixed_salvage"
        ]

        counter = summaries[
            arm
        ][
            "fixed_counterargument"
        ]

        print(
            f"{arm:14s} "
            f"{100*full['accuracy']:10.4f} "
            f"{100*full['macro_f1']:10.4f} "
            f"{100*salvage['accuracy']:10.4f} "
            f"{salvage['mean_nll']:10.6f} "
            f"{salvage['correct_count']:12d} "
            f"{100*counter['accuracy']:10.4f} "
            f"{counter['mean_nll']:10.6f}"
        )

    print()
    print("-" * 110)

    print(
        "Primary salvage NLL delta C2-C0 :",
        f"{primary_bootstrap['point_mean']:+.8f}",
    )

    print(
        "Primary bootstrap CI95           :",
        primary_bootstrap[
            "ci95"
        ],
    )

    print(
        "Primary causal gate              :",
        (
            "PASS"
            if primary_pass
            else "FAIL"
        ),
    )

    print()
    print(
        "C2-C0 full accuracy              :",
        f"{accuracy_delta_pp:+.4f} pp",
        "| threshold >= -0.10",
        "|",
        (
            "PASS"
            if accuracy_protection_pass
            else "FAIL"
        ),
    )

    print(
        "C2-C0 full Macro-F1              :",
        f"{macro_f1_delta_pp:+.4f} pp",
        "| threshold >= -0.20",
        "|",
        (
            "PASS"
            if macro_f1_protection_pass
            else "FAIL"
        ),
    )

    print(
        "C2-C0 salvage correct delta      :",
        f"{salvage_correct_delta:+d}",
        "| required >= 0",
        "|",
        (
            "PASS"
            if salvage_decision_pass
            else "FAIL"
        ),
    )

    print(
        "Preferred salvage margin +2      :",
        (
            "YES"
            if salvage_preferred_margin
            else "NO"
        ),
    )

    print()
    print(
        "C2-C1 full accuracy              :",
        f"{regional_specificity['full_validation_C2_minus_C1_accuracy_pp']:+.4f} pp",
    )

    print(
        "C2-C1 counter accuracy           :",
        f"{regional_specificity['counterargument_C2_minus_C1_accuracy_pp']:+.4f} pp",
    )

    print(
        "C2-C1 counter mean NLL           :",
        f"{regional_specificity['counterargument_C2_minus_C1_mean_nll']:+.8f}",
    )

    print()
    print(
        "PREREGISTERED NUMERIC GATE       :",
        (
            "PASS"
            if preregistered_numeric_gate_pass
            else "FAIL"
        ),
    )

    if (
        args.expected_epoch
        != 40
    ):
        print()
        print(
            "NOTE: This is NOT the formal "
            "Gate-B decision epoch."
        )

    print()
    print(
        "OFFICIAL RAF-DB TEST USED        : NO"
    )

    print(
        "Saved:",
        args.output
    )

    print("=" * 110)


if __name__ == "__main__":
    main()
