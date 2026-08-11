from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from sklearn.metrics import balanced_accuracy_score


ROOT = Path("/home/hifza/RRL_FER")

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

import crrf_hn_long_horizon as lh


# =============================================================================
# LOCKED LONG-HORIZON CONTRACT
# =============================================================================

FORMAL_EPOCH = 200
EXPECTED_N = 1842

ACC_ROUTE_PP = 0.50
MF1_ROUTE_PP = 1.00

MAP_SHA = (
    "28683c17662455ced22013cf60710e3b"
    "8449f00d269700b1055fd881ec6ffbc0"
)


# =============================================================================
# UTILITIES
# =============================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def checkpoint_epoch(checkpoint) -> int:
    return int(checkpoint["epoch"]) + 1


def ece_15(probabilities, labels) -> float:
    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)

    correct = (
        prediction == labels
    ).astype(np.float64)

    edges = np.linspace(
        0.0,
        1.0,
        16,
    )

    value = 0.0

    for index in range(15):
        lower = edges[index]
        upper = edges[index + 1]

        if index == 14:
            mask = (
                (confidence >= lower)
                & (confidence <= upper)
            )
        else:
            mask = (
                (confidence >= lower)
                & (confidence < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        bin_accuracy = float(
            correct[mask].mean()
        )

        bin_confidence = float(
            confidence[mask].mean()
        )

        value += (
            count / len(labels)
        ) * abs(
            bin_accuracy
            - bin_confidence
        )

    return float(value)


def load_checkpoint(
    path: Path,
    arm: str,
):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
    )

    if checkpoint.get("arm") != arm:
        raise RuntimeError(
            f"{arm}: checkpoint arm mismatch."
        )

    provenance = checkpoint[
        "provenance"
    ]

    if bool(
        provenance["official_test_used"]
    ):
        raise RuntimeError(
            f"{arm}: OFFICIAL RAF-DB TEST WAS USED."
        )

    if (
        provenance["evaluation_split"]
        != "train"
    ):
        raise RuntimeError(
            f"{arm}: expected locked internal-validation "
            "split from RAF training partition."
        )

    if arm == "F01":
        if (
            provenance[
                "frozen_map_sha256"
            ]
            != MAP_SHA
        ):
            raise RuntimeError(
                "F01 frozen Global-HN map SHA mismatch."
            )

    return checkpoint


def collect_predictions(
    *,
    arm,
    checkpoint,
    loader,
    device,
):
    model = lh.build_eval_model(
        arm,
        checkpoint,
        device,
    )

    result = lh.collect_eval_predictions(
        arm=arm,
        model=model,
        loader=loader,
        device=device,
    )

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def summarize(result):
    labels = np.asarray(
        result["labels"],
        dtype=np.int64,
    )

    predictions = np.asarray(
        result["prediction"],
        dtype=np.int64,
    )

    return {
        "accuracy": float(
            result["accuracy"]
        ),

        "macro_f1": float(
            result["macro_f1"]
        ),

        "mean_nll": float(
            result["mean_nll"]
        ),

        "ece_15": ece_15(
            result["probabilities"],
            labels,
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predictions,
            )
        ),

        "per_class_recall": [
            float(value)
            for value
            in result[
                "per_class_recall"
            ]
        ],
    }


def to_pp(value: float) -> float:
    return float(
        100.0 * value
    )


# =============================================================================
# EVALUATOR
# =============================================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    args = parser.parse_args()

    output_root = (
        args.output_root.resolve()
    )

    device = torch.device(
        args.device
    )

    print("=" * 110)
    print(
        "FROZEN GLOBAL-HN LONG-HORIZON "
        "FORMAL EVALUATOR"
    )
    print("=" * 110)

    print("formal epoch          :", FORMAL_EPOCH)
    print("internal val N        :", EXPECTED_N)
    print("official RAF test     : NO")
    print("primary statistic     : paired per-sample NLL")
    print("bootstrap replicates  :", lh.BOOTSTRAPS)
    print("=" * 110)

    # =========================================================================
    # FORMAL EPOCH-200 CHECKPOINTS
    # =========================================================================

    formal_paths = {
        "F00": (
            output_root
            / "F00"
            / "checkpoints"
            / "epoch_200.pth"
        ),

        "F01": (
            output_root
            / "F01"
            / "checkpoints"
            / "epoch_200.pth"
        ),
    }

    formal_checkpoints = {
        arm: load_checkpoint(
            path,
            arm,
        )
        for arm, path
        in formal_paths.items()
    }

    for arm, checkpoint in (
        formal_checkpoints.items()
    ):
        epoch = checkpoint_epoch(
            checkpoint
        )

        if epoch != FORMAL_EPOCH:
            raise RuntimeError(
                f"{arm}: expected epoch 200, "
                f"found epoch {epoch}."
            )

    # =========================================================================
    # INITIALIZATION CONTRACT
    # =========================================================================

    initial_sha_00 = (
        formal_checkpoints[
            "F00"
        ][
            "provenance"
        ][
            "initial_shared_baseline_sha256"
        ]
    )

    initial_sha_01 = (
        formal_checkpoints[
            "F01"
        ][
            "provenance"
        ][
            "initial_shared_baseline_sha256"
        ]
    )

    if (
        initial_sha_00
        != initial_sha_01
    ):
        raise RuntimeError(
            "F00/F01 initial POSTER++ "
            "states differ."
        )

    print(
        "initial POSTER++ SHA :",
        initial_sha_00,
    )

    # =========================================================================
    # 200-EPOCH SAMPLE ORDER CONTRACT
    # =========================================================================

    order_00 = [
        row[
            "training"
        ][
            "sample_order_sha256"
        ]
        for row
        in formal_checkpoints[
            "F00"
        ][
            "history"
        ]
    ]

    order_01 = [
        row[
            "training"
        ][
            "sample_order_sha256"
        ]
        for row
        in formal_checkpoints[
            "F01"
        ][
            "history"
        ]
    ]

    if len(order_00) != 200:
        raise RuntimeError(
            f"F00 history length="
            f"{len(order_00)}, expected 200."
        )

    if len(order_01) != 200:
        raise RuntimeError(
            f"F01 history length="
            f"{len(order_01)}, expected 200."
        )

    if order_00 != order_01:
        raise RuntimeError(
            "F00/F01 epoch-wise "
            "sample-order contract failed."
        )

    print(
        "training-order contract: PASS"
    )

    # =========================================================================
    # LOCKED INTERNAL VALIDATION LOADER
    # =========================================================================

    recipe = (
        lh.get_frozen_training_recipe(
            "rafdb"
        )
    )

    validation_indices = (
        lh.legacy.load_indices(
            lh.legacy.VAL_IDX,
            EXPECTED_N,
        )
    )

    (
        evaluation_loader,
        evaluation_dataset,
        resolved_indices,
    ) = lh.build_locked_evaluation_loader(
        protocol_key=(
            recipe.protocol_key
        ),

        split="train",

        batch_size=64,

        workers=2,

        seed=lh.SEED,

        indices=validation_indices,

        pin_memory=(
            device.type == "cuda"
        ),
    )

    if (
        len(evaluation_dataset)
        != EXPECTED_N
    ):
        raise RuntimeError(
            "Internal validation "
            f"N={len(evaluation_dataset)}, "
            f"expected {EXPECTED_N}."
        )

    # =========================================================================
    # FORMAL FIXED-EPOCH EVALUATION
    # =========================================================================

    print()
    print(
        "[FORMAL] evaluating F00 @ epoch 200",
        flush=True,
    )

    formal_00 = collect_predictions(
        arm="F00",

        checkpoint=(
            formal_checkpoints[
                "F00"
            ]
        ),

        loader=(
            evaluation_loader
        ),

        device=device,
    )

    print(
        "[FORMAL] evaluating F01 @ epoch 200",
        flush=True,
    )

    formal_01 = collect_predictions(
        arm="F01",

        checkpoint=(
            formal_checkpoints[
                "F01"
            ]
        ),

        loader=(
            evaluation_loader
        ),

        device=device,
    )

    if not np.array_equal(
        formal_00["sample_id"],
        formal_01["sample_id"],
    ):
        raise RuntimeError(
            "F00/F01 formal sample "
            "alignment failed."
        )

    if not np.array_equal(
        formal_00["labels"],
        formal_01["labels"],
    ):
        raise RuntimeError(
            "F00/F01 formal label "
            "alignment failed."
        )

    metrics_00 = summarize(
        formal_00
    )

    metrics_01 = summarize(
        formal_01
    )

    # =========================================================================
    # PRIMARY PAIRED NLL TEST
    # =========================================================================

    nll_00 = np.asarray(
        formal_00["nll"],
        dtype=np.float64,
    )

    nll_01 = np.asarray(
        formal_01["nll"],
        dtype=np.float64,
    )

    d_nll = (
        nll_01
        - nll_00
    )

    primary = (
        lh.paired_bootstrap_mean(
            d_nll,
            seed_offset=900,
        )
    )

    primary_pass = bool(
        primary[
            "ci95"
        ][1] < 0.0
    )

    delta_accuracy_pp = (
        to_pp(
            metrics_01["accuracy"]
            - metrics_00["accuracy"]
        )
    )

    delta_macro_f1_pp = (
        to_pp(
            metrics_01["macro_f1"]
            - metrics_00["macro_f1"]
        )
    )

    accuracy_route = bool(
        delta_accuracy_pp
        >= ACC_ROUTE_PP
        and delta_macro_f1_pp
        >= 0.0
    )

    macro_f1_route = bool(
        delta_macro_f1_pp
        >= MF1_ROUTE_PP
        and delta_accuracy_pp
        >= 0.0
    )

    authorize_multiseed = bool(
        primary_pass
        and (
            accuracy_route
            or macro_f1_route
        )
    )

    # =========================================================================
    # NET DECISION CORRECTIONS
    # =========================================================================

    labels = np.asarray(
        formal_00["labels"],
        dtype=np.int64,
    )

    pred_00 = np.asarray(
        formal_00["prediction"],
        dtype=np.int64,
    )

    pred_01 = np.asarray(
        formal_01["prediction"],
        dtype=np.int64,
    )

    wrong_to_correct = int(
        (
            (pred_00 != labels)
            & (pred_01 == labels)
        ).sum()
    )

    correct_to_wrong = int(
        (
            (pred_00 == labels)
            & (pred_01 != labels)
        ).sum()
    )

    net_corrections = int(
        wrong_to_correct
        - correct_to_wrong
    )

    # =========================================================================
    # SECONDARY BEST-MACRO-F1 CHECKPOINTS
    # =========================================================================

    best_paths = {
        "F00": (
            output_root
            / "F00"
            / "checkpoints"
            / "best_macro_f1.pth"
        ),

        "F01": (
            output_root
            / "F01"
            / "checkpoints"
            / "best_macro_f1.pth"
        ),
    }

    best_checkpoints = {
        arm: load_checkpoint(
            path,
            arm,
        )
        for arm, path
        in best_paths.items()
    }

    best_epoch_00 = checkpoint_epoch(
        best_checkpoints["F00"]
    )

    best_epoch_01 = checkpoint_epoch(
        best_checkpoints["F01"]
    )

    print()
    print(
        "[SECONDARY] F00 best-MF1 "
        f"epoch={best_epoch_00}",
        flush=True,
    )

    selected_00 = collect_predictions(
        arm="F00",

        checkpoint=(
            best_checkpoints[
                "F00"
            ]
        ),

        loader=(
            evaluation_loader
        ),

        device=device,
    )

    print(
        "[SECONDARY] F01 best-MF1 "
        f"epoch={best_epoch_01}",
        flush=True,
    )

    selected_01 = collect_predictions(
        arm="F01",

        checkpoint=(
            best_checkpoints[
                "F01"
            ]
        ),

        loader=(
            evaluation_loader
        ),

        device=device,
    )

    selected_metrics_00 = summarize(
        selected_00
    )

    selected_metrics_01 = summarize(
        selected_01
    )

    # =========================================================================
    # SAVE PER-SAMPLE FORMAL EVIDENCE
    # =========================================================================

    artifact_path = (
        output_root
        / "hn200_epoch200_per_sample.npz"
    )

    np.savez_compressed(
        artifact_path,

        sample_id=(
            formal_00["sample_id"]
        ),

        label=(
            formal_00["labels"]
        ),

        nll_F00_e200=nll_00,

        nll_F01_e200=nll_01,

        d_nll_F01_minus_F00=(
            d_nll
        ),

        logits_F00_e200=(
            formal_00["logits"]
        ),

        logits_F01_e200=(
            formal_01["logits"]
        ),

        prediction_F00_e200=(
            pred_00
        ),

        prediction_F01_e200=(
            pred_01
        ),
    )

    # =========================================================================
    # MACHINE-READABLE RESULT
    # =========================================================================

    result = {
        "experiment": (
            "Frozen-Global-HN-Long-Horizon"
        ),

        "seed": int(
            lh.SEED
        ),

        "formal_epoch": (
            FORMAL_EPOCH
        ),

        "official_test_used": False,

        "initial_shared_baseline_sha256": (
            initial_sha_00
        ),

        "training_order_contract": (
            "PASS"
        ),

        "frozen_hn": {
            "map_sha256": (
                MAP_SHA
            ),

            "active_count": int(
                lh.NACTIVE
            ),

            "active_weight": 1.0,

            "lambda_pair": float(
                lh.LAMBDA_PAIR
            ),
        },

        "formal_fixed_epoch_200": {
            "F00": (
                metrics_00
            ),

            "F01": (
                metrics_01
            ),

            "delta_accuracy_pp": float(
                delta_accuracy_pp
            ),

            "delta_macro_f1_pp": float(
                delta_macro_f1_pp
            ),

            "paired_nll_F01_minus_F00": (
                primary
            ),

            "wrong_to_correct": (
                wrong_to_correct
            ),

            "correct_to_wrong": (
                correct_to_wrong
            ),

            "net_corrections": (
                net_corrections
            ),
        },

        "predeclared_primary_gate": {
            "rule": (
                "upper95(mean[NLL_F01_e200 "
                "- NLL_F00_e200]) < 0"
            ),

            "pass": (
                primary_pass
            ),
        },

        "predeclared_multiseed_escalation": {
            "accuracy_route": {
                "rule": (
                    "delta Accuracy >= +0.50 pp "
                    "AND delta Macro-F1 >= 0"
                ),

                "pass": (
                    accuracy_route
                ),
            },

            "macro_f1_route": {
                "rule": (
                    "delta Macro-F1 >= +1.00 pp "
                    "AND delta Accuracy >= 0"
                ),

                "pass": (
                    macro_f1_route
                ),
            },

            "requires_primary_nll_pass": True,

            "authorize_seeds_43_44": (
                authorize_multiseed
            ),
        },

        "secondary_best_macro_f1": {
            "status": (
                "SECONDARY_NOT_PRIMARY"
            ),

            "selection_rule": (
                "highest internal-val Macro-F1 "
                "per arm; earliest epoch on exact tie"
            ),

            "F00_epoch": int(
                best_epoch_00
            ),

            "F01_epoch": int(
                best_epoch_01
            ),

            "F00": (
                selected_metrics_00
            ),

            "F01": (
                selected_metrics_01
            ),

            "delta_accuracy_pp": (
                to_pp(
                    selected_metrics_01[
                        "accuracy"
                    ]
                    - selected_metrics_00[
                        "accuracy"
                    ]
                )
            ),

            "delta_macro_f1_pp": (
                to_pp(
                    selected_metrics_01[
                        "macro_f1"
                    ]
                    - selected_metrics_00[
                        "macro_f1"
                    ]
                )
            ),

            "delta_nll": float(
                selected_metrics_01[
                    "mean_nll"
                ]
                - selected_metrics_00[
                    "mean_nll"
                ]
            ),

            "delta_ece": float(
                selected_metrics_01[
                    "ece_15"
                ]
                - selected_metrics_00[
                    "ece_15"
                ]
            ),
        },

        "per_sample_artifact": {
            "path": str(
                artifact_path
            ),

            "sha256": (
                sha256_file(
                    artifact_path
                )
            ),
        },
    }

    result_path = (
        output_root
        / "hn200_formal_result.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # =========================================================================
    # HUMAN-READABLE VERDICT
    # =========================================================================

    print()
    print("=" * 110)
    print(
        "FROZEN GLOBAL-HN LONG-HORIZON "
        "GATE — SEED 42"
    )
    print("=" * 110)

    print(
        f"{'Model':8s}"
        f"{'Acc%':>12s}"
        f"{'MF1%':>12s}"
        f"{'NLL':>14s}"
        f"{'ECE':>14s}"
        f"{'BAcc%':>12s}"
    )

    for arm, metrics in (
        ("F00", metrics_00),
        ("F01", metrics_01),
    ):
        print(
            f"{arm:8s}"
            f"{100.0 * metrics['accuracy']:12.4f}"
            f"{100.0 * metrics['macro_f1']:12.4f}"
            f"{metrics['mean_nll']:14.6f}"
            f"{metrics['ece_15']:14.6f}"
            f"{100.0 * metrics['balanced_accuracy']:12.4f}"
        )

    print()
    print(
        f"Delta Accuracy        : "
        f"{delta_accuracy_pp:+.4f} pp"
    )

    print(
        f"Delta Macro-F1       : "
        f"{delta_macro_f1_pp:+.4f} pp"
    )

    print(
        f"Mean delta NLL       : "
        f"{primary['mean']:+.8f}"
    )

    print(
        "Paired NLL CI95      : "
        f"[{primary['ci95'][0]:+.8f}, "
        f"{primary['ci95'][1]:+.8f}]"
    )

    print(
        f"Wrong -> Correct     : "
        f"{wrong_to_correct}"
    )

    print(
        f"Correct -> Wrong     : "
        f"{correct_to_wrong}"
    )

    print(
        f"Net corrections      : "
        f"{net_corrections:+d}"
    )

    print()
    print(
        "PRIMARY NLL GATE      :",
        (
            "PASS"
            if primary_pass
            else "FAIL"
        ),
    )

    print(
        "ACCURACY ROUTE        :",
        (
            "PASS"
            if accuracy_route
            else "FAIL"
        ),
    )

    print(
        "MACRO-F1 ROUTE        :",
        (
            "PASS"
            if macro_f1_route
            else "FAIL"
        ),
    )

    print(
        "AUTHORIZE SEEDS 43/44:",
        (
            "YES"
            if authorize_multiseed
            else "NO"
        ),
    )

    print()
    print("-" * 110)
    print(
        "SECONDARY BEST-MACRO-F1 "
        "CHECKPOINT COMPARISON"
    )
    print("-" * 110)

    print(
        f"F00 selected epoch    : "
        f"{best_epoch_00}"
    )

    print(
        f"F01 selected epoch    : "
        f"{best_epoch_01}"
    )

    print(
        "F00 selected Acc/MF1  : "
        f"{100.0 * selected_metrics_00['accuracy']:.4f}"
        " / "
        f"{100.0 * selected_metrics_00['macro_f1']:.4f}"
    )

    print(
        "F01 selected Acc/MF1  : "
        f"{100.0 * selected_metrics_01['accuracy']:.4f}"
        " / "
        f"{100.0 * selected_metrics_01['macro_f1']:.4f}"
    )

    print()
    print(
        "Best-MF1 checkpoint comparison is SECONDARY."
    )

    print(
        "Formal efficacy decision uses FIXED EPOCH 200."
    )

    print(
        "Official RAF-DB test used: NO."
    )

    print()
    print(
        "Saved result:",
        result_path,
    )

    print(
        "Saved per-sample artifact:",
        artifact_path,
    )

    print("=" * 110)


if __name__ == "__main__":
    main()
