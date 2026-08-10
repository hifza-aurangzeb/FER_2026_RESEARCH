from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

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

VAL_INDICES_PATH = (
    SPLIT_ROOT
    / "rafdb_internal_val_indices_s20260806.json"
)

OUTPUT_PATH = (
    ROOT
    / "audits/architecture_v11/"
      "empirical_coupling_three_seed.json"
)

NUM_CLASSES = 7
SEEDS = (42, 43, 44)


def load_indices(path: Path) -> list[int]:
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        candidates = [
            value
            for value in payload.values()
            if isinstance(value, list)
        ]

        if len(candidates) != 1:
            raise RuntimeError(
                f"Cannot resolve index list from {path}"
            )

        values = candidates[0]
    else:
        raise RuntimeError(
            f"Unsupported index file: {path}"
        )

    values = [int(x) for x in values]

    if len(values) != 1842:
        raise RuntimeError(
            f"Expected 1842 validation indices; "
            f"found {len(values)}"
        )

    return values


def extract_batch(
    batch: Any,
) -> tuple[Tensor, Tensor, Tensor]:
    """Mirror the locked evaluate_student() batch contract exactly.

    Evaluation uses:
        collated.views.teacher.image
        collated.views.teacher.valid_support
        collated.label

    The student view is intentionally not used for inference.
    """

    if not hasattr(batch, "views"):
        raise RuntimeError(
            "Evaluation batch does not expose '.views'. "
            f"Received type: {type(batch)}"
        )

    if not hasattr(batch, "label"):
        raise RuntimeError(
            "Evaluation batch does not expose '.label'. "
            f"Received type: {type(batch)}"
        )

    views = batch.views

    if not hasattr(views, "teacher"):
        raise RuntimeError(
            "Evaluation views do not expose '.teacher'."
        )

    teacher = views.teacher

    if not hasattr(teacher, "image"):
        raise RuntimeError(
            "Teacher view does not expose '.image'."
        )

    if not hasattr(teacher, "valid_support"):
        raise RuntimeError(
            "Teacher view does not expose '.valid_support'."
        )

    return (
        teacher.image,
        teacher.valid_support,
        batch.label,
    )


def classification_metrics(
    labels: Tensor,
    predictions: Tensor,
) -> dict[str, float]:

    labels = labels.long().cpu()
    predictions = predictions.long().cpu()

    confusion = torch.bincount(
        labels * NUM_CLASSES + predictions,
        minlength=NUM_CLASSES * NUM_CLASSES,
    ).reshape(NUM_CLASSES, NUM_CLASSES).float()

    true_positive = confusion.diag()

    support = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)

    recall = torch.where(
        support > 0,
        true_positive / support,
        torch.zeros_like(support),
    )

    precision = torch.where(
        predicted > 0,
        true_positive / predicted,
        torch.zeros_like(predicted),
    )

    denominator = precision + recall

    f1 = torch.where(
        denominator > 0,
        2.0 * precision * recall / denominator,
        torch.zeros_like(denominator),
    )

    accuracy = (
        true_positive.sum()
        / confusion.sum().clamp_min(1.0)
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
    }


def true_class_margin(
    logits: Tensor,
    labels: Tensor,
) -> Tensor:
    """
    logits:
        [B, K] or [B, R, K]
    """

    if logits.ndim == 2:
        true_logits = logits.gather(
            1,
            labels[:, None],
        ).squeeze(1)

        mask = F.one_hot(
            labels,
            num_classes=logits.shape[-1],
        ).bool()

        competing = logits.masked_fill(
            mask,
            float("-inf"),
        ).max(dim=-1).values

        return true_logits - competing

    if logits.ndim == 3:
        expanded = labels[:, None].expand(
            -1,
            logits.shape[1],
        )

        true_logits = logits.gather(
            2,
            expanded.unsqueeze(-1),
        ).squeeze(-1)

        mask = F.one_hot(
            expanded,
            num_classes=logits.shape[-1],
        ).bool()

        competing = logits.masked_fill(
            mask,
            float("-inf"),
        ).max(dim=-1).values

        return true_logits - competing

    raise RuntimeError(
        f"Unsupported logit rank: {logits.ndim}"
    )


def summarize_vector(
    tensor: Tensor,
) -> dict[str, float]:

    tensor = tensor.detach().float().reshape(-1)

    return {
        "mean": float(tensor.mean()),
        "std": float(
            tensor.std(unbiased=False)
        ),
        "minimum": float(tensor.min()),
        "maximum": float(tensor.max()),
    }


def checkpoint_for_seed(seed: int) -> Path:
    return (
        ROOT
        / "audits/long_horizon/"
          f"stage_l2_matched_seed{seed}/"
          f"full_rrlp_s{seed}_e200_v1/"
          "checkpoints/best_macro_f1.pth"
    )


def inspect_state(
    state: dict[str, Tensor],
) -> dict[str, Any]:

    relevant_tokens = (
        "fusion",
        "reasoner.token_extractor",
        "reasoner.reliability_heads",
        "VIT.head",
    )

    names = [
        key
        for key in state
        if any(
            token.lower() in key.lower()
            for token in relevant_tokens
        )
    ]

    scalar_values = {}

    for key in names:
        value = state[key]

        if (
            torch.is_tensor(value)
            and value.numel() == 1
        ):
            scalar_values[key] = float(
                value.detach().cpu()
            )

    return {
        "state_tensor_count": len(state),
        "relevant_tensor_count": len(names),
        "relevant_names": names,
        "relevant_scalars": scalar_values,
    }


def main() -> None:
    device = torch.device("cuda:0")

    validation_indices = load_indices(
        VAL_INDICES_PATH
    )

    complete_report: dict[str, Any] = {
        "protocol": {
            "dataset": "RAF-DB",
            "evaluation_split": "train",
            "sample_count": 1842,
            "official_test_used": False,
            "checkpoint_selection": (
                "best_macro_f1"
            ),
        },
        "seeds": {},
    }

    max_batches_env = os.environ.get(
        "RRL_ARCH_AUDIT_MAX_BATCHES"
    )

    max_batches = (
        None
        if max_batches_env is None
        else int(max_batches_env)
    )

    for seed in SEEDS:
        print()
        print("=" * 100)
        print(f"SEED {seed}")
        print("=" * 100)

        checkpoint_path = checkpoint_for_seed(
            seed
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        print(
            "Checkpoint epoch:",
            checkpoint.get("epoch"),
        )

        print(
            "Top-level checkpoint keys:",
            sorted(checkpoint.keys()),
        )

        if "student_state" not in checkpoint:
            raise RuntimeError(
                "Checkpoint does not contain "
                "'student_state'."
            )

        student_state = checkpoint[
            "student_state"
        ]

        if not isinstance(
            student_state,
            dict,
        ):
            raise RuntimeError(
                "student_state is not a state dict."
            )

        state_report = inspect_state(
            student_state
        )

        print(
            "State tensors:",
            state_report["state_tensor_count"],
        )

        print(
            "Relevant tensors:",
            state_report[
                "relevant_tensor_count"
            ],
        )

        model, metadata = (
            build_locked_rrl_poster(
                num_classes=NUM_CLASSES,
                device=device,
                crrf_enabled=True,
                initial_residual_scale=0.128,
                classification_fusion_enabled=True,
            )
        )

        incompatible = model.load_state_dict(
            student_state,
            strict=True,
        )

        if (
            incompatible.missing_keys
            or incompatible.unexpected_keys
        ):
            raise RuntimeError(
                f"State mismatch: {incompatible}"
            )

        model.eval()

        learned_gamma = float(
            model.fusion.scale.detach().cpu()
        )

        print(
            f"Learned fusion gamma: "
            f"{learned_gamma:.9f}"
        )

        print(
            "Classifier head:",
            repr(model.bridge.classifier_head),
        )

        loader, dataset, normalized_indices = (
            build_locked_evaluation_loader(
                protocol_key="rafdb",
                split="train",
                batch_size=64,
                workers=2,
                seed=seed,
                indices=validation_indices,
                pin_memory=True,
            )
        )

        if len(dataset) != 1842:
            raise RuntimeError(
                f"Expected 1842 samples, "
                f"received {len(dataset)}."
            )

        labels_store = []
        baseline_logits_store = []
        full_logits_store = []

        global_norm_store = []
        regional_evidence_norm_store = []
        residual_norm_store = []
        residual_ratio_store = []
        regional_global_cosine_store = []

        availability_store = []
        stability_store = []
        usefulness_store = []
        reliability_store = []

        raw_margin_store = []
        refined_margin_store = []
        top_region_correct_store = []
        top2_region_correct_store = []
        any_region_correct_store = []

        head_baseline_error_store = []
        linear_baseline_error_store = []
        region_head_linear_error_store = []

        first_batch_zero_checked = False
        zero_multiplier_max_error = None

        with torch.no_grad():
            for batch_index, batch in enumerate(
                loader,
                start=1,
            ):
                if (
                    max_batches is not None
                    and batch_index > max_batches
                ):
                    break
                images, support, labels = extract_batch(
                    batch
                )

                images = images.to(
                    device,
                    non_blocking=True,
                )

                support = support.to(
                    device,
                    non_blocking=True,
                )

                labels = labels.to(
                    device,
                    non_blocking=True,
                ).long()

                output = model(
                    images,
                    face_support=support,
                    enable_crrf=True,
                    fusion_multiplier=1.0,
                    detach_reliability_for_fusion=True,
                )

                if output.crrf is None:
                    raise RuntimeError(
                        "CRRF output unexpectedly absent."
                    )

                if output.fusion is None:
                    raise RuntimeError(
                        "Fusion output unexpectedly absent."
                    )

                baseline_logits = (
                    output.baseline_logits
                )

                full_logits = output.logits

                global_embedding = (
                    output.baseline_features
                    .global_embedding
                )

                classifier_weight = (
                    output.baseline_features
                    .classifier_weight
                )

                classifier_bias = (
                    output.baseline_features
                    .classifier_bias
                )

                head_baseline_logits = (
                    model.bridge.classifier_head(
                        global_embedding
                    )
                )

                linear_baseline_logits = F.linear(
                    global_embedding,
                    classifier_weight,
                    classifier_bias,
                )

                head_baseline_error_store.append(
                    (
                        head_baseline_logits
                        - baseline_logits
                    )
                    .abs()
                    .amax(dim=1)
                    .cpu()
                )

                linear_baseline_error_store.append(
                    (
                        linear_baseline_logits
                        - baseline_logits
                    )
                    .abs()
                    .amax(dim=1)
                    .cpu()
                )

                if not first_batch_zero_checked:
                    zero_output = model(
                        images,
                        face_support=support,
                        enable_crrf=True,
                        fusion_multiplier=0.0,
                        detach_reliability_for_fusion=True,
                    )

                    zero_multiplier_max_error = float(
                        (
                            zero_output.logits
                            - head_baseline_logits
                        )
                        .abs()
                        .max()
                        .cpu()
                    )

                    first_batch_zero_checked = True

                crrf = output.crrf

                regional_evidence = (
                    crrf.regional_evidence
                )

                residual = (
                    output.fusion.residual_scale
                    * regional_evidence
                )

                global_norm = (
                    global_embedding.norm(
                        dim=1
                    )
                )

                regional_norm = (
                    regional_evidence.norm(
                        dim=1
                    )
                )

                residual_norm = residual.norm(
                    dim=1
                )

                residual_ratio = (
                    residual_norm
                    / global_norm.clamp_min(1e-8)
                )

                evidence_cosine = (
                    F.cosine_similarity(
                        regional_evidence,
                        global_embedding,
                        dim=1,
                    )
                )

                raw_tokens = (
                    crrf.regional_tokens
                    .regional_tokens
                )

                refined_tokens = (
                    crrf.diffusion
                    .refined_tokens
                )

                batch_size, regions, embed_dim = (
                    refined_tokens.shape
                )

                refined_head_logits = (
                    model.bridge.classifier_head(
                        refined_tokens.reshape(
                            batch_size * regions,
                            embed_dim,
                        )
                    )
                    .reshape(
                        batch_size,
                        regions,
                        NUM_CLASSES,
                    )
                )

                refined_linear_logits = F.linear(
                    refined_tokens,
                    classifier_weight,
                    classifier_bias,
                )

                raw_head_logits = (
                    model.bridge.classifier_head(
                        raw_tokens.reshape(
                            batch_size * regions,
                            embed_dim,
                        )
                    )
                    .reshape(
                        batch_size,
                        regions,
                        NUM_CLASSES,
                    )
                )

                region_head_linear_error_store.append(
                    (
                        refined_head_logits
                        - refined_linear_logits
                    )
                    .abs()
                    .amax(dim=-1)
                    .reshape(-1)
                    .cpu()
                )

                raw_margin = true_class_margin(
                    raw_head_logits,
                    labels,
                )

                refined_margin = true_class_margin(
                    refined_head_logits,
                    labels,
                )

                rho = (
                    crrf.effective_reliability
                )

                region_predictions = (
                    refined_head_logits.argmax(
                        dim=-1
                    )
                )

                region_correct = (
                    region_predictions
                    == labels[:, None]
                )

                top_region = rho.argmax(
                    dim=1,
                    keepdim=True,
                )

                top_region_correct = (
                    region_correct.gather(
                        1,
                        top_region,
                    )
                    .squeeze(1)
                )

                top2_region = rho.topk(
                    k=2,
                    dim=1,
                ).indices

                top2_correct = (
                    region_correct.gather(
                        1,
                        top2_region,
                    )
                    .any(dim=1)
                )

                any_region_correct = (
                    region_correct.any(dim=1)
                )

                labels_store.append(
                    labels.cpu()
                )

                baseline_logits_store.append(
                    baseline_logits.cpu()
                )

                full_logits_store.append(
                    full_logits.cpu()
                )

                global_norm_store.append(
                    global_norm.cpu()
                )

                regional_evidence_norm_store.append(
                    regional_norm.cpu()
                )

                residual_norm_store.append(
                    residual_norm.cpu()
                )

                residual_ratio_store.append(
                    residual_ratio.cpu()
                )

                regional_global_cosine_store.append(
                    evidence_cosine.cpu()
                )

                factors = (
                    crrf.reliability_factors
                )

                availability_store.append(
                    factors.availability.cpu()
                )

                stability_store.append(
                    factors.stability.cpu()
                )

                usefulness_store.append(
                    factors.usefulness.cpu()
                )

                reliability_store.append(
                    rho.cpu()
                )

                raw_margin_store.append(
                    raw_margin.cpu()
                )

                refined_margin_store.append(
                    refined_margin.cpu()
                )

                top_region_correct_store.append(
                    top_region_correct.cpu()
                )

                top2_region_correct_store.append(
                    top2_correct.cpu()
                )

                any_region_correct_store.append(
                    any_region_correct.cpu()
                )

                if (
                    batch_index == 1
                    or batch_index % 10 == 0
                ):
                    print(
                        f"[seed {seed}] "
                        f"batch {batch_index}/"
                        f"{len(loader)}"
                    )

        labels = torch.cat(
            labels_store
        )

        baseline_logits = torch.cat(
            baseline_logits_store
        )

        full_logits = torch.cat(
            full_logits_store
        )

        baseline_predictions = (
            baseline_logits.argmax(dim=1)
        )

        full_predictions = (
            full_logits.argmax(dim=1)
        )

        baseline_correct = (
            baseline_predictions == labels
        )

        full_correct = (
            full_predictions == labels
        )

        changed = (
            baseline_predictions
            != full_predictions
        )

        wrong_to_correct = (
            (~baseline_correct)
            & full_correct
        )

        correct_to_wrong = (
            baseline_correct
            & (~full_correct)
        )

        both_wrong_changed = (
            (~baseline_correct)
            & (~full_correct)
            & changed
        )

        logit_delta = (
            full_logits
            - baseline_logits
        )

        global_norms = torch.cat(
            global_norm_store
        )

        evidence_norms = torch.cat(
            regional_evidence_norm_store
        )

        residual_norms = torch.cat(
            residual_norm_store
        )

        residual_ratios = torch.cat(
            residual_ratio_store
        )

        evidence_cosines = torch.cat(
            regional_global_cosine_store
        )

        availability = torch.cat(
            availability_store
        )

        stability = torch.cat(
            stability_store
        )

        usefulness = torch.cat(
            usefulness_store
        )

        reliability = torch.cat(
            reliability_store
        )

        raw_margin = torch.cat(
            raw_margin_store
        )

        refined_margin = torch.cat(
            refined_margin_store
        )

        top_region_correct = torch.cat(
            top_region_correct_store
        )

        top2_region_correct = torch.cat(
            top2_region_correct_store
        )

        any_region_correct = torch.cat(
            any_region_correct_store
        )

        baseline_wrong = ~baseline_correct

        def conditional_rate(
            values: Tensor,
            condition: Tensor,
        ) -> float:
            count = int(condition.sum())

            if count == 0:
                return float("nan")

            return float(
                values[condition]
                .float()
                .mean()
            )

        seed_report = {
            "checkpoint": str(
                checkpoint_path
            ),
            "checkpoint_epoch": int(
                checkpoint["epoch"]
            ),
            "learned_gamma": (
                learned_gamma
            ),
            "state": state_report,
            "sample_count": int(
                labels.numel()
            ),
            "baseline_metrics": (
                classification_metrics(
                    labels,
                    baseline_predictions,
                )
            ),
            "full_metrics": (
                classification_metrics(
                    labels,
                    full_predictions,
                )
            ),
            "fusion_effect": {
                "prediction_change_count": int(
                    changed.sum()
                ),
                "prediction_change_rate": float(
                    changed.float().mean()
                ),
                "wrong_to_correct": int(
                    wrong_to_correct.sum()
                ),
                "correct_to_wrong": int(
                    correct_to_wrong.sum()
                ),
                "net_corrected": int(
                    wrong_to_correct.sum()
                    - correct_to_wrong.sum()
                ),
                "both_wrong_changed": int(
                    both_wrong_changed.sum()
                ),
                "mean_abs_logit_delta": float(
                    logit_delta.abs().mean()
                ),
                "mean_l2_logit_delta": float(
                    logit_delta.norm(
                        dim=1
                    ).mean()
                ),
                "max_abs_logit_delta": float(
                    logit_delta.abs().max()
                ),
            },
            "representation_coupling": {
                "global_norm": (
                    summarize_vector(
                        global_norms
                    )
                ),
                "regional_evidence_norm": (
                    summarize_vector(
                        evidence_norms
                    )
                ),
                "residual_norm": (
                    summarize_vector(
                        residual_norms
                    )
                ),
                "residual_global_ratio": (
                    summarize_vector(
                        residual_ratios
                    )
                ),
                "regional_global_cosine": (
                    summarize_vector(
                        evidence_cosines
                    )
                ),
            },
            "reliability_factors": {
                "availability": (
                    summarize_vector(
                        availability
                    )
                ),
                "stability": (
                    summarize_vector(
                        stability
                    )
                ),
                "usefulness": (
                    summarize_vector(
                        usefulness
                    )
                ),
                "reliability": (
                    summarize_vector(
                        reliability
                    )
                ),
            },
            "classifier_geometry": {
                "baseline_head_vs_baseline_max_error_mean": float(
                    torch.cat(
                        head_baseline_error_store
                    ).mean()
                ),
                "baseline_head_vs_baseline_max_error_max": float(
                    torch.cat(
                        head_baseline_error_store
                    ).max()
                ),
                "linear_vs_baseline_max_error_mean": float(
                    torch.cat(
                        linear_baseline_error_store
                    ).mean()
                ),
                "linear_vs_baseline_max_error_max": float(
                    torch.cat(
                        linear_baseline_error_store
                    ).max()
                ),
                "regional_head_vs_linear_max_error_mean": float(
                    torch.cat(
                        region_head_linear_error_store
                    ).mean()
                ),
                "regional_head_vs_linear_max_error_max": float(
                    torch.cat(
                        region_head_linear_error_store
                    ).max()
                ),
                "zero_multiplier_vs_head_max_error_first_batch": (
                    zero_multiplier_max_error
                ),
            },
            "regional_information": {
                "raw_true_margin_mean": float(
                    raw_margin.mean()
                ),
                "refined_true_margin_mean": float(
                    refined_margin.mean()
                ),
                "diffusion_margin_change_mean": float(
                    (
                        refined_margin
                        - raw_margin
                    ).mean()
                ),
                "top_reliability_region_accuracy": float(
                    top_region_correct
                    .float()
                    .mean()
                ),
                "any_region_correct_rate": float(
                    any_region_correct
                    .float()
                    .mean()
                ),
                "any_region_correct_given_baseline_wrong": (
                    conditional_rate(
                        any_region_correct,
                        baseline_wrong,
                    )
                ),
                "top2_reliability_region_correct_given_baseline_wrong": (
                    conditional_rate(
                        top2_region_correct,
                        baseline_wrong,
                    )
                ),
            },
        }

        complete_report[
            "seeds"
        ][str(seed)] = seed_report

        print()
        print("===== SUMMARY =====")
        print(
            "Baseline:",
            seed_report["baseline_metrics"],
        )
        print(
            "Full:",
            seed_report["full_metrics"],
        )
        print(
            "Gamma:",
            learned_gamma,
        )
        print(
            "Fusion:",
            seed_report["fusion_effect"],
        )
        print(
            "Residual/global:",
            seed_report[
                "representation_coupling"
            ]["residual_global_ratio"],
        )
        print(
            "Geometry:",
            seed_report[
                "classifier_geometry"
            ],
        )
        print(
            "Regional info:",
            seed_report[
                "regional_information"
            ],
        )
        print(
            "Reliability:",
            seed_report[
                "reliability_factors"
            ]["reliability"],
        )

        del model
        torch.cuda.empty_cache()

    OUTPUT_PATH.write_text(
        json.dumps(
            complete_report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print(
        "ARCHITECTURE EMPIRICAL COUPLING "
        "AUDIT: PASS"
    )
    print("=" * 100)
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
