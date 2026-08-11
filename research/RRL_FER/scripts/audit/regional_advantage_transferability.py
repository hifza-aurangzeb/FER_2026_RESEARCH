from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
)

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
    build_locked_evaluation_loader,
)

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)

from rrlfer.training.experiment import (
    get_frozen_training_recipe,
    set_locked_dataset_epoch,
)


# =============================================================================
# CONFIG
# =============================================================================

ROOT = Path(
    "/home/hifza/RRL_FER"
)

OUT = (
    ROOT
    / "audits/architecture_v11/"
      "regional_advantage_transferability_s42"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device(
    "cuda:0"
)

EPS = 1e-12

BOOTSTRAPS = 1000
PERMUTATIONS = 100

BOOTSTRAP_SEED = 20260809
PERMUTATION_SEED = 20260809


CHECKPOINTS = {
    "v23_best_macro_f1": (
        ROOT
        / "audits/architecture_v11/"
          "v23_effectiveness_seed42/"
          "rrlp_v23_s42_e200/"
          "checkpoints/best_macro_f1.pth"
    ),

    "v23_best_accuracy": (
        ROOT
        / "audits/architecture_v11/"
          "v23_effectiveness_seed42/"
          "rrlp_v23_s42_e200/"
          "checkpoints/best_accuracy.pth"
    ),

    "v23_last": (
        ROOT
        / "audits/architecture_v11/"
          "v23_effectiveness_seed42/"
          "rrlp_v23_s42_e200/"
          "checkpoints/last_checkpoint.pth"
    ),
}


# =============================================================================
# UTILITIES
# =============================================================================

def percentile_ci(
    values,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    lower, upper = np.percentile(
        values,
        [
            2.5,
            97.5,
        ],
    )

    return [
        float(lower),
        float(upper),
    ]


def teacher_summary(
    *,
    name,
    probabilities,
    global_probabilities,
    labels,
    num_classes,
):
    q = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    p0 = np.asarray(
        global_probabilities,
        dtype=np.float64,
    )

    y = np.asarray(
        labels,
        dtype=np.int64,
    )

    n = len(y)

    index = np.arange(
        n
    )

    q_y = q[
        index,
        y,
    ]

    p0_y = p0[
        index,
        y,
    ]

    q_y = np.clip(
        q_y,
        EPS,
        1.0,
    )

    p0_y = np.clip(
        p0_y,
        EPS,
        1.0,
    )

    pred_q = q.argmax(
        axis=1
    )

    pred_0 = p0.argmax(
        axis=1
    )

    global_correct = (
        pred_0 == y
    )

    teacher_correct = (
        pred_q == y
    )

    global_wrong = (
        ~global_correct
    )

    rescue = (
        global_wrong
        & teacher_correct
    )

    harm = (
        global_correct
        & (~teacher_correct)
    )

    wrong_wrong = (
        global_wrong
        & (~teacher_correct)
    )

    advantage_nll = (
        np.log(q_y)
        - np.log(p0_y)
    )

    advantage_probability = (
        q_y
        - p0_y
    )

    accuracy = float(
        accuracy_score(
            y,
            pred_q,
        )
    )

    global_accuracy = float(
        accuracy_score(
            y,
            pred_0,
        )
    )

    macro_f1 = float(
        f1_score(
            y,
            pred_q,
            labels=list(
                range(
                    num_classes
                )
            ),
            average="macro",
            zero_division=0,
        )
    )

    global_macro_f1 = float(
        f1_score(
            y,
            pred_0,
            labels=list(
                range(
                    num_classes
                )
            ),
            average="macro",
            zero_division=0,
        )
    )

    global_errors = int(
        global_wrong.sum()
    )

    global_correct_count = int(
        global_correct.sum()
    )

    result = {
        "name": name,

        "sample_count": int(
            n
        ),

        "accuracy": accuracy,

        "macro_f1": macro_f1,

        "global_accuracy": (
            global_accuracy
        ),

        "global_macro_f1": (
            global_macro_f1
        ),

        "accuracy_gain_pp": float(
            100.0
            * (
                accuracy
                - global_accuracy
            )
        ),

        "macro_f1_gain_pp": float(
            100.0
            * (
                macro_f1
                - global_macro_f1
            )
        ),

        "nll": float(
            -np.log(q_y).mean()
        ),

        "global_nll": float(
            -np.log(p0_y).mean()
        ),

        "mean_true_probability": float(
            q_y.mean()
        ),

        "global_mean_true_probability": float(
            p0_y.mean()
        ),

        "mean_advantage_nll": float(
            advantage_nll.mean()
        ),

        "median_advantage_nll": float(
            np.median(
                advantage_nll
            )
        ),

        "mean_advantage_probability": float(
            advantage_probability.mean()
        ),

        # A_NLL > 0 iff q_y > p0_y because log is monotonic.
        "positive_advantage_fraction": float(
            (
                advantage_probability
                > 0.0
            ).mean()
        ),

        "global_errors": (
            global_errors
        ),

        "global_correct": (
            global_correct_count
        ),

        "global_wrong_teacher_correct": int(
            rescue.sum()
        ),

        "global_correct_teacher_wrong": int(
            harm.sum()
        ),

        "global_wrong_teacher_wrong": int(
            wrong_wrong.sum()
        ),

        "transition_net": int(
            rescue.sum()
            - harm.sum()
        ),

        "rescue_rate_given_global_wrong": (
            float(
                rescue.sum()
                / global_errors
            )
            if global_errors
            else 0.0
        ),

        "harm_rate_given_global_correct": (
            float(
                harm.sum()
                / global_correct_count
            )
            if global_correct_count
            else 0.0
        ),

        "mean_advantage_probability_global_wrong": (
            float(
                advantage_probability[
                    global_wrong
                ].mean()
            )
            if global_wrong.any()
            else 0.0
        ),

        "mean_advantage_probability_global_correct": (
            float(
                advantage_probability[
                    global_correct
                ].mean()
            )
            if global_correct.any()
            else 0.0
        ),
    }

    arrays = {
        "q_y": q_y,
        "p0_y": p0_y,

        "advantage_nll": (
            advantage_nll
        ),

        "advantage_probability": (
            advantage_probability
        ),

        "global_correct": (
            global_correct
        ),

        "teacher_correct": (
            teacher_correct
        ),

        "rescue": rescue,
        "harm": harm,
    }

    return (
        result,
        arrays,
    )


def bootstrap_teacher(
    *,
    arrays,
    sample_count,
):
    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    advantage_nll = (
        arrays[
            "advantage_nll"
        ]
    )

    advantage_probability = (
        arrays[
            "advantage_probability"
        ]
    )

    global_correct = (
        arrays[
            "global_correct"
        ]
    )

    teacher_correct = (
        arrays[
            "teacher_correct"
        ]
    )

    rescue = arrays[
        "rescue"
    ]

    global_wrong = (
        ~global_correct
    )

    mean_anll = []
    mean_ap = []
    positive_fraction = []
    accuracy_gain_pp = []
    rescue_rate = []

    for _ in range(
        BOOTSTRAPS
    ):
        indices = rng.integers(
            0,
            sample_count,
            size=sample_count,
        )

        mean_anll.append(
            float(
                advantage_nll[
                    indices
                ].mean()
            )
        )

        mean_ap.append(
            float(
                advantage_probability[
                    indices
                ].mean()
            )
        )

        positive_fraction.append(
            float(
                (
                    advantage_probability[
                        indices
                    ]
                    > 0.0
                ).mean()
            )
        )

        accuracy_gain_pp.append(
            float(
                100.0
                * (
                    teacher_correct[
                        indices
                    ].mean()
                    - global_correct[
                        indices
                    ].mean()
                )
            )
        )

        sampled_global_wrong = (
            global_wrong[
                indices
            ]
        )

        denominator = int(
            sampled_global_wrong.sum()
        )

        rescue_rate.append(
            float(
                rescue[
                    indices
                ].sum()
                / denominator
            )
            if denominator
            else 0.0
        )

    return {
        "mean_advantage_nll_ci95": (
            percentile_ci(
                mean_anll
            )
        ),

        "mean_advantage_probability_ci95": (
            percentile_ci(
                mean_ap
            )
        ),

        "positive_advantage_fraction_ci95": (
            percentile_ci(
                positive_fraction
            )
        ),

        "accuracy_gain_pp_ci95": (
            percentile_ci(
                accuracy_gain_pp
            )
        ),

        "rescue_rate_ci95": (
            percentile_ci(
                rescue_rate
            )
        ),
    }


def bootstrap_teacher_difference(
    *,
    q_a,
    q_b,
    labels,
):
    """Paired bootstrap for teacher A minus teacher B."""

    q_a = np.asarray(
        q_a,
        dtype=np.float64,
    )

    q_b = np.asarray(
        q_b,
        dtype=np.float64,
    )

    y = np.asarray(
        labels,
        dtype=np.int64,
    )

    n = len(
        y
    )

    index = np.arange(
        n
    )

    a_true = q_a[
        index,
        y,
    ]

    b_true = q_b[
        index,
        y,
    ]

    a_correct = (
        q_a.argmax(
            axis=1
        )
        == y
    )

    b_correct = (
        q_b.argmax(
            axis=1
        )
        == y
    )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
        + 17
    )

    probability_delta = []
    accuracy_delta_pp = []

    for _ in range(
        BOOTSTRAPS
    ):
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        probability_delta.append(
            float(
                (
                    a_true[
                        indices
                    ]
                    - b_true[
                        indices
                    ]
                ).mean()
            )
        )

        accuracy_delta_pp.append(
            float(
                100.0
                * (
                    a_correct[
                        indices
                    ].mean()
                    - b_correct[
                        indices
                    ].mean()
                )
            )
        )

    return {
        "mean_true_probability_delta": float(
            (
                a_true
                - b_true
            ).mean()
        ),

        "mean_true_probability_delta_ci95": (
            percentile_ci(
                probability_delta
            )
        ),

        "accuracy_delta_pp": float(
            100.0
            * (
                a_correct.mean()
                - b_correct.mean()
            )
        ),

        "accuracy_delta_pp_ci95": (
            percentile_ci(
                accuracy_delta_pp
            )
        ),
    }


def permutation_reliability_null(
    *,
    regional_probabilities,
    reliability,
    global_probabilities,
    labels,
    num_classes,
    seed_offset,
):
    """Destroy reliability-to-region correspondence only."""

    pr = np.asarray(
        regional_probabilities,
        dtype=np.float64,
    )

    rho = np.asarray(
        reliability,
        dtype=np.float64,
    )

    p0 = np.asarray(
        global_probabilities,
        dtype=np.float64,
    )

    y = np.asarray(
        labels,
        dtype=np.int64,
    )

    n, regions, _ = (
        pr.shape
    )

    rng = np.random.default_rng(
        PERMUTATION_SEED
        + int(
            seed_offset
        )
    )

    metrics = {
        "accuracy_gain_pp": [],
        "mean_advantage_nll": [],
        "mean_advantage_probability": [],
        "positive_advantage_fraction": [],
        "rescue_rate_given_global_wrong": [],
    }

    for _ in range(
        PERMUTATIONS
    ):
        # Independent within-sample permutation.
        permutation = np.argsort(
            rng.random(
                (
                    n,
                    regions,
                )
            ),
            axis=1,
        )

        rho_permuted = (
            np.take_along_axis(
                rho,
                permutation,
                axis=1,
            )
        )

        mass = (
            rho_permuted.sum(
                axis=1,
                keepdims=True,
            )
        )

        normalized = (
            rho_permuted
            / np.maximum(
                mass,
                EPS,
            )
        )

        q = (
            normalized[
                :,
                :,
                None,
            ]
            * pr
        ).sum(
            axis=1
        )

        zero_mass = (
            mass.squeeze(1)
            <= EPS
        )

        if zero_mass.any():
            q[
                zero_mass
            ] = pr[
                zero_mass
            ].mean(
                axis=1
            )

        summary, _ = (
            teacher_summary(
                name="permuted",
                probabilities=q,
                global_probabilities=p0,
                labels=y,
                num_classes=(
                    num_classes
                ),
            )
        )

        for key in metrics:
            metrics[
                key
            ].append(
                float(
                    summary[
                        key
                    ]
                )
            )

    result = {}

    for key, values in (
        metrics.items()
    ):
        values = np.asarray(
            values,
            dtype=np.float64,
        )

        result[
            key
        ] = {
            "mean": float(
                values.mean()
            ),

            "std": float(
                values.std(
                    ddof=1
                )
            ),

            "null_95_interval": (
                percentile_ci(
                    values
                )
            ),
        }

    return result


# =============================================================================
# DATA COLLECTION
# =============================================================================

@torch.inference_mode()
def collect_domain(
    *,
    model,
    loader,
    view_name,
    domain_name,
):
    model.eval()

    labels_store = []
    global_prob_store = []
    regional_prob_store = []
    reliability_store = []

    batch_count = 0

    for batch_index, batch in enumerate(
        loader,
        start=1,
    ):
        view = getattr(
            batch.views,
            view_name,
        )

        image = (
            view.image.to(
                DEVICE,
                non_blocking=True,
            )
        )

        support = (
            view.valid_support.to(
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

            face_support=(
                support
            ),

            enable_crrf=True,

            enable_classification_fusion=False,

            enable_decision_rectifier=True,

            detach_reliability_for_fusion=True,
        )

        if (
            output.rectifier
            is None
        ):
            raise RuntimeError(
                "Regional rectifier output is required."
            )

        if (
            output.crrf
            is None
        ):
            raise RuntimeError(
                "CRRF output is required."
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
            output
            .rectifier
            .regional_probabilities
            .cpu()
        )

        reliability_store.append(
            output
            .crrf
            .effective_reliability
            .cpu()
        )

        batch_count += 1

        if (
            batch_index == 1
            or batch_index % 20 == 0
        ):
            print(
                f"    {domain_name}: "
                f"batch {batch_index}/"
                f"{len(loader)}"
            )

    labels = torch.cat(
        labels_store,
        dim=0,
    ).numpy()

    global_prob = torch.cat(
        global_prob_store,
        dim=0,
    ).numpy()

    regional_prob = torch.cat(
        regional_prob_store,
        dim=0,
    ).numpy()

    reliability = torch.cat(
        reliability_store,
        dim=0,
    ).numpy()

    return {
        "labels": labels,

        "global_probabilities": (
            global_prob
        ),

        "regional_probabilities": (
            regional_prob
        ),

        "reliability": (
            reliability
        ),

        "sample_count": int(
            len(
                labels
            )
        ),

        "batch_count": int(
            batch_count
        ),
    }


# =============================================================================
# TEACHER CONSTRUCTION
# =============================================================================

def construct_teachers(
    *,
    collected,
):
    y = (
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

    mass = rho.sum(
        axis=1,
        keepdims=True,
    )

    rho_normalized = (
        rho
        / np.maximum(
            mass,
            EPS,
        )
    )

    q_rho = (
        rho_normalized[
            :,
            :,
            None,
        ]
        * pr
    ).sum(
        axis=1
    )

    q_uniform = pr.mean(
        axis=1
    )

    zero_mass = (
        mass.squeeze(1)
        <= EPS
    )

    # Stable diagnostic fallback only.
    if zero_mass.any():
        q_rho[
            zero_mass
        ] = q_uniform[
            zero_mass
        ]

    true_region_probability = (
        pr[
            np.arange(
                n
            ),
            :,
            y,
        ]
    )

    oracle_region = (
        true_region_probability.argmax(
            axis=1
        )
    )

    q_oracle = pr[
        np.arange(
            n
        ),
        oracle_region,
        :,
    ]

    return {
        "q_rho": q_rho,
        "q_uniform": q_uniform,
        "q_oracle": q_oracle,

        "reliable_mass": (
            rho.mean(
                axis=1
            )
        ),

        "zero_reliability_mass": int(
            zero_mass.sum()
        ),

        "global_probabilities": p0,

        "labels": y,

        "regional_probabilities": pr,

        "reliability": rho,

        "num_classes": int(
            classes
        ),
    }


# =============================================================================
# DOMAIN ANALYSIS
# =============================================================================

def analyse_domain(
    *,
    checkpoint_name,
    checkpoint_epoch,
    domain_name,
    collected,
    permutation_seed_offset,
):
    teachers = (
        construct_teachers(
            collected=collected
        )
    )

    y = teachers[
        "labels"
    ]

    p0 = teachers[
        "global_probabilities"
    ]

    num_classes = teachers[
        "num_classes"
    ]

    summaries = {}

    bootstrap = {}

    teacher_arrays = {}

    for name in (
        "q_rho",
        "q_uniform",
        "q_oracle",
    ):
        summary, arrays = (
            teacher_summary(
                name=name,

                probabilities=(
                    teachers[
                        name
                    ]
                ),

                global_probabilities=(
                    p0
                ),

                labels=y,

                num_classes=(
                    num_classes
                ),
            )
        )

        summaries[
            name
        ] = summary

        teacher_arrays[
            name
        ] = arrays

        bootstrap[
            name
        ] = (
            bootstrap_teacher(
                arrays=arrays,

                sample_count=(
                    len(y)
                ),
            )
        )

    rho_vs_uniform = (
        bootstrap_teacher_difference(
            q_a=teachers[
                "q_rho"
            ],

            q_b=teachers[
                "q_uniform"
            ],

            labels=y,
        )
    )

    permutation_null = (
        permutation_reliability_null(
            regional_probabilities=(
                teachers[
                    "regional_probabilities"
                ]
            ),

            reliability=(
                teachers[
                    "reliability"
                ]
            ),

            global_probabilities=p0,

            labels=y,

            num_classes=(
                num_classes
            ),

            seed_offset=(
                permutation_seed_offset
            ),
        )
    )

    q_rho = summaries[
        "q_rho"
    ]

    perm_ap = (
        permutation_null[
            "mean_advantage_probability"
        ][
            "mean"
        ]
    )

    perm_acc = (
        permutation_null[
            "accuracy_gain_pp"
        ][
            "mean"
        ]
    )

    report = {
        "checkpoint": (
            checkpoint_name
        ),

        "checkpoint_epoch": int(
            checkpoint_epoch
        ),

        "domain": domain_name,

        "sample_count": int(
            len(y)
        ),

        "mean_reliable_mass": float(
            teachers[
                "reliable_mass"
            ].mean()
        ),

        "median_reliable_mass": float(
            np.median(
                teachers[
                    "reliable_mass"
                ]
            )
        ),

        "zero_reliability_mass": (
            teachers[
                "zero_reliability_mass"
            ]
        ),

        "teachers": summaries,

        "bootstrap": bootstrap,

        "q_rho_vs_uniform": (
            rho_vs_uniform
        ),

        "permuted_reliability_null": (
            permutation_null
        ),

        "q_rho_minus_permutation_null_mean": {
            "mean_advantage_probability": float(
                q_rho[
                    "mean_advantage_probability"
                ]
                - perm_ap
            ),

            "accuracy_gain_pp": float(
                q_rho[
                    "accuracy_gain_pp"
                ]
                - perm_acc
            ),
        },
    }

    print()
    print(
        "-" * 120
    )

    print(
        f"{checkpoint_name} "
        f"epoch={checkpoint_epoch} "
        f"domain={domain_name}"
    )

    print(
        "-" * 120
    )

    print(
        "samples             :",
        report[
            "sample_count"
        ],
    )

    print(
        "mean reliable mass  :",
        f"{report['mean_reliable_mass']:.6f}",
    )

    print(
        "zero-rho samples    :",
        report[
            "zero_reliability_mass"
        ],
    )

    print()
    print(
        f"{'Teacher':12s} "
        f"{'Acc%':>9s} "
        f"{'ΔAcc':>9s} "
        f"{'MF1%':>9s} "
        f"{'ΔMF1':>9s} "
        f"{'A>0%':>9s} "
        f"{'mean Ap':>11s} "
        f"{'Rescue':>8s} "
        f"{'Harm':>7s} "
        f"{'Net':>7s}"
    )

    for teacher_name in (
        "q_rho",
        "q_uniform",
        "q_oracle",
    ):
        row = summaries[
            teacher_name
        ]

        print(
            f"{teacher_name:12s} "
            f"{100*row['accuracy']:9.4f} "
            f"{row['accuracy_gain_pp']:+9.4f} "
            f"{100*row['macro_f1']:9.4f} "
            f"{row['macro_f1_gain_pp']:+9.4f} "
            f"{100*row['positive_advantage_fraction']:9.3f} "
            f"{row['mean_advantage_probability']:+11.6f} "
            f"{row['global_wrong_teacher_correct']:8d} "
            f"{row['global_correct_teacher_wrong']:7d} "
            f"{row['transition_net']:+7d}"
        )

    print()
    print(
        "qρ - uniform true-probability:",
        f"{rho_vs_uniform['mean_true_probability_delta']:+.6f}",
        "CI95=",
        rho_vs_uniform[
            "mean_true_probability_delta_ci95"
        ],
    )

    print(
        "qρ - uniform accuracy pp      :",
        f"{rho_vs_uniform['accuracy_delta_pp']:+.4f}",
        "CI95=",
        rho_vs_uniform[
            "accuracy_delta_pp_ci95"
        ],
    )

    print(
        "qρ mean Ap - permuted-null    :",
        f"{report['q_rho_minus_permutation_null_mean']['mean_advantage_probability']:+.6f}",
    )

    print(
        "qρ ΔAcc - permuted-null       :",
        f"{report['q_rho_minus_permutation_null_mean']['accuracy_gain_pp']:+.4f} pp",
    )

    print(
        "permuted-null ΔAcc 95% range :",
        permutation_null[
            "accuracy_gain_pp"
        ][
            "null_95_interval"
        ],
    )

    print(
        "qρ ΔAcc bootstrap CI95        :",
        bootstrap[
            "q_rho"
        ][
            "accuracy_gain_pp_ci95"
        ],
    )

    print(
        "qρ mean Ap bootstrap CI95     :",
        bootstrap[
            "q_rho"
        ][
            "mean_advantage_probability_ci95"
        ],
    )

    return report


# =============================================================================
# MAIN
# =============================================================================

all_reports = {}

for checkpoint_index, (
    checkpoint_name,
    checkpoint_path,
) in enumerate(
    CHECKPOINTS.items()
):
    print()
    print("=" * 120)
    print(checkpoint_name)
    print(checkpoint_path)
    print("=" * 120)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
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

    checkpoint_epoch = int(
        checkpoint[
            "epoch"
        ]
        + 1
    )

    # -------------------------------------------------------------------------
    # Build current source model.
    # Current repository may be v2.4, while these are v2.3 checkpoints.
    # The only expected missing state is outcome_prior.
    # -------------------------------------------------------------------------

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

    incompatible = (
        model.load_state_dict(
            checkpoint[
                "student_state"
            ],
            strict=False,
        )
    )

    missing = list(
        incompatible.missing_keys
    )

    unexpected = list(
        incompatible.unexpected_keys
    )

    if (
        missing
        not in (
            [],
            [
                "rectifier.outcome_prior"
            ],
        )
        or unexpected
    ):
        raise RuntimeError(
            "Unexpected checkpoint/source mismatch: "
            f"missing={missing}, "
            f"unexpected={unexpected}"
        )

    model.eval()

    # -------------------------------------------------------------------------
    # Locked loaders.
    # -------------------------------------------------------------------------

    bundle = (
        build_locked_dataloaders(
            recipe=recipe,

            seed=int(
                config[
                    "seed"
                ]
            ),

            batch_size=int(
                config[
                    "batch_size"
                ]
            ),

            workers=2,

            train_indices=(
                config[
                    "train_indices"
                ]
            ),

            evaluation_split=(
                config[
                    "evaluation_split_override"
                ]
            ),

            evaluation_indices=(
                config[
                    "evaluation_indices"
                ]
            ),

            pin_memory=True,
        )
    )

    if len(
        bundle.train_dataset
    ) != 10429:
        raise RuntimeError(
            "Unexpected RAF subtrain size: "
            f"{len(bundle.train_dataset)}"
        )

    if len(
        bundle.evaluation_dataset
    ) != 1842:
        raise RuntimeError(
            "Unexpected RAF internal-val size: "
            f"{len(bundle.evaluation_dataset)}"
        )

    # Clean deterministic view of exactly the same 10,429 subtrain samples.
    (
        clean_train_loader,
        clean_train_dataset,
        clean_train_indices,
    ) = (
        build_locked_evaluation_loader(
            protocol_key=(
                recipe.protocol_key
            ),

            split=(
                recipe.train_split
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
                    "train_indices"
                ]
            ),

            pin_memory=True,
        )
    )

    if len(
        clean_train_dataset
    ) != 10429:
        raise RuntimeError(
            "Clean subtrain audit loader "
            "does not contain 10,429 samples."
        )

    # Reproduce the checkpoint epoch's deterministic training-view state.
    set_locked_dataset_epoch(
        bundle.train_dataset,
        int(
            checkpoint[
                "epoch"
            ]
        ),
    )

    domains = {
        "subtrain_clean": (
            collect_domain(
                model=model,

                loader=(
                    clean_train_loader
                ),

                view_name="teacher",

                domain_name=(
                    "subtrain_clean"
                ),
            )
        ),

        "subtrain_degraded": (
            collect_domain(
                model=model,

                loader=(
                    bundle.train_loader
                ),

                view_name="student",

                domain_name=(
                    "subtrain_degraded"
                ),
            )
        ),

        "internal_validation": (
            collect_domain(
                model=model,

                loader=(
                    bundle
                    .evaluation_loader
                ),

                view_name="teacher",

                domain_name=(
                    "internal_validation"
                ),
            )
        ),
    }

    checkpoint_report = {}

    for domain_index, (
        domain_name,
        collected,
    ) in enumerate(
        domains.items()
    ):
        checkpoint_report[
            domain_name
        ] = (
            analyse_domain(
                checkpoint_name=(
                    checkpoint_name
                ),

                checkpoint_epoch=(
                    checkpoint_epoch
                ),

                domain_name=(
                    domain_name
                ),

                collected=(
                    collected
                ),

                permutation_seed_offset=(
                    checkpoint_index
                    * 1000
                    + domain_index
                    * 100
                ),
            )
        )

    all_reports[
        checkpoint_name
    ] = (
        checkpoint_report
    )

    checkpoint_out = (
        OUT
        / (
            checkpoint_name
            + "_rat.json"
        )
    )

    checkpoint_out.write_text(
        json.dumps(
            checkpoint_report,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "Saved:",
        checkpoint_out
    )

    del model

    torch.cuda.empty_cache()


# =============================================================================
# FINAL MATRIX
# =============================================================================

summary_path = (
    OUT
    / "rat_summary.json"
)

summary_path.write_text(
    json.dumps(
        all_reports,
        indent=2,
        sort_keys=True,
    ),
    encoding="utf-8",
)

print()
print()
print("=" * 120)
print("RAT FINAL MATRIX")
print("=" * 120)

for checkpoint_name, domains in (
    all_reports.items()
):
    print()
    print(
        checkpoint_name
    )

    for domain_name, report in (
        domains.items()
    ):
        rho = report[
            "teachers"
        ][
            "q_rho"
        ]

        uniform = report[
            "teachers"
        ][
            "q_uniform"
        ]

        oracle = report[
            "teachers"
        ][
            "q_oracle"
        ]

        difference = (
            report[
                "q_rho_vs_uniform"
            ]
        )

        permutation = (
            report[
                "q_rho_minus_permutation_null_mean"
            ]
        )

        print(
            f"  {domain_name:22s} "
            f"global={100*rho['global_accuracy']:7.3f}% "
            f"qρ={100*rho['accuracy']:7.3f}% "
            f"Δ={rho['accuracy_gain_pp']:+7.3f}pp "
            f"A>0={100*rho['positive_advantage_fraction']:6.2f}% "
            f"Ap={rho['mean_advantage_probability']:+.5f} "
            f"rescue={rho['global_wrong_teacher_correct']:4d} "
            f"harm={rho['global_correct_teacher_wrong']:4d} "
            f"net={rho['transition_net']:+4d}"
        )

        print(
            f"    uniform: "
            f"ΔAcc={uniform['accuracy_gain_pp']:+7.3f}pp "
            f"Ap={uniform['mean_advantage_probability']:+.5f} | "
            f"qρ-uniform="
            f"{difference['accuracy_delta_pp']:+.3f}pp "
            f"/ "
            f"{difference['mean_true_probability_delta']:+.5f}"
        )

        print(
            f"    perm-null advantage: "
            f"ΔAcc={permutation['accuracy_gain_pp']:+.3f}pp "
            f"Ap={permutation['mean_advantage_probability']:+.5f}"
        )

        print(
            f"    oracle: "
            f"ΔAcc={oracle['accuracy_gain_pp']:+7.3f}pp "
            f"rescue={oracle['global_wrong_teacher_correct']:4d} "
            f"harm={oracle['global_correct_teacher_wrong']:4d}"
        )

print()
print("=" * 120)
print("RAT INTERPRETATION")
print("=" * 120)

print(
    """
GREEN:
  q_rho has meaningful positive validation advantage,
  rescues global errors,
  beats q_uniform / permuted reliability,
  AND the signal remains present in subtrain_clean or especially
  subtrain_degraded.

YELLOW-A:
  regional teacher is useful, but q_rho ~= q_uniform / permutation.
  Regional evidence is real but reliability weighting is not yet
  earning the gain. Prefer pairwise/challenger transfer rather than
  claiming distributional reliability distillation.

YELLOW-B:
  validation teacher advantage is strong, but both training domains
  lose the signal. Live same-stream distillation is unsafe; use an
  OOF/EMA/held-out teaching mechanism.

RED:
  q_rho and q_uniform show little useful validation advantage.
  Do not build full-distribution ACRD. Preserve CRRF and use the
  already-demonstrated pairwise regional/challenger information instead.

This is Gate A only. No 200-epoch ACRD run is authorized by RAT alone.
"""
)

print(
    "Saved:",
    summary_path
)

print("=" * 120)
print(
    "REGIONAL ADVANTAGE TRANSFERABILITY AUDIT: PASS"
)
print("=" * 120)
