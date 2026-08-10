from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
)

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
)
from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


# =============================================================================
# LOCKED AUDIT CONFIGURATION
# =============================================================================

ROOT = Path("/home/hifza/RRL_FER")

OUT = (
    ROOT
    / "audits/architecture_v11/"
      "decision_direction_audit_v2_s42"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device("cuda:0")

PRIMARY_CV_SEED = 20260809

N_SPLITS = 5
REPEAT_COUNT = 20

BOOTSTRAP_COUNT = 1000
BOOTSTRAP_SEED = 20260809

TOP_K_VALUES = (
    5,
    10,
    20,
    30,
    40,
    50,
    75,
    100,
    150,
    200,
)

OUTCOME_B = 0
OUTCOME_N = 1
OUTCOME_H = 2


CHECKPOINTS = {
    # --------------------------------------------------------------
    # v2.3:
    # ordinary population CE verifier.
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # v2.4:
    # balanced verifier + failed training-prior Bayes correction.
    # --------------------------------------------------------------
    "v24_best_macro_f1": (
        ROOT
        / "audits/architecture_v11/"
          "v24_effectiveness_seed42/"
          "rrlp_v24_s42_e200/"
          "checkpoints/best_macro_f1.pth"
    ),

    "v24_best_accuracy": (
        ROOT
        / "audits/architecture_v11/"
          "v24_effectiveness_seed42/"
          "rrlp_v24_s42_e200/"
          "checkpoints/best_accuracy.pth"
    ),

    "v24_last": (
        ROOT
        / "audits/architecture_v11/"
          "v24_effectiveness_seed42/"
          "rrlp_v24_s42_e200/"
          "checkpoints/last_checkpoint.pth"
    ),
}


# =============================================================================
# BASIC METRICS
# =============================================================================

def safe_auc(
    target,
    score,
):
    target = np.asarray(target)

    if np.unique(target).size < 2:
        return float("nan")

    return float(
        roc_auc_score(
            target,
            score,
        )
    )


def safe_ap(
    target,
    score,
):
    target = np.asarray(target)

    if np.unique(target).size < 2:
        return float("nan")

    return float(
        average_precision_score(
            target,
            score,
        )
    )


def make_final_prediction(
    *,
    accepted,
    global_pred,
    challenger,
):
    final_pred = np.array(
        global_pred,
        copy=True,
    )

    final_pred[
        accepted
    ] = challenger[
        accepted
    ]

    return final_pred


def intervention_metrics(
    *,
    accepted,
    outcomes,
    global_pred,
    challenger,
    labels,
    num_classes,
):
    accepted = np.asarray(
        accepted,
        dtype=bool,
    )

    outcomes = np.asarray(
        outcomes,
        dtype=np.int64,
    )

    final_pred = (
        make_final_prediction(
            accepted=accepted,
            global_pred=global_pred,
            challenger=challenger,
        )
    )

    b = int(
        np.sum(
            accepted
            & (
                outcomes
                == OUTCOME_B
            )
        )
    )

    n = int(
        np.sum(
            accepted
            & (
                outcomes
                == OUTCOME_N
            )
        )
    )

    h = int(
        np.sum(
            accepted
            & (
                outcomes
                == OUTCOME_H
            )
        )
    )

    total = int(
        accepted.sum()
    )

    net = int(
        b - h
    )

    bh = (
        b + h
    )

    return {
        "accepted": total,

        "acceptance_rate": float(
            total / len(labels)
        ),

        "wrong_to_correct": b,
        "wrong_to_wrong": n,
        "correct_to_wrong": h,

        "net_corrections": net,

        # Standard precision: beneficial among every intervention.
        "beneficial_precision": (
            float(
                b / total
            )
            if total
            else 0.0
        ),

        # Accuracy-relevant precision:
        # neutral W->W transitions do not affect accuracy.
        #
        # > 0.5 is necessary for positive accuracy utility.
        "bh_utility_precision": (
            float(
                b / bh
            )
            if bh
            else 0.0
        ),

        "accuracy": float(
            accuracy_score(
                labels,
                final_pred,
            )
        ),

        "macro_f1": float(
            f1_score(
                labels,
                final_pred,
                labels=list(
                    range(
                        num_classes
                    )
                ),
                average="macro",
                zero_division=0,
            )
        ),
    }


# =============================================================================
# FAST THRESHOLD OPTIMIZATION
# =============================================================================

def choose_threshold(
    *,
    scores,
    outcomes,
):
    """Select threshold using calibration samples ONLY.

    Objective:
        maximize B - H.

    Neutral transitions have zero accuracy utility.

    Conservative tie breaking:
        1. fewer H;
        2. fewer total interventions;
        3. higher threshold.
    """

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    outcomes = np.asarray(
        outcomes,
        dtype=np.int64,
    )

    if scores.ndim != 1:
        raise ValueError(
            "scores must be one-dimensional."
        )

    if outcomes.shape != scores.shape:
        raise ValueError(
            "score/outcome shape mismatch."
        )

    if not np.isfinite(
        scores
    ).all():
        raise RuntimeError(
            "Non-finite decision score."
        )

    order = np.argsort(
        -scores,
        kind="mergesort",
    )

    sorted_score = scores[
        order
    ]

    sorted_outcome = outcomes[
        order
    ]

    is_b = (
        sorted_outcome
        == OUTCOME_B
    ).astype(
        np.int64
    )

    is_n = (
        sorted_outcome
        == OUTCOME_N
    ).astype(
        np.int64
    )

    is_h = (
        sorted_outcome
        == OUTCOME_H
    ).astype(
        np.int64
    )

    cumulative_b = np.cumsum(
        is_b
    )

    cumulative_n = np.cumsum(
        is_n
    )

    cumulative_h = np.cumsum(
        is_h
    )

    # Evaluate only at the end of each tied score group.
    group_end = np.flatnonzero(
        np.r_[
            sorted_score[:-1]
            != sorted_score[1:],
            True,
        ]
    )

    best = {
        "threshold": float("inf"),

        "beneficial": 0,
        "neutral": 0,
        "harmful": 0,

        "accepted": 0,
        "net": 0,

        "_key": (
            0,
            0,
            0,
            float("inf"),
        ),
    }

    for index in group_end:

        b = int(
            cumulative_b[
                index
            ]
        )

        n = int(
            cumulative_n[
                index
            ]
        )

        h = int(
            cumulative_h[
                index
            ]
        )

        total = (
            index + 1
        )

        net = (
            b - h
        )

        if index == (
            len(
                sorted_score
            )
            - 1
        ):
            threshold = float(
                "-inf"
            )
        else:
            threshold = float(
                (
                    sorted_score[
                        index
                    ]
                    + sorted_score[
                        index + 1
                    ]
                )
                / 2.0
            )

        key = (
            net,
            -h,
            -total,
            threshold,
        )

        if key > best[
            "_key"
        ]:

            best = {
                "threshold": (
                    threshold
                ),

                "beneficial": b,
                "neutral": n,
                "harmful": h,

                "accepted": int(
                    total
                ),

                "net": int(
                    net
                ),

                "_key": key,
            }

    result = dict(
        best
    )

    result.pop(
        "_key"
    )

    return result


# =============================================================================
# CROSS-FITTED THRESHOLD EVALUATION
# =============================================================================

def crossfit_once(
    *,
    scores,
    outcomes,
    global_pred,
    challenger,
    labels,
    num_classes,
    seed,
):
    splitter = (
        StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=int(
                seed
            ),
        )
    )

    accepted_oof = np.zeros(
        len(scores),
        dtype=bool,
    )

    fold_reports = []

    dummy = np.zeros(
        len(scores),
        dtype=np.float32,
    )

    for fold_index, (
        calibration_indices,
        heldout_indices,
    ) in enumerate(
        splitter.split(
            dummy,
            outcomes,
        ),
        start=1,
    ):

        threshold_info = (
            choose_threshold(
                scores=(
                    scores[
                        calibration_indices
                    ]
                ),
                outcomes=(
                    outcomes[
                        calibration_indices
                    ]
                ),
            )
        )

        threshold = (
            threshold_info[
                "threshold"
            ]
        )

        accepted = (
            scores[
                heldout_indices
            ]
            > threshold
        )

        accepted_oof[
            heldout_indices
        ] = accepted

        heldout_metrics = (
            intervention_metrics(
                accepted=accepted,

                outcomes=(
                    outcomes[
                        heldout_indices
                    ]
                ),

                global_pred=(
                    global_pred[
                        heldout_indices
                    ]
                ),

                challenger=(
                    challenger[
                        heldout_indices
                    ]
                ),

                labels=(
                    labels[
                        heldout_indices
                    ]
                ),

                num_classes=(
                    num_classes
                ),
            )
        )

        fold_reports.append(
            {
                "fold": int(
                    fold_index
                ),

                "calibration_size": int(
                    len(
                        calibration_indices
                    )
                ),

                "heldout_size": int(
                    len(
                        heldout_indices
                    )
                ),

                "threshold": float(
                    threshold
                ),

                "calibration": (
                    threshold_info
                ),

                "heldout": (
                    heldout_metrics
                ),
            }
        )

    combined = (
        intervention_metrics(
            accepted=accepted_oof,

            outcomes=outcomes,

            global_pred=global_pred,

            challenger=challenger,

            labels=labels,

            num_classes=(
                num_classes
            ),
        )
    )

    return {
        "seed": int(seed),

        "folds": (
            fold_reports
        ),

        "combined": (
            combined
        ),

        "accepted_oof": (
            accepted_oof
        ),
    }


def repeated_crossfit(
    *,
    scores,
    outcomes,
    global_pred,
    challenger,
    labels,
    num_classes,
):
    runs = []

    for repeat in range(
        REPEAT_COUNT
    ):

        seed = (
            PRIMARY_CV_SEED
            + repeat
        )

        result = crossfit_once(
            scores=scores,
            outcomes=outcomes,
            global_pred=global_pred,
            challenger=challenger,
            labels=labels,
            num_classes=num_classes,
            seed=seed,
        )

        runs.append(
            result
        )

    net = np.array(
        [
            run[
                "combined"
            ][
                "net_corrections"
            ]
            for run in runs
        ],
        dtype=np.float64,
    )

    w2c = np.array(
        [
            run[
                "combined"
            ][
                "wrong_to_correct"
            ]
            for run in runs
        ],
        dtype=np.float64,
    )

    c2w = np.array(
        [
            run[
                "combined"
            ][
                "correct_to_wrong"
            ]
            for run in runs
        ],
        dtype=np.float64,
    )

    accept_rate = np.array(
        [
            run[
                "combined"
            ][
                "acceptance_rate"
            ]
            for run in runs
        ],
        dtype=np.float64,
    )

    summary = {
        "repeat_count": int(
            REPEAT_COUNT
        ),

        "net_mean": float(
            net.mean()
        ),

        "net_std": float(
            net.std(
                ddof=1
            )
        ),

        "net_median": float(
            np.median(
                net
            )
        ),

        "net_min": float(
            net.min()
        ),

        "net_max": float(
            net.max()
        ),

        # These are split-sensitivity quantiles,
        # NOT statistical confidence intervals.
        "net_p10": float(
            np.percentile(
                net,
                10
            )
        ),

        "net_p90": float(
            np.percentile(
                net,
                90
            )
        ),

        "w2c_mean": float(
            w2c.mean()
        ),

        "c2w_mean": float(
            c2w.mean()
        ),

        "accept_rate_mean": float(
            accept_rate.mean()
        ),
    }

    return {
        "runs": runs,
        "summary": summary,
    }


# =============================================================================
# BOOTSTRAP OF CANONICAL OOF POLICY
# =============================================================================

def bootstrap_oof_net(
    *,
    accepted,
    outcomes,
):
    """Sampling CI for one already cross-fitted OOF policy.

    Important:
        this captures empirical sample uncertainty.
        Repeated five-fold CV separately captures threshold/fold instability.
    """

    accepted = np.asarray(
        accepted,
        dtype=bool,
    )

    outcomes = np.asarray(
        outcomes,
        dtype=np.int64,
    )

    n = len(
        outcomes
    )

    utility = np.zeros(
        n,
        dtype=np.int64,
    )

    utility[
        accepted
        & (
            outcomes
            == OUTCOME_B
        )
    ] = 1

    utility[
        accepted
        & (
            outcomes
            == OUTCOME_H
        )
    ] = -1

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    nets = np.empty(
        BOOTSTRAP_COUNT,
        dtype=np.float64,
    )

    for index in range(
        BOOTSTRAP_COUNT
    ):

        sampled = rng.integers(
            low=0,
            high=n,
            size=n,
        )

        nets[
            index
        ] = utility[
            sampled
        ].sum()

    lower, upper = (
        np.percentile(
            nets,
            [
                2.5,
                97.5,
            ],
        )
    )

    return {
        "bootstrap_count": int(
            BOOTSTRAP_COUNT
        ),

        "net_mean": float(
            nets.mean()
        ),

        "net_median": float(
            np.median(
                nets
            )
        ),

        "net_ci95": [
            float(
                lower
            ),
            float(
                upper
            ),
        ],

        "gain_pp_ci95": [
            float(
                lower
                / n
                * 100.0
            ),
            float(
                upper
                / n
                * 100.0
            ),
        ],
    }


# =============================================================================
# SCORE-SEPARATION + EXTREME-TAIL GEOMETRY
# =============================================================================

def score_separation(
    *,
    scores,
    outcomes,
):
    beneficial_all = (
        outcomes
        == OUTCOME_B
    ).astype(
        np.int64
    )

    bh_mask = (
        outcomes
        != OUTCOME_N
    )

    beneficial_bh = (
        outcomes[
            bh_mask
        ]
        == OUTCOME_B
    ).astype(
        np.int64
    )

    prevalence_all = float(
        beneficial_all.mean()
    )

    prevalence_bh = float(
        beneficial_bh.mean()
    )

    auc_all = safe_auc(
        beneficial_all,
        scores,
    )

    ap_all = safe_ap(
        beneficial_all,
        scores,
    )

    auc_bh = safe_auc(
        beneficial_bh,
        scores[
            bh_mask
        ],
    )

    ap_bh = safe_ap(
        beneficial_bh,
        scores[
            bh_mask
        ],
    )

    means = {}
    medians = {}

    for label, code in (
        ("B", OUTCOME_B),
        ("N", OUTCOME_N),
        ("H", OUTCOME_H),
    ):

        values = scores[
            outcomes == code
        ]

        means[
            label
        ] = float(
            values.mean()
        )

        medians[
            label
        ] = float(
            np.median(
                values
            )
        )

    return {
        "beneficial_prevalence_all": (
            prevalence_all
        ),

        "beneficial_prevalence_bh": (
            prevalence_bh
        ),

        "auc_b_vs_rest": (
            auc_all
        ),

        "ap_b_vs_rest": (
            ap_all
        ),

        "ap_lift_vs_all_prevalence": (
            float(
                ap_all
                / prevalence_all
            )
            if prevalence_all > 0
            else float("nan")
        ),

        "auc_b_vs_h": (
            auc_bh
        ),

        "ap_b_vs_h": (
            ap_bh
        ),

        "ap_lift_vs_bh_prevalence": (
            float(
                ap_bh
                / prevalence_bh
            )
            if prevalence_bh > 0
            else float("nan")
        ),

        "means": means,
        "medians": medians,
    }


def topk_geometry(
    *,
    scores,
    outcomes,
):
    order = np.argsort(
        -scores,
        kind="mergesort",
    )

    total_b = max(
        1,
        int(
            np.sum(
                outcomes
                == OUTCOME_B
            )
        ),
    )

    rows = []

    for requested_k in (
        TOP_K_VALUES
    ):

        k = min(
            int(
                requested_k
            ),
            len(
                scores
            ),
        )

        selected = order[
            :k
        ]

        selected_outcomes = (
            outcomes[
                selected
            ]
        )

        b = int(
            np.sum(
                selected_outcomes
                == OUTCOME_B
            )
        )

        n = int(
            np.sum(
                selected_outcomes
                == OUTCOME_N
            )
        )

        h = int(
            np.sum(
                selected_outcomes
                == OUTCOME_H
            )
        )

        bh = (
            b + h
        )

        rows.append(
            {
                "k": int(k),

                "beneficial": b,
                "neutral": n,
                "harmful": h,

                "net": int(
                    b - h
                ),

                "beneficial_precision": float(
                    b / k
                ),

                "bh_utility_precision": (
                    float(
                        b / bh
                    )
                    if bh
                    else 0.0
                ),

                "beneficial_recall": float(
                    b / total_b
                ),
            }
        )

    # Also calculate the best optimistic top-k operating point
    # across every possible k. This is descriptive only.
    sorted_outcome = outcomes[
        order
    ]

    cumulative_b = np.cumsum(
        sorted_outcome
        == OUTCOME_B
    )

    cumulative_h = np.cumsum(
        sorted_outcome
        == OUTCOME_H
    )

    cumulative_net = (
        cumulative_b
        - cumulative_h
    )

    best_index = int(
        np.argmax(
            cumulative_net
        )
    )

    best_k = (
        best_index + 1
    )

    return {
        "requested_k": rows,

        "optimistic_best_tail": {
            "k": int(
                best_k
            ),

            "beneficial": int(
                cumulative_b[
                    best_index
                ]
            ),

            "harmful": int(
                cumulative_h[
                    best_index
                ]
            ),

            "net": int(
                cumulative_net[
                    best_index
                ]
            ),
        },
    }


# =============================================================================
# CHECKPOINT INFERENCE
# =============================================================================

def audit_checkpoint(
    *,
    name,
    path,
):
    print()
    print("=" * 120)
    print(name)
    print(path)
    print("=" * 120)

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
    )

    config = checkpoint[
        "config"
    ]

    recipe = (
        get_frozen_training_recipe(
            config[
                "dataset"
            ]
        )
    )

    loaders = (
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

    assert (
        len(
            loaders.evaluation_dataset
        )
        == 1842
    )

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

    format_version = int(
        checkpoint.get(
            "format_version",
            -1,
        )
    )

    architecture = str(
        checkpoint.get(
            "architecture",
            "UNKNOWN",
        )
    )

    # Current source is v2.4 and contains outcome_prior.
    # v2.3 checkpoint does not.
    if format_version == 2:

        if (
            missing
            != [
                "rectifier.outcome_prior"
            ]
            or unexpected
        ):
            raise RuntimeError(
                "Unexpected v2.3 state mismatch: "
                f"missing={missing}, "
                f"unexpected={unexpected}"
            )

        # Uniform prior exactly reconstructs v2.3 probability utility.
        model.rectifier.set_outcome_prior(
            torch.tensor(
                [
                    1.0 / 3.0,
                    1.0 / 3.0,
                    1.0 / 3.0,
                ],
                device=DEVICE,
            )
        )

    else:

        if missing or unexpected:
            raise RuntimeError(
                "Unexpected v2.4 state mismatch: "
                f"missing={missing}, "
                f"unexpected={unexpected}"
            )

    model.eval()

    y_all = []
    z0_all = []

    global_all = []
    challenger_all = []

    region_prob_all = []
    rho_all = []

    challenger_score_all = []
    proposal_gap_all = []

    verifier_logits_all = []
    model_utility_all = []
    model_accept_all = []

    with torch.inference_mode():

        for batch_index, batch in enumerate(
            loaders.evaluation_loader,
            start=1,
        ):

            image = (
                batch
                .views
                .teacher
                .image
                .to(
                    DEVICE,
                    non_blocking=True,
                )
            )

            support = (
                batch
                .views
                .teacher
                .valid_support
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

            rectifier = (
                output.rectifier
            )

            if rectifier is None:
                raise RuntimeError(
                    "Rectifier output missing."
                )

            y_all.append(
                labels.cpu()
            )

            z0_all.append(
                output
                .baseline_logits
                .cpu()
            )

            global_all.append(
                rectifier
                .global_class
                .cpu()
            )

            challenger_all.append(
                rectifier
                .challenger_class
                .cpu()
            )

            region_prob_all.append(
                rectifier
                .regional_probabilities
                .cpu()
            )

            rho_all.append(
                output
                .crrf
                .effective_reliability
                .cpu()
            )

            challenger_score_all.append(
                rectifier
                .challenger_score
                .cpu()
            )

            proposal_gap_all.append(
                rectifier
                .proposal_gap
                .cpu()
            )

            verifier_logits_all.append(
                rectifier
                .verifier_logits
                .cpu()
            )

            model_utility_all.append(
                rectifier
                .predicted_utility
                .cpu()
            )

            model_accept_all.append(
                rectifier
                .accept_mask
                .cpu()
            )

            if (
                batch_index == 1
                or batch_index % 5 == 0
            ):
                print(
                    f"  batch "
                    f"{batch_index}/"
                    f"{len(loaders.evaluation_loader)}"
                )

    y = torch.cat(
        y_all
    ).long()

    z0 = torch.cat(
        z0_all
    ).float()

    global_class = torch.cat(
        global_all
    ).long()

    challenger = torch.cat(
        challenger_all
    ).long()

    region_prob = torch.cat(
        region_prob_all
    ).float()

    rho = torch.cat(
        rho_all
    ).float()

    challenger_score = torch.cat(
        challenger_score_all
    ).float()

    proposal_gap = torch.cat(
        proposal_gap_all
    ).float()

    verifier_logits = torch.cat(
        verifier_logits_all
    ).float()

    model_utility = torch.cat(
        model_utility_all
    ).float()

    model_accept = torch.cat(
        model_accept_all
    ).bool()

    n = int(
        y.shape[0]
    )

    k_classes = int(
        recipe.num_classes
    )

    assert n == 1842


    # =========================================================================
    # OUTCOME SEMANTICS
    # =========================================================================

    global_wrong = (
        global_class
        != y
    )

    beneficial = (
        global_wrong
        & (
            challenger
            == y
        )
    )

    neutral = (
        global_wrong
        & (
            challenger
            != y
        )
    )

    harmful = (
        ~global_wrong
    )

    outcomes = torch.full(
        (n,),
        OUTCOME_N,
        dtype=torch.long,
    )

    outcomes[
        beneficial
    ] = OUTCOME_B

    outcomes[
        harmful
    ] = OUTCOME_H


    regional_prediction = (
        region_prob.argmax(
            dim=-1
        )
    )

    salvage_available = (
        global_wrong
        & (
            regional_prediction
            == y.unsqueeze(1)
        ).any(
            dim=1
        )
    )


    # =========================================================================
    # GLOBAL / CHALLENGER EVIDENCE
    # =========================================================================

    p0 = torch.softmax(
        z0,
        dim=-1,
    )

    p0_global = (
        p0.gather(
            1,
            global_class.unsqueeze(1),
        )
        .squeeze(1)
    )

    p0_challenger = (
        p0.gather(
            1,
            challenger.unsqueeze(1),
        )
        .squeeze(1)
    )

    probability_margin = (
        p0_global
        - p0_challenger
    )

    z_global = (
        z0.gather(
            1,
            global_class.unsqueeze(1),
        )
        .squeeze(1)
    )

    z_challenger = (
        z0.gather(
            1,
            challenger.unsqueeze(1),
        )
        .squeeze(1)
    )

    logit_margin = (
        z_global
        - z_challenger
    )

    p0_entropy = (
        -(
            p0
            * torch.log(
                p0.clamp_min(
                    1e-8
                )
            )
        ).sum(
            dim=1
        )
        / np.log(
            k_classes
        )
    )

    reliable_mass = (
        rho.mean(
            dim=1
        )
    )


    # =========================================================================
    # PREDECLARED SCORES
    # =========================================================================

    verifier_logit_evidence = (
        verifier_logits[
            :,
            OUTCOME_B
        ]
        - verifier_logits[
            :,
            OUTCOME_H
        ]
    )

    raw_verifier_probability = (
        torch.softmax(
            verifier_logits,
            dim=-1,
        )
    )

    verifier_raw_probability_utility = (
        raw_verifier_probability[
            :,
            OUTCOME_B
        ]
        - raw_verifier_probability[
            :,
            OUTCOME_H
        ]
    )

    # S_k* and p0(g)-p0(k*) both live in probability-space.
    proposal_probability_dominance = (
        challenger_score
        - probability_margin
    )

    # Both terms are logit/log-odds-like differences.
    combined_logit_dominance = (
        verifier_logit_evidence
        - logit_margin
    )


    score_tensors = {
        "verifier_logit_evidence":
            verifier_logit_evidence,

        "verifier_raw_probability_utility":
            verifier_raw_probability_utility,

        "proposal_probability_dominance":
            proposal_probability_dominance,

        "combined_logit_dominance":
            combined_logit_dominance,
    }


    # =========================================================================
    # NUMPY CONVERSION
    # =========================================================================

    labels_np = (
        y.numpy()
    )

    global_np = (
        global_class.numpy()
    )

    challenger_np = (
        challenger.numpy()
    )

    outcomes_np = (
        outcomes.numpy()
    )

    model_accept_np = (
        model_accept.numpy()
    )


    baseline_accuracy = float(
        accuracy_score(
            labels_np,
            global_np,
        )
    )

    baseline_macro_f1 = float(
        f1_score(
            labels_np,
            global_np,
            labels=list(
                range(
                    k_classes
                )
            ),
            average="macro",
            zero_division=0,
        )
    )


    # Perfect decision oracle for the FIXED challenger.
    oracle = (
        intervention_metrics(
            accepted=(
                outcomes_np
                == OUTCOME_B
            ),

            outcomes=outcomes_np,

            global_pred=global_np,

            challenger=challenger_np,

            labels=labels_np,

            num_classes=(
                k_classes
            ),
        )
    )


    current_policy = (
        intervention_metrics(
            accepted=(
                model_accept_np
            ),

            outcomes=outcomes_np,

            global_pred=global_np,

            challenger=challenger_np,

            labels=labels_np,

            num_classes=(
                k_classes
            ),
        )
    )


    # =========================================================================
    # SCORE AUDITS
    # =========================================================================

    score_reports = {}

    per_sample_oof = {}

    for score_name, tensor in (
        score_tensors.items()
    ):

        score = (
            tensor
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        separation = (
            score_separation(
                scores=score,
                outcomes=(
                    outcomes_np
                ),
            )
        )

        tail = (
            topk_geometry(
                scores=score,
                outcomes=(
                    outcomes_np
                ),
            )
        )

        repeated = (
            repeated_crossfit(
                scores=score,

                outcomes=(
                    outcomes_np
                ),

                global_pred=(
                    global_np
                ),

                challenger=(
                    challenger_np
                ),

                labels=(
                    labels_np
                ),

                num_classes=(
                    k_classes
                ),
            )
        )

        canonical = (
            repeated[
                "runs"
            ][0]
        )

        bootstrap = (
            bootstrap_oof_net(
                accepted=(
                    canonical[
                        "accepted_oof"
                    ]
                ),

                outcomes=(
                    outcomes_np
                ),
            )
        )

        score_reports[
            score_name
        ] = {
            "separation": (
                separation
            ),

            "tail_geometry": (
                tail
            ),

            "canonical_5fold": {
                "seed": (
                    canonical[
                        "seed"
                    ]
                ),

                "folds": (
                    canonical[
                        "folds"
                    ]
                ),

                "combined": (
                    canonical[
                        "combined"
                    ]
                ),

                "bootstrap": (
                    bootstrap
                ),
            },

            "repeated_5fold": {
                "summary": (
                    repeated[
                        "summary"
                    ]
                )
            },
        }

        per_sample_oof[
            (
                "oof_accept__"
                + score_name
            )
        ] = (
            canonical[
                "accepted_oof"
            ]
        )


    # =========================================================================
    # PER-SAMPLE ARCHIVE
    # =========================================================================

    table = pd.DataFrame(
        {
            "index": np.arange(
                n
            ),

            "label": (
                labels_np
            ),

            "global_class": (
                global_np
            ),

            "challenger_class": (
                challenger_np
            ),

            "outcome": (
                outcomes_np
            ),

            "global_wrong": (
                global_wrong.numpy()
            ),

            "salvage_available": (
                salvage_available.numpy()
            ),

            "challenger_correct": (
                beneficial.numpy()
            ),

            "p0_global": (
                p0_global.numpy()
            ),

            "p0_challenger": (
                p0_challenger.numpy()
            ),

            "global_probability_margin": (
                probability_margin.numpy()
            ),

            "global_logit_margin": (
                logit_margin.numpy()
            ),

            "global_entropy": (
                p0_entropy.numpy()
            ),

            "reliable_mass": (
                reliable_mass.numpy()
            ),

            "challenger_score": (
                challenger_score.numpy()
            ),

            "proposal_gap": (
                proposal_gap.numpy()
            ),

            "verifier_logit_B": (
                verifier_logits[
                    :,
                    OUTCOME_B
                ].numpy()
            ),

            "verifier_logit_N": (
                verifier_logits[
                    :,
                    OUTCOME_N
                ].numpy()
            ),

            "verifier_logit_H": (
                verifier_logits[
                    :,
                    OUTCOME_H
                ].numpy()
            ),

            "verifier_logit_evidence": (
                verifier_logit_evidence.numpy()
            ),

            "verifier_raw_probability_utility": (
                verifier_raw_probability_utility.numpy()
            ),

            "proposal_probability_dominance": (
                proposal_probability_dominance.numpy()
            ),

            "combined_logit_dominance": (
                combined_logit_dominance.numpy()
            ),

            "stored_model_utility": (
                model_utility.numpy()
            ),

            "stored_model_accept": (
                model_accept_np
            ),
        }
    )

    for column, values in (
        per_sample_oof.items()
    ):

        table[
            column
        ] = values

    csv_path = (
        OUT
        / (
            name
            + "_per_sample.csv"
        )
    )

    table.to_csv(
        csv_path,
        index=False,
    )


    # =========================================================================
    # SUMMARY
    # =========================================================================

    report = {
        "name": name,

        "checkpoint": str(
            path
        ),

        "checkpoint_epoch": int(
            checkpoint[
                "epoch"
            ]
            + 1
        ),

        "format_version": (
            format_version
        ),

        "architecture": (
            architecture
        ),

        "sample_count": int(
            n
        ),

        "global": {
            "accuracy": (
                baseline_accuracy
            ),

            "macro_f1": (
                baseline_macro_f1
            ),

            "errors": int(
                global_wrong.sum()
            ),
        },

        "proposal": {
            "beneficial": int(
                beneficial.sum()
            ),

            "neutral": int(
                neutral.sum()
            ),

            "harmful": int(
                harmful.sum()
            ),

            "salvage_available": int(
                salvage_available.sum()
            ),

            "candidate_recall_over_errors": float(
                beneficial.sum().item()
                / max(
                    1,
                    global_wrong.sum().item(),
                )
            ),

            "candidate_recall_within_salvage": float(
                beneficial.sum().item()
                / max(
                    1,
                    salvage_available.sum().item(),
                )
            ),

            "oracle": (
                oracle
            ),
        },

        "current_policy": (
            current_policy
        ),

        "stored_model_mean_utility": float(
            model_utility.mean()
        ),

        "stored_outcome_prior": [
            float(value)
            for value in (
                model
                .rectifier
                .outcome_prior
                .detach()
                .cpu()
                .tolist()
            )
        ],

        "scores": (
            score_reports
        ),

        "per_sample_csv": str(
            csv_path
        ),
    }

    json_path = (
        OUT
        / (
            name
            + "_summary.json"
        )
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


    # =========================================================================
    # HUMAN-READABLE CHECKPOINT REPORT
    # =========================================================================

    print()
    print(
        "Checkpoint epoch :",
        report[
            "checkpoint_epoch"
        ],
    )

    print(
        "Global           : "
        f"{100*baseline_accuracy:.4f}% / "
        f"{100*baseline_macro_f1:.4f}% MF1"
    )

    print(
        "Errors           :",
        int(
            global_wrong.sum()
        ),
    )

    print(
        "Any-region rescue:",
        int(
            salvage_available.sum()
        ),
    )

    print(
        "Candidate hits   :",
        int(
            beneficial.sum()
        ),
    )

    print(
        "B / N / H        : "
        f"{int(beneficial.sum())} / "
        f"{int(neutral.sum())} / "
        f"{int(harmful.sum())}"
    )

    print(
        "Proposal oracle  : "
        f"{100*oracle['accuracy']:.4f}% "
        f"("
        f"{100*(oracle['accuracy']-baseline_accuracy):+.3f} pp"
        f")"
    )

    print(
        "Current policy   : "
        f"accept={current_policy['accepted']} "
        f"W2C={current_policy['wrong_to_correct']} "
        f"C2W={current_policy['correct_to_wrong']} "
        f"net={current_policy['net_corrections']}"
    )

    print()
    print(
        f"{'Score':38s} "
        f"{'AUC B/H':>9s} "
        f"{'AP B/H':>9s} "
        f"{'Lift':>7s} "
        f"{'5F NET':>7s} "
        f"{'RepMed':>7s} "
        f"{'P10':>6s} "
        f"{'P90':>6s} "
        f"{'Boot95%':>15s} "
        f"{'TailNet':>8s}"
    )

    for score_name, values in (
        score_reports.items()
    ):

        sep = values[
            "separation"
        ]

        canonical = values[
            "canonical_5fold"
        ][
            "combined"
        ]

        repeated_summary = values[
            "repeated_5fold"
        ][
            "summary"
        ]

        bootstrap = values[
            "canonical_5fold"
        ][
            "bootstrap"
        ]

        tail_best = values[
            "tail_geometry"
        ][
            "optimistic_best_tail"
        ]

        print(
            f"{score_name:38s} "
            f"{sep['auc_b_vs_h']:9.4f} "
            f"{sep['ap_b_vs_h']:9.4f} "
            f"{sep['ap_lift_vs_bh_prevalence']:7.2f} "
            f"{canonical['net_corrections']:7d} "
            f"{repeated_summary['net_median']:7.1f} "
            f"{repeated_summary['net_p10']:6.1f} "
            f"{repeated_summary['net_p90']:6.1f} "
            f"["
            f"{bootstrap['net_ci95'][0]:.0f},"
            f"{bootstrap['net_ci95'][1]:.0f}"
            f"] "
            f"{tail_best['net']:8d}"
        )

    print()
    print("PRECISION / NET @ K")
    print("-" * 120)

    for score_name, values in (
        score_reports.items()
    ):

        print()
        print(score_name)

        print(
            f"  {'k':>4s} "
            f"{'B':>4s} "
            f"{'N':>4s} "
            f"{'H':>4s} "
            f"{'Net':>5s} "
            f"{'P(B)':>8s} "
            f"{'P(B|B/H)':>10s} "
            f"{'RecallB':>9s}"
        )

        for row in (
            values[
                "tail_geometry"
            ][
                "requested_k"
            ]
        ):

            print(
                f"  {row['k']:4d} "
                f"{row['beneficial']:4d} "
                f"{row['neutral']:4d} "
                f"{row['harmful']:4d} "
                f"{row['net']:5d} "
                f"{row['beneficial_precision']:8.3f} "
                f"{row['bh_utility_precision']:10.3f} "
                f"{row['beneficial_recall']:9.3f}"
            )

    print()
    print(
        "Saved:",
        json_path
    )

    del model
    torch.cuda.empty_cache()

    return report


# =============================================================================
# RUN
# =============================================================================

reports = {}

for checkpoint_name, checkpoint_path in (
    CHECKPOINTS.items()
):

    reports[
        checkpoint_name
    ] = (
        audit_checkpoint(
            name=checkpoint_name,
            path=checkpoint_path,
        )
    )


# =============================================================================
# CROSS-CHECKPOINT SUMMARY
# =============================================================================

score_names = (
    "verifier_logit_evidence",
    "verifier_raw_probability_utility",
    "proposal_probability_dominance",
    "combined_logit_dominance",
)

matrix = {}

for checkpoint_name, report in (
    reports.items()
):

    matrix[
        checkpoint_name
    ] = {}

    for score_name in score_names:

        score = (
            report[
                "scores"
            ][
                score_name
            ]
        )

        matrix[
            checkpoint_name
        ][
            score_name
        ] = {
            "auc_b_vs_h": (
                score[
                    "separation"
                ][
                    "auc_b_vs_h"
                ]
            ),

            "ap_b_vs_h": (
                score[
                    "separation"
                ][
                    "ap_b_vs_h"
                ]
            ),

            "ap_lift_bh": (
                score[
                    "separation"
                ][
                    "ap_lift_vs_bh_prevalence"
                ]
            ),

            "canonical_net": (
                score[
                    "canonical_5fold"
                ][
                    "combined"
                ][
                    "net_corrections"
                ]
            ),

            "repeated_net_median": (
                score[
                    "repeated_5fold"
                ][
                    "summary"
                ][
                    "net_median"
                ]
            ),

            "repeated_net_p10": (
                score[
                    "repeated_5fold"
                ][
                    "summary"
                ][
                    "net_p10"
                ]
            ),

            "repeated_net_p90": (
                score[
                    "repeated_5fold"
                ][
                    "summary"
                ][
                    "net_p90"
                ]
            ),

            "bootstrap_net_ci95": (
                score[
                    "canonical_5fold"
                ][
                    "bootstrap"
                ][
                    "net_ci95"
                ]
            ),

            "optimistic_tail_net": (
                score[
                    "tail_geometry"
                ][
                    "optimistic_best_tail"
                ][
                    "net"
                ]
            ),
        }


# =============================================================================
# TEMPORAL / DEGENERATION DIAGNOSTICS
# =============================================================================

temporal = {}

for version in (
    "v23",
    "v24",
):

    early_name = (
        version
        + "_best_macro_f1"
    )

    middle_name = (
        version
        + "_best_accuracy"
    )

    late_name = (
        version
        + "_last"
    )

    temporal[
        version
    ] = {}

    for score_name in (
        "verifier_logit_evidence",
        "verifier_raw_probability_utility",
    ):

        early = (
            matrix[
                early_name
            ][
                score_name
            ]
        )

        middle = (
            matrix[
                middle_name
            ][
                score_name
            ]
        )

        late = (
            matrix[
                late_name
            ][
                score_name
            ]
        )

        temporal[
            version
        ][
            score_name
        ] = {
            "best_macro_f1_auc": (
                early[
                    "auc_b_vs_h"
                ]
            ),

            "best_accuracy_auc": (
                middle[
                    "auc_b_vs_h"
                ]
            ),

            "last_auc": (
                late[
                    "auc_b_vs_h"
                ]
            ),

            "best_macro_f1_ap": (
                early[
                    "ap_b_vs_h"
                ]
            ),

            "best_accuracy_ap": (
                middle[
                    "ap_b_vs_h"
                ]
            ),

            "last_ap": (
                late[
                    "ap_b_vs_h"
                ]
            ),

            "auc_drop_best_to_last": float(
                max(
                    early[
                        "auc_b_vs_h"
                    ],
                    middle[
                        "auc_b_vs_h"
                    ],
                )
                - late[
                    "auc_b_vs_h"
                ]
            ),

            "ap_drop_best_to_last": float(
                max(
                    early[
                        "ap_b_vs_h"
                    ],
                    middle[
                        "ap_b_vs_h"
                    ],
                )
                - late[
                    "ap_b_vs_h"
                ]
            ),
        }


# =============================================================================
# SAVE FINAL REPORT
# =============================================================================

summary = {
    "official_test_used": False,

    "sample_count": 1842,

    "primary_cv": {
        "folds": int(
            N_SPLITS
        ),

        "seed": int(
            PRIMARY_CV_SEED
        ),
    },

    "repeated_cv": {
        "repeat_count": int(
            REPEAT_COUNT
        ),

        "folds_per_repeat": int(
            N_SPLITS
        ),
    },

    "bootstrap_count": int(
        BOOTSTRAP_COUNT
    ),

    "top_k_values": list(
        TOP_K_VALUES
    ),

    "matrix": matrix,

    "temporal_degradation": (
        temporal
    ),

    "methodological_note": (
        "Cross-fitting protects threshold evaluation from "
        "same-sample threshold selection. The RAF internal-validation "
        "set remains a development set because checkpoints were themselves "
        "selected on it. Repeated CV measures split sensitivity; bootstrap "
        "measures empirical uncertainty of the canonical OOF policy."
    ),
}


summary_path = (
    OUT
    / "decision_direction_audit_v2_summary.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
        sort_keys=True,
    ),
    encoding="utf-8",
)


print()
print()
print("=" * 120)
print("FINAL DIRECTION MATRIX")
print("=" * 120)

for checkpoint_name in (
    CHECKPOINTS
):

    report = (
        reports[
            checkpoint_name
        ]
    )

    print()
    print(
        f"{checkpoint_name} "
        f"(epoch "
        f"{report['checkpoint_epoch']})"
    )

    print(
        f"  Global: "
        f"{100*report['global']['accuracy']:.4f}% / "
        f"{100*report['global']['macro_f1']:.4f}% MF1"
    )

    print(
        f"  B/N/H: "
        f"{report['proposal']['beneficial']} / "
        f"{report['proposal']['neutral']} / "
        f"{report['proposal']['harmful']}"
    )

    print(
        f"  Proposal oracle: "
        f"{100*report['proposal']['oracle']['accuracy']:.4f}%"
    )

    for score_name in (
        score_names
    ):

        row = (
            matrix[
                checkpoint_name
            ][
                score_name
            ]
        )

        print(
            f"  {score_name:38s} "
            f"AUC={row['auc_b_vs_h']:.4f} "
            f"AP={row['ap_b_vs_h']:.4f} "
            f"lift={row['ap_lift_bh']:.2f}x "
            f"5Fnet={row['canonical_net']:+d} "
            f"RepMed={row['repeated_net_median']:+.1f} "
            f"P10/P90="
            f"{row['repeated_net_p10']:+.1f}/"
            f"{row['repeated_net_p90']:+.1f} "
            f"Boot95="
            f"{row['bootstrap_net_ci95']} "
            f"TailNet={row['optimistic_tail_net']:+d}"
        )


print()
print("=" * 120)
print("TEMPORAL VERIFIER DEGENERATION")
print("=" * 120)

for version, values in (
    temporal.items()
):

    print()
    print(version)

    for score_name, row in (
        values.items()
    ):

        print(
            f"  {score_name:38s} "
            f"AUC MF1/ACC/LAST="
            f"{row['best_macro_f1_auc']:.4f}/"
            f"{row['best_accuracy_auc']:.4f}/"
            f"{row['last_auc']:.4f} "
            f"drop={row['auc_drop_best_to_last']:+.4f} | "
            f"AP MF1/ACC/LAST="
            f"{row['best_macro_f1_ap']:.4f}/"
            f"{row['best_accuracy_ap']:.4f}/"
            f"{row['last_ap']:.4f} "
            f"drop={row['ap_drop_best_to_last']:+.4f}"
        )


print()
print("=" * 120)
print("DECISION INTERPRETATION GUIDE")
print("=" * 120)

print(
    """
We will NOT auto-select architecture from one scalar.

Primary questions:

1. Is there extreme-tail utility?
   - optimistic TailNet >= +19 means the ranking geometry contains
     enough concentrated evidence for a +1 pp mechanism in principle.

2. Does threshold selection generalize?
   - canonical 5-fold net;
   - median / P10 / P90 over 20 repeated 5-fold partitions.

3. Is the result statistically fragile?
   - inspect canonical OOF bootstrap 95% interval.

4. Did verifier ranking deteriorate with training?
   - strong best-checkpoint AUC/AP followed by a substantial late
     decline means SAME-STREAM TRAINING DEGENERATION, not necessarily
     an invalid selective-inference hypothesis.

5. If verifier scores are weak but proposal/global dominance works,
   use a minimal out-of-sample selective rule.

6. If ALL inference scores have poor tail utility and poor OOF net,
   stop inference-time acceptance and evaluate training-time
   regional knowledge transfer instead.

Approximate RAF internal-validation accuracy conversion:

    +5 net  = +0.271 pp
    +10 net = +0.543 pp
    +19 net = +1.031 pp
    +28 net = +1.520 pp
"""
)

print(
    "Saved:",
    summary_path
)

print("=" * 120)
print(
    "DECISION DIRECTION AUDIT V2: PASS"
)
print("=" * 120)
