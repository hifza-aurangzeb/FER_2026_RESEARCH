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


# ============================================================================
# CONFIGURATION
# ============================================================================

ROOT = Path(
    "/home/hifza/RRL_FER"
)

OUT = (
    ROOT
    / "audits/architecture_v11/"
      "decision_direction_audit_s42"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device(
    "cuda:0"
)

CROSSFIT_SEED = 20260809


CHECKPOINTS = {
    "v23_best_accuracy": (
        ROOT
        / "audits/architecture_v11/"
          "v23_effectiveness_seed42/"
          "rrlp_v23_s42_e200/"
          "checkpoints/best_accuracy.pth"
    ),

    "v23_best_macro_f1": (
        ROOT
        / "audits/architecture_v11/"
          "v23_effectiveness_seed42/"
          "rrlp_v23_s42_e200/"
          "checkpoints/best_macro_f1.pth"
    ),

    "v24_best_accuracy": (
        ROOT
        / "audits/architecture_v11/"
          "v24_effectiveness_seed42/"
          "rrlp_v24_s42_e200/"
          "checkpoints/best_accuracy.pth"
    ),

    "v24_best_macro_f1": (
        ROOT
        / "audits/architecture_v11/"
          "v24_effectiveness_seed42/"
          "rrlp_v24_s42_e200/"
          "checkpoints/best_macro_f1.pth"
    ),

    # Negative-control snapshot showing the late v2.4 collapse.
    "v24_last": (
        ROOT
        / "audits/architecture_v11/"
          "v24_effectiveness_seed42/"
          "rrlp_v24_s42_e200/"
          "checkpoints/last_checkpoint.pth"
    ),
}


OUTCOME_B = 0
OUTCOME_N = 1
OUTCOME_H = 2


# ============================================================================
# HELPERS
# ============================================================================

def safe_auc(
    y,
    score,
):
    y = np.asarray(y)

    if np.unique(y).size < 2:
        return float("nan")

    return float(
        roc_auc_score(
            y,
            score,
        )
    )


def safe_ap(
    y,
    score,
):
    y = np.asarray(y)

    if np.unique(y).size < 2:
        return float("nan")

    return float(
        average_precision_score(
            y,
            score,
        )
    )


def intervention_metrics(
    *,
    accepted,
    outcome,
    global_pred,
    challenger,
    labels,
    num_classes,
):
    accepted = np.asarray(
        accepted,
        dtype=bool,
    )

    outcome = np.asarray(
        outcome
    )

    final_pred = (
        global_pred.copy()
    )

    final_pred[
        accepted
    ] = challenger[
        accepted
    ]

    w2c = int(
        np.sum(
            accepted
            & (
                outcome
                == OUTCOME_B
            )
        )
    )

    w2w = int(
        np.sum(
            accepted
            & (
                outcome
                == OUTCOME_N
            )
        )
    )

    c2w = int(
        np.sum(
            accepted
            & (
                outcome
                == OUTCOME_H
            )
        )
    )

    net = (
        w2c
        - c2w
    )

    count = int(
        accepted.sum()
    )

    return {
        "accepted": count,

        "acceptance_rate": float(
            count
            / len(labels)
        ),

        "wrong_to_correct": w2c,
        "correct_to_wrong": c2w,
        "wrong_to_wrong": w2w,

        "net_corrections": int(
            net
        ),

        "beneficial_precision_among_accepted": (
            float(
                w2c / count
            )
            if count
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


def choose_threshold(
    *,
    scores,
    outcomes,
):
    """Choose threshold using calibration data only.

    Objective:
        maximize W->C - C->W.

    Tie breaking:
        1. fewer harmful accepts;
        2. fewer total accepts;
        3. higher threshold / more conservative rule.

    Neutral W->W interventions have zero accuracy utility.
    """

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    outcomes = np.asarray(
        outcomes,
        dtype=np.int64,
    )

    if not np.isfinite(
        scores
    ).all():
        raise RuntimeError(
            "Non-finite score encountered."
        )

    unique = np.unique(
        scores
    )

    candidates = [
        float("inf")
    ]

    if unique.size >= 2:
        mids = (
            unique[:-1]
            + unique[1:]
        ) / 2.0

        candidates.extend(
            mids.tolist()
        )

    if unique.size >= 1:
        candidates.append(
            float("-inf")
        )

    best = None

    for threshold in candidates:

        accepted = (
            scores
            > threshold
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

        h = int(
            np.sum(
                accepted
                & (
                    outcomes
                    == OUTCOME_H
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

        total = int(
            accepted.sum()
        )

        net = (
            b - h
        )

        # Maximize this tuple.
        key = (
            net,
            -h,
            -total,
            threshold,
        )

        row = {
            "threshold": float(
                threshold
            ),

            "beneficial": b,
            "harmful": h,
            "neutral": n,

            "accepted": total,
            "net": int(
                net
            ),

            "_key": key,
        }

        if (
            best is None
            or row["_key"]
            > best["_key"]
        ):
            best = row

    result = dict(
        best
    )

    del result[
        "_key"
    ]

    return result


def crossfit_threshold(
    *,
    scores,
    outcomes,
    global_pred,
    challenger,
    labels,
    num_classes,
):
    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    outcomes = np.asarray(
        outcomes,
        dtype=np.int64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    splitter = (
        StratifiedKFold(
            n_splits=2,
            shuffle=True,
            random_state=(
                CROSSFIT_SEED
            ),
        )
    )

    accepted_oof = np.zeros(
        len(scores),
        dtype=bool,
    )

    fold_reports = []

    dummy = np.zeros(
        len(scores)
    )

    for fold, (
        calibration_indices,
        heldout_indices,
    ) in enumerate(
        splitter.split(
            dummy,
            outcomes,
        ),
        start=1,
    ):

        threshold_report = (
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
            threshold_report[
                "threshold"
            ]
        )

        heldout_accept = (
            scores[
                heldout_indices
            ]
            > threshold
        )

        accepted_oof[
            heldout_indices
        ] = heldout_accept

        heldout_metrics = (
            intervention_metrics(
                accepted=(
                    heldout_accept
                ),
                outcome=(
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
                "fold": fold,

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

                "selected_threshold": (
                    threshold
                ),

                "calibration_objective": (
                    threshold_report
                ),

                "heldout": (
                    heldout_metrics
                ),
            }
        )

    combined = (
        intervention_metrics(
            accepted=accepted_oof,
            outcome=outcomes,
            global_pred=global_pred,
            challenger=challenger,
            labels=labels,
            num_classes=num_classes,
        )
    )

    return {
        "folds": fold_reports,
        "combined": combined,
        "accepted_oof": (
            accepted_oof
        ),
    }


def score_separation(
    *,
    scores,
    outcomes,
):
    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    outcomes = np.asarray(
        outcomes,
        dtype=np.int64,
    )

    bh = (
        outcomes
        != OUTCOME_N
    )

    y_bh = (
        outcomes[
            bh
        ]
        == OUTCOME_B
    ).astype(
        np.int64
    )

    y_all = (
        outcomes
        == OUTCOME_B
    ).astype(
        np.int64
    )

    result = {
        "auc_b_vs_h": safe_auc(
            y_bh,
            scores[
                bh
            ],
        ),

        "ap_b_vs_h": safe_ap(
            y_bh,
            scores[
                bh
            ],
        ),

        "auc_b_vs_rest": safe_auc(
            y_all,
            scores,
        ),

        "ap_b_vs_rest": safe_ap(
            y_all,
            scores,
        ),

        "means": {},
        "medians": {},
    }

    for name, code in (
        ("B", OUTCOME_B),
        ("N", OUTCOME_N),
        ("H", OUTCOME_H),
    ):
        values = scores[
            outcomes == code
        ]

        result[
            "means"
        ][name] = float(
            values.mean()
        )

        result[
            "medians"
        ][name] = float(
            np.median(
                values
            )
        )

    return result


# ============================================================================
# CHECKPOINT AUDIT
# ============================================================================

def audit_checkpoint(
    name: str,
    path: Path,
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
            config["dataset"]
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

    # v2.3 has no outcome_prior buffer.
    if format_version == 2:

        allowed_missing = [
            "rectifier.outcome_prior"
        ]

        if (
            missing
            != allowed_missing
            or unexpected
        ):
            raise RuntimeError(
                "Unexpected v2.3 state mismatch. "
                f"missing={missing}, "
                f"unexpected={unexpected}"
            )

        model.rectifier.set_outcome_prior(
            torch.full(
                (3,),
                1.0 / 3.0,
                device=DEVICE,
            )
        )

    else:

        if missing or unexpected:
            raise RuntimeError(
                "Unexpected checkpoint state mismatch. "
                f"missing={missing}, "
                f"unexpected={unexpected}"
            )

    model.eval()

    ys = []
    z0s = []

    global_classes = []
    challengers = []

    regional_probabilities = []
    reliabilities = []

    class_scores = []
    challenger_scores = []
    proposal_gaps = []

    verifier_logits = []
    current_utilities = []
    current_accepts = []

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

                face_support=(
                    support
                ),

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
                    "Rectifier output is absent."
                )

            ys.append(
                labels.cpu()
            )

            z0s.append(
                output
                .baseline_logits
                .cpu()
            )

            global_classes.append(
                rectifier
                .global_class
                .cpu()
            )

            challengers.append(
                rectifier
                .challenger_class
                .cpu()
            )

            regional_probabilities.append(
                rectifier
                .regional_probabilities
                .cpu()
            )

            reliabilities.append(
                output
                .crrf
                .effective_reliability
                .cpu()
            )

            class_scores.append(
                rectifier
                .class_scores
                .cpu()
            )

            challenger_scores.append(
                rectifier
                .challenger_score
                .cpu()
            )

            proposal_gaps.append(
                rectifier
                .proposal_gap
                .cpu()
            )

            verifier_logits.append(
                rectifier
                .verifier_logits
                .cpu()
            )

            current_utilities.append(
                rectifier
                .predicted_utility
                .cpu()
            )

            current_accepts.append(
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
        ys
    ).long()

    z0 = torch.cat(
        z0s
    ).float()

    global_class = torch.cat(
        global_classes
    ).long()

    challenger = torch.cat(
        challengers
    ).long()

    pr = torch.cat(
        regional_probabilities
    ).float()

    rho = torch.cat(
        reliabilities
    ).float()

    scores_all = torch.cat(
        class_scores
    ).float()

    challenger_score = torch.cat(
        challenger_scores
    ).float()

    proposal_gap = torch.cat(
        proposal_gaps
    ).float()

    vlogits = torch.cat(
        verifier_logits
    ).float()

    current_utility = torch.cat(
        current_utilities
    ).float()

    current_accept = torch.cat(
        current_accepts
    ).bool()


    N = int(
        y.shape[0]
    )

    K = int(
        recipe.num_classes
    )

    assert N == 1842


    # ========================================================================
    # Global and proposal outcomes
    # ========================================================================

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

    outcome = torch.full(
        (N,),
        OUTCOME_N,
        dtype=torch.long,
    )

    outcome[
        beneficial
    ] = OUTCOME_B

    outcome[
        harmful
    ] = OUTCOME_H


    regional_pred = (
        pr.argmax(
            dim=-1
        )
    )

    any_region_correct = (
        regional_pred
        == y.unsqueeze(1)
    ).any(
        dim=1
    )

    salvage_available = (
        global_wrong
        & any_region_correct
    )


    # ========================================================================
    # Global probability / confidence evidence
    # ========================================================================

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

    global_probability_margin = (
        p0_global
        - p0_challenger
    )

    z0_global = (
        z0.gather(
            1,
            global_class.unsqueeze(1),
        )
        .squeeze(1)
    )

    z0_challenger = (
        z0.gather(
            1,
            challenger.unsqueeze(1),
        )
        .squeeze(1)
    )

    global_logit_margin = (
        z0_global
        - z0_challenger
    )

    entropy = (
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
            K
        )
    )

    reliable_mass = (
        rho.mean(
            dim=1
        )
    )


    # ========================================================================
    # Predeclared decision scores
    # ========================================================================

    verifier_logit_evidence = (
        vlogits[
            :,
            OUTCOME_B
        ]
        - vlogits[
            :,
            OUTCOME_H
        ]
    )

    raw_verifier_probabilities = (
        torch.softmax(
            vlogits,
            dim=-1,
        )
    )

    verifier_raw_probability_utility = (
        raw_verifier_probabilities[
            :,
            OUTCOME_B
        ]
        - raw_verifier_probabilities[
            :,
            OUTCOME_H
        ]
    )

    proposal_probability_dominance = (
        challenger_score
        - global_probability_margin
    )

    combined_logit_dominance = (
        verifier_logit_evidence
        - global_logit_margin
    )


    predeclared_scores = {
        "verifier_logit_evidence":
            verifier_logit_evidence,

        "verifier_raw_probability_utility":
            verifier_raw_probability_utility,

        "proposal_probability_dominance":
            proposal_probability_dominance,

        "combined_logit_dominance":
            combined_logit_dominance,
    }


    # ========================================================================
    # Convert once for sklearn / tabulation
    # ========================================================================

    y_np = y.numpy()

    global_np = (
        global_class.numpy()
    )

    challenger_np = (
        challenger.numpy()
    )

    outcome_np = (
        outcome.numpy()
    )

    current_accept_np = (
        current_accept.numpy()
    )


    baseline_accuracy = float(
        accuracy_score(
            y_np,
            global_np,
        )
    )

    baseline_macro_f1 = float(
        f1_score(
            y_np,
            global_np,
            labels=list(
                range(K)
            ),
            average="macro",
            zero_division=0,
        )
    )


    # Perfect accept/reject oracle for THIS fixed challenger.
    oracle_accept = (
        outcome_np
        == OUTCOME_B
    )

    oracle = (
        intervention_metrics(
            accepted=oracle_accept,

            outcome=outcome_np,

            global_pred=global_np,

            challenger=challenger_np,

            labels=y_np,

            num_classes=K,
        )
    )


    current_policy = (
        intervention_metrics(
            accepted=(
                current_accept_np
            ),

            outcome=outcome_np,

            global_pred=global_np,

            challenger=challenger_np,

            labels=y_np,

            num_classes=K,
        )
    )


    # ========================================================================
    # Score audits
    # ========================================================================

    score_results = {}

    accepted_columns = {}

    for score_name, score_tensor in (
        predeclared_scores.items()
    ):

        score = (
            score_tensor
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
                outcomes=outcome_np,
            )
        )

        optimistic_threshold = (
            choose_threshold(
                scores=score,
                outcomes=outcome_np,
            )
        )

        optimistic_accept = (
            score
            > optimistic_threshold[
                "threshold"
            ]
        )

        optimistic_metrics = (
            intervention_metrics(
                accepted=(
                    optimistic_accept
                ),

                outcome=outcome_np,

                global_pred=global_np,

                challenger=challenger_np,

                labels=y_np,

                num_classes=K,
            )
        )

        crossfit = (
            crossfit_threshold(
                scores=score,

                outcomes=outcome_np,

                global_pred=global_np,

                challenger=challenger_np,

                labels=y_np,

                num_classes=K,
            )
        )

        accepted_columns[
            f"oof_accept__{score_name}"
        ] = (
            crossfit[
                "accepted_oof"
            ]
        )

        score_results[
            score_name
        ] = {
            "separation": (
                separation
            ),

            # Optimistic descriptive upper bound for one scalar threshold.
            "same_sample_best_threshold": {
                "threshold_selection": (
                    optimistic_threshold
                ),

                "metrics": (
                    optimistic_metrics
                ),
            },

            # Primary diagnostic.
            "crossfit": {
                "folds": (
                    crossfit[
                        "folds"
                    ]
                ),

                "combined": (
                    crossfit[
                        "combined"
                    ]
                ),
            },
        }


    # ========================================================================
    # Per-image audit file
    # ========================================================================

    table = pd.DataFrame(
        {
            "index": np.arange(
                N
            ),

            "label": y_np,

            "global_class": (
                global_np
            ),

            "challenger_class": (
                challenger_np
            ),

            "outcome": (
                outcome_np
            ),

            "global_wrong": (
                global_wrong.numpy()
            ),

            "any_region_correct": (
                any_region_correct.numpy()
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
                global_probability_margin.numpy()
            ),

            "global_logit_margin": (
                global_logit_margin.numpy()
            ),

            "global_entropy": (
                entropy.numpy()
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
                vlogits[
                    :,
                    OUTCOME_B
                ].numpy()
            ),

            "verifier_logit_N": (
                vlogits[
                    :,
                    OUTCOME_N
                ].numpy()
            ),

            "verifier_logit_H": (
                vlogits[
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

            "model_current_utility": (
                current_utility.numpy()
            ),

            "model_current_accept": (
                current_accept_np
            ),
        }
    )

    for column, values in (
        accepted_columns.items()
    ):
        table[
            column
        ] = values


    csv_path = (
        OUT
        / f"{name}_per_sample.csv"
    )

    table.to_csv(
        csv_path,
        index=False,
    )


    # ========================================================================
    # Summary
    # ========================================================================

    report = {
        "name": name,

        "checkpoint": str(
            path
        ),

        "format_version": (
            format_version
        ),

        "architecture": (
            architecture
        ),

        "checkpoint_epoch": int(
            checkpoint[
                "epoch"
            ]
            + 1
        ),

        "sample_count": N,

        "num_classes": K,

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

            "any_region_salvage_available": int(
                salvage_available.sum()
            ),

            "candidate_recall_over_global_errors": float(
                beneficial.sum().item()
                / max(
                    1,
                    global_wrong.sum().item(),
                )
            ),

            "candidate_recall_within_available_salvage": float(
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

        "current_model_policy": (
            current_policy
        ),

        "current_model_mean_utility": float(
            current_utility.mean()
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
            score_results
        ),

        "per_sample_csv": str(
            csv_path
        ),
    }


    json_path = (
        OUT
        / f"{name}_summary.json"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


    # ========================================================================
    # Human-readable output
    # ========================================================================

    print()
    print(
        f"Checkpoint epoch : "
        f"{report['checkpoint_epoch']}"
    )

    print(
        f"Global           : "
        f"{100*baseline_accuracy:.4f}% / "
        f"{100*baseline_macro_f1:.4f}% MF1"
    )

    print(
        f"Errors           : "
        f"{int(global_wrong.sum())}"
    )

    print(
        f"Any-region rescue: "
        f"{int(salvage_available.sum())}"
    )

    print(
        f"Candidate hits   : "
        f"{int(beneficial.sum())}"
    )

    print(
        f"Proposal oracle  : "
        f"{100*oracle['accuracy']:.4f}% "
        f"({100*(oracle['accuracy']-baseline_accuracy):+.3f} pp)"
    )

    print(
        f"Current policy   : "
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
        f"{'OOF Acc%':>10s} "
        f"{'W2C':>5s} "
        f"{'C2W':>5s} "
        f"{'W2W':>5s} "
        f"{'NET':>5s} "
        f"{'Accept%':>8s}"
    )

    for score_name, values in (
        score_results.items()
    ):

        sep = values[
            "separation"
        ]

        cf = values[
            "crossfit"
        ][
            "combined"
        ]

        print(
            f"{score_name:38s} "
            f"{sep['auc_b_vs_h']:9.4f} "
            f"{sep['ap_b_vs_h']:9.4f} "
            f"{100*cf['accuracy']:10.4f} "
            f"{cf['wrong_to_correct']:5d} "
            f"{cf['correct_to_wrong']:5d} "
            f"{cf['wrong_to_wrong']:5d} "
            f"{cf['net_corrections']:5d} "
            f"{100*cf['acceptance_rate']:8.3f}"
        )

        print(
            "  fold thresholds:",
            [
                fold[
                    "selected_threshold"
                ]
                for fold in values[
                    "crossfit"
                ][
                    "folds"
                ]
            ],
        )

    print()
    print(
        "Saved:",
        json_path
    )

    del model

    torch.cuda.empty_cache()

    return report


# ============================================================================
# RUN ALL CHECKPOINTS
# ============================================================================

all_reports = {}

for name, path in (
    CHECKPOINTS.items()
):
    all_reports[
        name
    ] = (
        audit_checkpoint(
            name,
            path,
        )
    )


# ============================================================================
# DIRECTION SUMMARY
# ============================================================================

eligible = [
    "v23_best_accuracy",
    "v23_best_macro_f1",
    "v24_best_accuracy",
    "v24_best_macro_f1",
]

score_names = [
    "verifier_logit_evidence",
    "verifier_raw_probability_utility",
    "proposal_probability_dominance",
    "combined_logit_dominance",
]


matrix = {}

for checkpoint_name in eligible:

    matrix[
        checkpoint_name
    ] = {}

    for score_name in score_names:

        row = (
            all_reports[
                checkpoint_name
            ][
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
                row[
                    "separation"
                ][
                    "auc_b_vs_h"
                ]
            ),

            "ap_b_vs_h": (
                row[
                    "separation"
                ][
                    "ap_b_vs_h"
                ]
            ),

            "crossfit_net": (
                row[
                    "crossfit"
                ][
                    "combined"
                ][
                    "net_corrections"
                ]
            ),

            "crossfit_gain_pp": (
                100.0
                * (
                    row[
                        "crossfit"
                    ][
                        "combined"
                    ][
                        "accuracy"
                    ]
                    - all_reports[
                        checkpoint_name
                    ][
                        "global"
                    ][
                        "accuracy"
                    ]
                )
            ),
        }


best_verifier_net = max(
    matrix[
        checkpoint_name
    ][
        score_name
    ][
        "crossfit_net"
    ]

    for checkpoint_name
    in eligible

    for score_name
    in (
        "verifier_logit_evidence",
        "verifier_raw_probability_utility",
    )
)


best_any_net = max(
    matrix[
        checkpoint_name
    ][
        score_name
    ][
        "crossfit_net"
    ]

    for checkpoint_name
    in eligible

    for score_name
    in score_names
)


if best_verifier_net >= 19:

    recommendation = (
        "OPTION_A_EXISTING_VERIFIER_CALIBRATION"
    )

    explanation = (
        "Existing verifier ranking supports >=1 pp "
        "cross-fitted net correction. Preserve the "
        "rectification architecture and move to "
        "out-of-sample selective calibration."
    )

elif best_any_net >= 19:

    recommendation = (
        "OPTION_A2_SIMPLE_SELECTIVE_DOMINANCE"
    )

    explanation = (
        "A predeclared inference score supports >=1 pp, "
        "but the verifier itself is not the whole answer. "
        "Develop a minimal out-of-sample selective rule."
    )

elif best_any_net >= 10:

    recommendation = (
        "OPTION_B_OUT_OF_SAMPLE_VERIFIER"
    )

    explanation = (
        "Selective inference has useful but insufficient "
        "signal. The next experiment should train the "
        "verifier on out-of-sample-like errors rather than "
        "the memorized optimization stream."
    )

elif best_any_net <= 5:

    recommendation = (
        "OPTION_C_TRAINING_TIME_REGIONAL_DISTILLATION"
    )

    explanation = (
        "Inference-time selection is too weak. Preserve "
        "CRRF/proposal evidence but transfer it into the "
        "global classifier during training."
    )

else:

    recommendation = (
        "OPTION_B_WEAK_SELECTIVE_SIGNAL"
    )

    explanation = (
        "Selective inference is weak/ambiguous. Do not "
        "run another 200-epoch online verifier. Prefer a "
        "small out-of-sample pilot or move to training-time "
        "regional distillation."
    )


final_summary = {
    "crossfit_seed": (
        CROSSFIT_SEED
    ),

    "official_test_used": False,

    "eligible_checkpoints": (
        eligible
    ),

    "predeclared_scores": (
        score_names
    ),

    "matrix": (
        matrix
    ),

    "best_verifier_crossfit_net": int(
        best_verifier_net
    ),

    "best_any_crossfit_net": int(
        best_any_net
    ),

    "recommendation": (
        recommendation
    ),

    "explanation": (
        explanation
    ),
}


summary_path = (
    OUT
    / "decision_direction_summary.json"
)

summary_path.write_text(
    json.dumps(
        final_summary,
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

for checkpoint_name in eligible:

    print()
    print(
        checkpoint_name
    )

    for score_name in score_names:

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
            f"net={row['crossfit_net']:+3d} "
            f"gain={row['crossfit_gain_pp']:+.3f}pp"
        )


print()
print("-" * 120)

print(
    "BEST VERIFIER OOF NET:",
    best_verifier_net,
)

print(
    "BEST ANY-SCORE OOF NET:",
    best_any_net,
)

print()
print(
    "RECOMMENDATION:",
    recommendation,
)

print(
    explanation
)

print()
print(
    "Saved:",
    summary_path
)

print("=" * 120)
print(
    "CROSS-FITTED DECISION DIRECTION AUDIT: PASS"
)
print("=" * 120)
