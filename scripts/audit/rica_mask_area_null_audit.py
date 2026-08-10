from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scipy.stats import rankdata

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
# LOCKED CONFIGURATION
# =============================================================================

ROOT = Path(
    "/home/hifza/RRL_FER"
)

OUT = (
    ROOT
    / "audits/architecture_v11/"
      "reliability_intervention_causality_s42"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CKPT = (
    ROOT
    / "audits/architecture_v11/"
      "v23_effectiveness_seed42/"
      "rrlp_v23_s42_e200/"
      "checkpoints/best_accuracy.pth"
)

EXPECTED_CKPT_SHA256 = (
    "f8cc32b90a4881eea7243a440b241c8d"
    "0b09011d5f8f84bcf7bfb8d92d91f838"
)

DEVICE = torch.device(
    "cuda:0"
)

NUM_CLASSES = 7
NUM_REGIONS = 6

EXPECTED_EPOCH = 82
EXPECTED_N = 1842
EXPECTED_CLEAN_CORRECT = 1670

BOOTSTRAPS = 10_000
PERMUTATIONS = 5_000

BOOTSTRAP_SEED = 20260809
PERMUTATION_SEED = 20260809

EPS = 1e-12


# =============================================================================
# BASIC UTILITIES
# =============================================================================

def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:
        for chunk in iter(
            lambda: handle.read(
                1 << 20
            ),
            b"",
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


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


def bootstrap_mean(
    values,
    *,
    seed_offset=0,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = values[
        np.isfinite(values)
    ]

    if values.size == 0:
        raise RuntimeError(
            "No finite values for bootstrap."
        )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
        + int(seed_offset)
    )

    n = int(
        values.size
    )

    means = np.empty(
        BOOTSTRAPS,
        dtype=np.float64,
    )

    for b in range(
        BOOTSTRAPS
    ):
        index = rng.integers(
            0,
            n,
            size=n,
        )

        means[b] = float(
            values[
                index
            ].mean()
        )

    return {
        "n": n,

        "mean": float(
            values.mean()
        ),

        "median": float(
            np.median(
                values
            )
        ),

        "positive_fraction": float(
            (
                values > 0
            ).mean()
        ),

        "ci95": percentile_ci(
            means
        ),

        "replicates": (
            BOOTSTRAPS
        ),
    }


# =============================================================================
# RANK / CORRELATION UTILITIES
# =============================================================================

def row_rank(
    values,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return np.stack(
        [
            rankdata(
                row,
                method="average",
            )

            for row in values
        ],
        axis=0,
    )


def row_corr(
    x,
    y,
):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    xc = (
        x
        - x.mean(
            axis=1,
            keepdims=True,
        )
    )

    yc = (
        y
        - y.mean(
            axis=1,
            keepdims=True,
        )
    )

    numerator = (
        xc
        * yc
    ).sum(
        axis=1
    )

    denominator = np.sqrt(
        np.square(
            xc
        ).sum(
            axis=1
        )
        *
        np.square(
            yc
        ).sum(
            axis=1
        )
    )

    output = np.full(
        len(x),
        np.nan,
        dtype=np.float64,
    )

    valid = (
        denominator
        > EPS
    )

    output[
        valid
    ] = (
        numerator[
            valid
        ]
        / denominator[
            valid
        ]
    )

    return output


def row_partial_corr_one_control(
    x,
    y,
    control,
):
    r_xy = row_corr(
        x,
        y,
    )

    r_xz = row_corr(
        x,
        control,
    )

    r_yz = row_corr(
        y,
        control,
    )

    denominator = np.sqrt(
        np.maximum(
            1.0
            - np.square(
                r_xz
            ),
            0.0,
        )
        *
        np.maximum(
            1.0
            - np.square(
                r_yz
            ),
            0.0,
        )
    )

    result = np.full_like(
        r_xy,
        np.nan,
    )

    valid = (
        np.isfinite(r_xy)
        & np.isfinite(r_xz)
        & np.isfinite(r_yz)
        & (
            denominator
            > EPS
        )
    )

    result[
        valid
    ] = (
        r_xy[
            valid
        ]
        - (
            r_xz[
                valid
            ]
            * r_yz[
                valid
            ]
        )
    ) / denominator[
        valid
    ]

    return result


def residualize_rows(
    target,
    nuisance,
):
    target = np.asarray(
        target,
        dtype=np.float64,
    )

    nuisance = np.asarray(
        nuisance,
        dtype=np.float64,
    )

    t = (
        target
        - target.mean(
            axis=1,
            keepdims=True,
        )
    )

    n = (
        nuisance
        - nuisance.mean(
            axis=1,
            keepdims=True,
        )
    )

    denominator = np.square(
        n
    ).sum(
        axis=1,
        keepdims=True,
    )

    beta = np.divide(
        (
            t
            * n
        ).sum(
            axis=1,
            keepdims=True,
        ),

        denominator,

        out=np.zeros_like(
            denominator
        ),

        where=(
            denominator
            > EPS
        ),
    )

    return (
        t
        - beta * n
    )


# =============================================================================
# MASK / MODEL UTILITIES
# =============================================================================

def normalize_masks(
    masks,
    image,
):
    if (
        masks.ndim == 5
        and masks.shape[2] == 1
    ):
        masks = masks[
            :,
            :,
            0,
        ]

    if masks.ndim != 4:
        raise RuntimeError(
            "Unexpected regional mask shape: "
            f"{tuple(masks.shape)}"
        )

    if (
        masks.shape[1]
        != NUM_REGIONS
    ):
        raise RuntimeError(
            "Unexpected region count: "
            f"{masks.shape[1]}"
        )

    b, r, h, w = (
        masks.shape
    )

    masks = F.interpolate(
        masks.reshape(
            b * r,
            1,
            h,
            w,
        ),

        size=(
            image.shape[-2:]
        ),

        mode="bilinear",

        align_corners=False,
    )

    masks = masks.reshape(
        b,
        r,
        1,
        image.shape[-2],
        image.shape[-1],
    )

    return masks.clamp(
        0.0,
        1.0,
    )


def protected_forward(
    model,
    image,
    support,
):
    output = model(
        image,

        face_support=support,

        enable_crrf=True,

        enable_classification_fusion=False,

        enable_decision_rectifier=False,

        detach_reliability_for_fusion=True,
    )

    if output.crrf is None:
        raise RuntimeError(
            "CRRF output absent."
        )

    if (
        output.rectifier
        is not None
    ):
        raise RuntimeError(
            "Rectifier unexpectedly active."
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
            "Protected-global violation: "
            f"max_abs={maximum:.12g}"
        )

    return output


# =============================================================================
# CHECKPOINT CONTRACT
# =============================================================================

actual_checkpoint_sha = (
    sha256_file(
        CKPT
    )
)

if (
    actual_checkpoint_sha
    != EXPECTED_CKPT_SHA256
):
    raise RuntimeError(
        "Checkpoint SHA changed.\n"
        f"expected={EXPECTED_CKPT_SHA256}\n"
        f"actual  ={actual_checkpoint_sha}"
    )


checkpoint = torch.load(
    CKPT,
    map_location="cpu",
)

checkpoint_epoch = int(
    checkpoint[
        "epoch"
    ]
    + 1
)

if (
    checkpoint_epoch
    != EXPECTED_EPOCH
):
    raise RuntimeError(
        "Unexpected checkpoint epoch: "
        f"{checkpoint_epoch}"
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


# =============================================================================
# LOCKED INTERNAL-VALIDATION LOADER
# =============================================================================

bundle = build_locked_dataloaders(
    recipe=recipe,

    seed=int(
        config[
            "seed"
        ]
    ),

    batch_size=32,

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


if (
    bundle.evaluation_split
    != "train"
):
    raise RuntimeError(
        "OFFICIAL RAF-DB TEST WOULD BE USED. "
        "ABORTING."
    )


if (
    len(
        bundle.evaluation_dataset
    )
    != EXPECTED_N
):
    raise RuntimeError(
        "Internal validation size changed: "
        f"{len(bundle.evaluation_dataset)}"
    )


# =============================================================================
# MODEL
# =============================================================================

model, _ = (
    build_locked_rrl_poster(
        num_classes=NUM_CLASSES,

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
        "Checkpoint/source mismatch: "
        f"missing={missing}, "
        f"unexpected={unexpected}"
    )


model.eval()


# =============================================================================
# DATA COLLECTION
# =============================================================================

rho_store = []
usefulness_store = []
availability_stability_store = []

mask_area_store = []
removed_energy_store = []

margin_damage_store = []
nll_damage_store = []

clean_correct_store = []


with torch.inference_mode():

    for batch_index, batch in enumerate(
        bundle.evaluation_loader,
        start=1,
    ):

        image = (
            batch.views
            .teacher
            .image
            .to(
                DEVICE,
                non_blocking=True,
            )
        )

        support = (
            batch.views
            .teacher
            .valid_support
            .to(
                DEVICE,
                non_blocking=True,
            )
        )

        labels = batch.label.to(
            DEVICE,
            dtype=torch.long,
            non_blocking=True,
        )


        # ---------------------------------------------------------------------
        # Clean protected-global prediction
        # ---------------------------------------------------------------------

        clean = protected_forward(
            model,
            image,
            support,
        )

        logits = (
            clean.baseline_logits
        )

        prediction = logits.argmax(
            dim=1
        )

        clean_correct_store.append(
            (
                prediction
                == labels
            ).cpu()
        )


        # Original predicted-class margin.
        predicted_mask = F.one_hot(
            prediction,
            num_classes=NUM_CLASSES,
        ).bool()

        strongest_other = (
            logits.masked_fill(
                predicted_mask,
                -torch.inf,
            )
            .amax(
                dim=1
            )
        )

        clean_margin = (
            logits.gather(
                1,
                prediction[
                    :,
                    None,
                ],
            )
            .squeeze(1)
            - strongest_other
        )


        clean_nll = (
            F.cross_entropy(
                logits,
                labels,
                reduction="none",
            )
        )


        # ---------------------------------------------------------------------
        # Reliability factors
        # ---------------------------------------------------------------------

        rho = (
            clean.crrf
            .effective_reliability
            .detach()
        )

        factors = (
            clean.crrf
            .reliability_factors
        )

        usefulness = (
            factors
            .usefulness
            .detach()
        )

        availability_stability = (
            factors
            .availability
            .detach()
            *
            factors
            .stability
            .detach()
        )


        # ---------------------------------------------------------------------
        # Soft anatomical masks
        # ---------------------------------------------------------------------

        masks = normalize_masks(
            clean.crrf
            .region_field
            .masks
            .detach(),

            image,
        )

        # [B,R]
        mask_area = (
            masks.mean(
                dim=(
                    2,
                    3,
                    4,
                )
            )
        )

        # Mechanical intervention magnitude:
        # how much normalized image energy is removed.
        removed_energy = (
            (
                image[
                    :,
                    None,
                    :,
                    :,
                    :
                ]
                .abs()
                * masks
            )
            .mean(
                dim=(
                    2,
                    3,
                    4,
                )
            )
        )


        # ---------------------------------------------------------------------
        # Actual global-path intervention damage
        # ---------------------------------------------------------------------

        batch_margin_damage = []
        batch_nll_damage = []

        for region in range(
            NUM_REGIONS
        ):

            region_mask = (
                masks[
                    :,
                    region,
                ]
            )

            counterfactual_image = (
                image
                * (
                    1.0
                    - region_mask
                )
            )


            counter = protected_forward(
                model,
                counterfactual_image,
                support,
            )

            counter_logits = (
                counter
                .baseline_logits
            )


            counter_other = (
                counter_logits
                .masked_fill(
                    predicted_mask,
                    -torch.inf,
                )
                .amax(
                    dim=1
                )
            )

            counter_margin = (
                counter_logits.gather(
                    1,
                    prediction[
                        :,
                        None,
                    ],
                )
                .squeeze(1)
                - counter_other
            )


            counter_nll = (
                F.cross_entropy(
                    counter_logits,
                    labels,
                    reduction="none",
                )
            )


            batch_margin_damage.append(
                clean_margin
                - counter_margin
            )

            batch_nll_damage.append(
                counter_nll
                - clean_nll
            )


        rho_store.append(
            rho.cpu()
        )

        usefulness_store.append(
            usefulness.cpu()
        )

        availability_stability_store.append(
            availability_stability.cpu()
        )

        mask_area_store.append(
            mask_area.cpu()
        )

        removed_energy_store.append(
            removed_energy.cpu()
        )

        margin_damage_store.append(
            torch.stack(
                batch_margin_damage,
                dim=1,
            ).cpu()
        )

        nll_damage_store.append(
            torch.stack(
                batch_nll_damage,
                dim=1,
            ).cpu()
        )


        if (
            batch_index == 1
            or batch_index % 10 == 0
        ):
            print(
                "[RICA-NULL] "
                f"batch={batch_index}/"
                f"{len(bundle.evaluation_loader)}",
                flush=True,
            )


# =============================================================================
# CONCATENATE
# =============================================================================

rho = torch.cat(
    rho_store
).numpy()

usefulness = torch.cat(
    usefulness_store
).numpy()

availability_stability = (
    torch.cat(
        availability_stability_store
    ).numpy()
)

mask_area = torch.cat(
    mask_area_store
).numpy()

removed_energy = torch.cat(
    removed_energy_store
).numpy()

margin_damage = torch.cat(
    margin_damage_store
).numpy()

nll_damage = torch.cat(
    nll_damage_store
).numpy()

clean_correct = torch.cat(
    clean_correct_store
).numpy()


expected_shape = (
    EXPECTED_N,
    NUM_REGIONS,
)

for name, array in (
    ("rho", rho),
    ("usefulness", usefulness),
    (
        "availability_stability",
        availability_stability,
    ),
    ("mask_area", mask_area),
    (
        "removed_energy",
        removed_energy,
    ),
    (
        "margin_damage",
        margin_damage,
    ),
    (
        "nll_damage",
        nll_damage,
    ),
):
    if array.shape != expected_shape:
        raise RuntimeError(
            f"{name} shape changed: "
            f"{array.shape}"
        )


clean_correct_count = int(
    clean_correct.sum()
)

if (
    clean_correct_count
    != EXPECTED_CLEAN_CORRECT
):
    raise RuntimeError(
        "RICA reproduction mismatch: "
        f"clean_correct="
        f"{clean_correct_count}, "
        f"expected="
        f"{EXPECTED_CLEAN_CORRECT}"
    )


# =============================================================================
# PRECOMPUTED RANKS
# =============================================================================

margin_rank = row_rank(
    margin_damage
)

nll_rank = row_rank(
    nll_damage
)

area_rank = row_rank(
    mask_area
)

energy_rank = row_rank(
    removed_energy
)


# How strongly do nuisance variables themselves predict causal damage?
area_margin_spearman = row_corr(
    area_rank,
    margin_rank,
)

area_nll_spearman = row_corr(
    area_rank,
    nll_rank,
)

energy_margin_spearman = row_corr(
    energy_rank,
    margin_rank,
)

energy_nll_spearman = row_corr(
    energy_rank,
    nll_rank,
)


nuisance_report = {
    "mask_area_vs_margin_damage": (
        bootstrap_mean(
            area_margin_spearman,
            seed_offset=1,
        )
    ),

    "mask_area_vs_true_nll_damage": (
        bootstrap_mean(
            area_nll_spearman,
            seed_offset=2,
        )
    ),

    "removed_energy_vs_margin_damage": (
        bootstrap_mean(
            energy_margin_spearman,
            seed_offset=3,
        )
    ),

    "removed_energy_vs_true_nll_damage": (
        bootstrap_mean(
            energy_nll_spearman,
            seed_offset=4,
        )
    ),
}


# =============================================================================
# SCORE AUDIT
# =============================================================================

def score_audit(
    *,
    name,
    score,
    seed_offset,
):
    score = np.asarray(
        score,
        dtype=np.float64,
    )

    score_rank = row_rank(
        score
    )


    # -------------------------------------------------------------------------
    # Raw within-image rank association
    # -------------------------------------------------------------------------

    raw_margin_spearman = (
        row_corr(
            score_rank,
            margin_rank,
        )
    )

    raw_nll_spearman = (
        row_corr(
            score_rank,
            nll_rank,
        )
    )


    # -------------------------------------------------------------------------
    # Partial Spearman controlling anatomical mask area
    # -------------------------------------------------------------------------

    partial_margin_area = (
        row_partial_corr_one_control(
            score_rank,
            margin_rank,
            area_rank,
        )
    )

    partial_nll_area = (
        row_partial_corr_one_control(
            score_rank,
            nll_rank,
            area_rank,
        )
    )


    # -------------------------------------------------------------------------
    # Top-score versus bottom-score causal effect
    # -------------------------------------------------------------------------

    top = score.argmax(
        axis=1
    )

    bottom = score.argmin(
        axis=1
    )

    rows = np.arange(
        EXPECTED_N
    )


    top_bottom_margin = (
        margin_damage[
            rows,
            top,
        ]
        - margin_damage[
            rows,
            bottom,
        ]
    )

    top_bottom_nll = (
        nll_damage[
            rows,
            top,
        ]
        - nll_damage[
            rows,
            bottom,
        ]
    )


    # If top-score regions are simply larger, this will expose it.
    top_bottom_area = (
        mask_area[
            rows,
            top,
        ]
        - mask_area[
            rows,
            bottom,
        ]
    )

    top_bottom_energy = (
        removed_energy[
            rows,
            top,
        ]
        - removed_energy[
            rows,
            bottom,
        ]
    )


    # -------------------------------------------------------------------------
    # Area-residualized extreme contrast
    #
    # Residualize margin-damage rank against area rank inside each image.
    # Then ask whether the highest-score region still has greater residual
    # damage than the lowest-score region.
    # -------------------------------------------------------------------------

    residual_margin_rank = (
        residualize_rows(
            margin_rank,
            area_rank,
        )
    )

    residual_nll_rank = (
        residualize_rows(
            nll_rank,
            area_rank,
        )
    )

    top_bottom_residual_margin = (
        residual_margin_rank[
            rows,
            top,
        ]
        - residual_margin_rank[
            rows,
            bottom,
        ]
    )

    top_bottom_residual_nll = (
        residual_nll_rank[
            rows,
            top,
        ]
        - residual_nll_rank[
            rows,
            bottom,
        ]
    )


    # -------------------------------------------------------------------------
    # Within-image permutation null
    # -------------------------------------------------------------------------

    rng = np.random.default_rng(
        PERMUTATION_SEED
        + int(seed_offset)
    )

    null_raw_spearman = np.empty(
        PERMUTATIONS,
        dtype=np.float64,
    )

    null_partial_spearman = np.empty(
        PERMUTATIONS,
        dtype=np.float64,
    )

    null_top_bottom_margin = np.empty(
        PERMUTATIONS,
        dtype=np.float64,
    )

    null_residual_margin = np.empty(
        PERMUTATIONS,
        dtype=np.float64,
    )


    for permutation_index in range(
        PERMUTATIONS
    ):

        permutation = np.argsort(
            rng.random(
                (
                    EXPECTED_N,
                    NUM_REGIONS,
                )
            ),
            axis=1,
        )


        permuted_rank = (
            np.take_along_axis(
                score_rank,
                permutation,
                axis=1,
            )
        )

        permuted_score = (
            np.take_along_axis(
                score,
                permutation,
                axis=1,
            )
        )


        perm_raw = row_corr(
            permuted_rank,
            margin_rank,
        )

        perm_partial = (
            row_partial_corr_one_control(
                permuted_rank,
                margin_rank,
                area_rank,
            )
        )


        perm_top = (
            permuted_score.argmax(
                axis=1
            )
        )

        perm_bottom = (
            permuted_score.argmin(
                axis=1
            )
        )


        perm_margin_delta = (
            margin_damage[
                rows,
                perm_top,
            ]
            - margin_damage[
                rows,
                perm_bottom,
            ]
        )

        perm_residual_delta = (
            residual_margin_rank[
                rows,
                perm_top,
            ]
            - residual_margin_rank[
                rows,
                perm_bottom,
            ]
        )


        null_raw_spearman[
            permutation_index
        ] = np.nanmean(
            perm_raw
        )

        null_partial_spearman[
            permutation_index
        ] = np.nanmean(
            perm_partial
        )

        null_top_bottom_margin[
            permutation_index
        ] = float(
            perm_margin_delta.mean()
        )

        null_residual_margin[
            permutation_index
        ] = float(
            perm_residual_delta.mean()
        )


    observed_raw = float(
        np.nanmean(
            raw_margin_spearman
        )
    )

    observed_partial = float(
        np.nanmean(
            partial_margin_area
        )
    )

    observed_top_bottom = float(
        top_bottom_margin.mean()
    )

    observed_residual_top_bottom = float(
        top_bottom_residual_margin.mean()
    )


    def one_sided_permutation_p(
        null_values,
        observed,
    ):
        return float(
            (
                1
                + int(
                    (
                        null_values
                        >= observed
                    ).sum()
                )
            )
            /
            (
                len(
                    null_values
                )
                + 1
            )
        )


    permutation_report = {
        "raw_margin_spearman": {
            "observed": (
                observed_raw
            ),

            "null_mean": float(
                null_raw_spearman.mean()
            ),

            "null_ci95": (
                percentile_ci(
                    null_raw_spearman
                )
            ),

            "one_sided_p": (
                one_sided_permutation_p(
                    null_raw_spearman,
                    observed_raw,
                )
            ),
        },

        "partial_margin_spearman_area_controlled": {
            "observed": (
                observed_partial
            ),

            "null_mean": float(
                null_partial_spearman.mean()
            ),

            "null_ci95": (
                percentile_ci(
                    null_partial_spearman
                )
            ),

            "one_sided_p": (
                one_sided_permutation_p(
                    null_partial_spearman,
                    observed_partial,
                )
            ),
        },

        "top_bottom_margin_damage": {
            "observed": (
                observed_top_bottom
            ),

            "null_mean": float(
                null_top_bottom_margin.mean()
            ),

            "null_ci95": (
                percentile_ci(
                    null_top_bottom_margin
                )
            ),

            "one_sided_p": (
                one_sided_permutation_p(
                    null_top_bottom_margin,
                    observed_top_bottom,
                )
            ),
        },

        "area_residualized_top_bottom_margin": {
            "observed": (
                observed_residual_top_bottom
            ),

            "null_mean": float(
                null_residual_margin.mean()
            ),

            "null_ci95": (
                percentile_ci(
                    null_residual_margin
                )
            ),

            "one_sided_p": (
                one_sided_permutation_p(
                    null_residual_margin,
                    observed_residual_top_bottom,
                )
            ),
        },
    }


    report = {
        "name": name,

        "raw_spearman_margin_damage": (
            bootstrap_mean(
                raw_margin_spearman,
                seed_offset=(
                    seed_offset
                    + 10
                ),
            )
        ),

        "raw_spearman_true_nll_damage": (
            bootstrap_mean(
                raw_nll_spearman,
                seed_offset=(
                    seed_offset
                    + 11
                ),
            )
        ),

        "partial_spearman_margin_controlling_mask_area": (
            bootstrap_mean(
                partial_margin_area,
                seed_offset=(
                    seed_offset
                    + 12
                ),
            )
        ),

        "partial_spearman_nll_controlling_mask_area": (
            bootstrap_mean(
                partial_nll_area,
                seed_offset=(
                    seed_offset
                    + 13
                ),
            )
        ),

        "top_minus_bottom_margin_damage": (
            bootstrap_mean(
                top_bottom_margin,
                seed_offset=(
                    seed_offset
                    + 14
                ),
            )
        ),

        "top_minus_bottom_true_nll_damage": (
            bootstrap_mean(
                top_bottom_nll,
                seed_offset=(
                    seed_offset
                    + 15
                ),
            )
        ),

        "top_minus_bottom_mask_area": (
            bootstrap_mean(
                top_bottom_area,
                seed_offset=(
                    seed_offset
                    + 16
                ),
            )
        ),

        "top_minus_bottom_removed_energy": (
            bootstrap_mean(
                top_bottom_energy,
                seed_offset=(
                    seed_offset
                    + 17
                ),
            )
        ),

        "area_residualized_top_minus_bottom_margin_rank": (
            bootstrap_mean(
                top_bottom_residual_margin,
                seed_offset=(
                    seed_offset
                    + 18
                ),
            )
        ),

        "area_residualized_top_minus_bottom_nll_rank": (
            bootstrap_mean(
                top_bottom_residual_nll,
                seed_offset=(
                    seed_offset
                    + 19
                ),
            )
        ),

        "permutation_null": (
            permutation_report
        ),
    }


    # Diagnostic only.
    #
    # IMPORTANT:
    # This cannot reverse the already-failed Gate-C primary criterion.
    partial = report[
        "partial_spearman_margin_controlling_mask_area"
    ]

    raw_perm = report[
        "permutation_null"
    ][
        "raw_margin_spearman"
    ]

    partial_perm = report[
        "permutation_null"
    ][
        "partial_margin_spearman_area_controlled"
    ]

    strong_extreme = report[
        "top_minus_bottom_margin_damage"
    ]


    residual_rank_support = bool(
        partial[
            "ci95"
        ][0]
        > 0.0

        and partial_perm[
            "one_sided_p"
        ]
        < 0.05
    )


    extreme_causal_support = bool(
        strong_extreme[
            "ci95"
        ][0]
        > 0.0
    )


    if (
        residual_rank_support
        and extreme_causal_support
    ):
        diagnostic_verdict = (
            "RESIDUAL_SIGNAL_PRESENT_"
            "BUT_GATE_C_FORMAL_STATUS_REMAINS_FAIL"
        )

    elif residual_rank_support:
        diagnostic_verdict = (
            "WEAK_RESIDUAL_RANK_SIGNAL_ONLY_"
            "GATE_C_REMAINS_RED"
        )

    else:
        diagnostic_verdict = (
            "NO_AREA_INDEPENDENT_ROUTING_SIGNAL_"
            "GATE_C_RED"
        )


    report[
        "diagnostic_only"
    ] = {
        "residual_rank_support": (
            residual_rank_support
        ),

        "extreme_causal_support": (
            extreme_causal_support
        ),

        "verdict": (
            diagnostic_verdict
        ),
    }


    return report


reports = {
    "rho": score_audit(
        name="rho=a*s*u",
        score=rho,
        seed_offset=100,
    ),

    "usefulness": score_audit(
        name="usefulness",
        score=usefulness,
        seed_offset=200,
    ),

    "availability_x_stability": (
        score_audit(
            name="availability_x_stability",
            score=(
                availability_stability
            ),
            seed_offset=300,
        )
    ),
}


# =============================================================================
# FINAL RESULT
# =============================================================================

rho_report = reports[
    "rho"
]

rho_diag = rho_report[
    "diagnostic_only"
]


result = {
    "audit": (
        "RICA Mask-Area and "
        "Within-Image Permutation Null Audit"
    ),

    "status": "PASS",

    "formal_gate_c_status": (
        "FAIL_RED"
    ),

    "formal_gate_c_can_be_reversed_by_this_audit": (
        False
    ),

    "checkpoint": str(
        CKPT
    ),

    "checkpoint_sha256": (
        actual_checkpoint_sha
    ),

    "checkpoint_epoch": (
        checkpoint_epoch
    ),

    "sample_count": (
        EXPECTED_N
    ),

    "clean_correct_count": (
        clean_correct_count
    ),

    "official_test_used": False,

    "bootstrap_replicates": (
        BOOTSTRAPS
    ),

    "permutation_replicates": (
        PERMUTATIONS
    ),

    "nuisance_report": (
        nuisance_report
    ),

    "reports": reports,

    "rho_final_diagnostic_verdict": (
        rho_diag[
            "verdict"
        ]
    ),
}


output_path = (
    OUT
    / "rica_mask_area_null_s42.json"
)

output_path.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)


# =============================================================================
# HUMAN-READABLE REPORT
# =============================================================================

print()
print("=" * 118)
print(
    "RICA MASK-AREA + PERMUTATION NULL AUDIT"
)
print("=" * 118)

print(
    "Checkpoint epoch       :",
    checkpoint_epoch,
)

print(
    "Checkpoint SHA         :",
    actual_checkpoint_sha,
)

print(
    "Internal validation N  :",
    EXPECTED_N,
)

print(
    "Clean correct          :",
    clean_correct_count,
)

print(
    "Bootstrap replicates   :",
    BOOTSTRAPS,
)

print(
    "Permutation replicates :",
    PERMUTATIONS,
)

print(
    "Official RAF test used : NO"
)

print()
print("-" * 118)
print("NUISANCE VARIABLES")
print("-" * 118)

for key, report in (
    nuisance_report.items()
):
    print(
        f"{key:42s} "
        f"mean={report['mean']:+.6f} "
        f"CI95=["
        f"{report['ci95'][0]:+.6f}, "
        f"{report['ci95'][1]:+.6f}]"
    )


for key in (
    "rho",
    "usefulness",
    "availability_x_stability",
):

    report = reports[
        key
    ]

    print()
    print("=" * 118)
    print(key)
    print("=" * 118)

    raw = report[
        "raw_spearman_margin_damage"
    ]

    partial = report[
        "partial_spearman_margin_controlling_mask_area"
    ]

    top_bottom = report[
        "top_minus_bottom_margin_damage"
    ]

    nll = report[
        "top_minus_bottom_true_nll_damage"
    ]

    area = report[
        "top_minus_bottom_mask_area"
    ]

    energy = report[
        "top_minus_bottom_removed_energy"
    ]

    residual_extreme = report[
        "area_residualized_top_minus_bottom_margin_rank"
    ]

    null = report[
        "permutation_null"
    ]


    print(
        "Raw margin Spearman          : "
        f"{raw['mean']:+.6f} "
        f"CI95=["
        f"{raw['ci95'][0]:+.6f}, "
        f"{raw['ci95'][1]:+.6f}]"
    )

    print(
        "Area-controlled Spearman     : "
        f"{partial['mean']:+.6f} "
        f"CI95=["
        f"{partial['ci95'][0]:+.6f}, "
        f"{partial['ci95'][1]:+.6f}]"
    )

    print(
        "Top-bottom margin damage     : "
        f"{top_bottom['mean']:+.8f} "
        f"CI95=["
        f"{top_bottom['ci95'][0]:+.8f}, "
        f"{top_bottom['ci95'][1]:+.8f}]"
    )

    print(
        "Top-bottom true NLL damage   : "
        f"{nll['mean']:+.8f} "
        f"CI95=["
        f"{nll['ci95'][0]:+.8f}, "
        f"{nll['ci95'][1]:+.8f}]"
    )

    print(
        "Top-bottom mask area         : "
        f"{area['mean']:+.8f} "
        f"CI95=["
        f"{area['ci95'][0]:+.8f}, "
        f"{area['ci95'][1]:+.8f}]"
    )

    print(
        "Top-bottom removed energy    : "
        f"{energy['mean']:+.8f} "
        f"CI95=["
        f"{energy['ci95'][0]:+.8f}, "
        f"{energy['ci95'][1]:+.8f}]"
    )

    print(
        "Area-resid top-bottom rank   : "
        f"{residual_extreme['mean']:+.6f} "
        f"CI95=["
        f"{residual_extreme['ci95'][0]:+.6f}, "
        f"{residual_extreme['ci95'][1]:+.6f}]"
    )

    print()
    print(
        "Permutation raw Spearman p   : "
        f"{null['raw_margin_spearman']['one_sided_p']:.6f}"
    )

    print(
        "Permutation partial Spear p  : "
        f"{null['partial_margin_spearman_area_controlled']['one_sided_p']:.6f}"
    )

    print(
        "Permutation top-bottom p     : "
        f"{null['top_bottom_margin_damage']['one_sided_p']:.6f}"
    )

    print(
        "Permutation residual-ext p   : "
        f"{null['area_residualized_top_bottom_margin']['one_sided_p']:.6f}"
    )

    print()
    print(
        "Diagnostic verdict           :",
        report[
            "diagnostic_only"
        ][
            "verdict"
        ],
    )


print()
print("=" * 118)

print(
    "FORMAL GATE-C STATUS:",
    "FAIL / RED"
)

print(
    "RHO NULL-AUDIT VERDICT:",
    rho_diag[
        "verdict"
    ],
)

print(
    "OFFICIAL RAF-DB TEST USED:",
    "NO"
)

print(
    "Saved:",
    output_path
)

print("=" * 118)
