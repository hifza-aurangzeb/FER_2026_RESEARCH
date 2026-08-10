from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
)

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)

from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


ROOT = Path("/home/hifza/RRL_FER")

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

DEVICE = torch.device("cuda:0")

EXPECTED_N = 1842
EXPECTED_EPOCH = 82
NUM_REGIONS = 6
NUM_CLASSES = 7

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20260809

EPS = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def percentile_ci(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    lo, hi = np.percentile(
        values,
        [2.5, 97.5],
    )

    return [
        float(lo),
        float(hi),
    ]


def bootstrap_mean(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    n = len(values)

    means = np.empty(
        BOOTSTRAPS,
        dtype=np.float64,
    )

    for b in range(BOOTSTRAPS):
        idx = rng.integers(
            0,
            n,
            size=n,
        )

        means[b] = values[
            idx
        ].mean()

    return {
        "n": int(n),
        "mean": float(
            values.mean()
        ),
        "median": float(
            np.median(values)
        ),
        "positive_fraction": float(
            (values > 0).mean()
        ),
        "ci95": percentile_ci(
            means
        ),
        "replicates": BOOTSTRAPS,
        "seed": BOOTSTRAP_SEED,
    }


def row_spearman(x, y):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    if (
        x.ndim != 2
        or y.shape != x.shape
    ):
        raise ValueError(
            "Spearman inputs must have "
            "identical [N,R] shapes."
        )

    output = []

    for a, b in zip(x, y):
        # Six regions only. Stable argsort ranking
        # is sufficient for this diagnostic.
        ra = np.empty_like(
            a,
            dtype=np.float64,
        )

        rb = np.empty_like(
            b,
            dtype=np.float64,
        )

        oa = np.argsort(
            a,
            kind="mergesort",
        )

        ob = np.argsort(
            b,
            kind="mergesort",
        )

        ra[oa] = np.arange(
            len(a),
            dtype=np.float64,
        )

        rb[ob] = np.arange(
            len(b),
            dtype=np.float64,
        )

        ra -= ra.mean()
        rb -= rb.mean()

        denom = np.sqrt(
            np.square(ra).sum()
            * np.square(rb).sum()
        )

        if denom <= EPS:
            output.append(0.0)
        else:
            output.append(
                float(
                    np.dot(
                        ra,
                        rb,
                    )
                    / denom
                )
            )

    return np.asarray(
        output,
        dtype=np.float64,
    )


def normalize_masks(
    masks,
    image,
):
    # Expected native shape is normally [B,R,H,W].
    # Keep this robust to an optional singleton channel.
    if (
        masks.ndim == 5
        and masks.shape[2] == 1
    ):
        masks = masks[:, :, 0]

    if masks.ndim != 4:
        raise RuntimeError(
            "Unexpected regional-mask shape: "
            f"{tuple(masks.shape)}"
        )

    if masks.shape[1] != NUM_REGIONS:
        raise RuntimeError(
            "Unexpected region count: "
            f"{masks.shape[1]}"
        )

    b, r, h, w = masks.shape

    masks = F.interpolate(
        masks.reshape(
            b * r,
            1,
            h,
            w,
        ),
        size=image.shape[-2:],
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
            "CRRF output is absent."
        )

    if output.rectifier is not None:
        raise RuntimeError(
            "Rectifier unexpectedly active."
        )

    if not torch.equal(
        output.logits,
        output.baseline_logits,
    ):
        delta = float(
            (
                output.logits
                - output.baseline_logits
            )
            .abs()
            .max()
            .item()
        )

        raise RuntimeError(
            "Protected global-path violation: "
            f"{delta}"
        )

    return output


checkpoint = torch.load(
    CKPT,
    map_location="cpu",
)

epoch = int(
    checkpoint["epoch"]
    + 1
)

if epoch != EXPECTED_EPOCH:
    raise RuntimeError(
        f"Expected epoch {EXPECTED_EPOCH}, "
        f"got {epoch}."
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

if len(
    bundle.evaluation_dataset
) != EXPECTED_N:
    raise RuntimeError(
        "Expected internal validation N=1842; "
        f"got {len(bundle.evaluation_dataset)}."
    )

if (
    bundle.evaluation_split
    != "train"
):
    raise RuntimeError(
        "Official RAF-DB test must not be used."
    )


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

if (
    missing not in (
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


rho_all = []
u_all = []
as_all = []

margin_damage_all = []
nll_damage_all = []
confidence_damage_all = []

clean_correct_all = []
labels_all = []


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

        clean = protected_forward(
            model,
            image,
            support,
        )

        z = (
            clean
            .baseline_logits
        )

        p = torch.softmax(
            z,
            dim=1,
        )

        global_class = z.argmax(
            dim=1
        )

        clean_correct = (
            global_class
            == labels
        )

        # Original predicted-class margin.
        mask_global = F.one_hot(
            global_class,
            num_classes=NUM_CLASSES,
        ).bool()

        strongest_other = (
            z.masked_fill(
                mask_global,
                -torch.inf,
            )
            .amax(
                dim=1
            )
        )

        clean_margin = (
            z.gather(
                1,
                global_class[:, None],
            )
            .squeeze(1)
            - strongest_other
        )

        clean_true_nll = (
            F.cross_entropy(
                z,
                labels,
                reduction="none",
            )
        )

        clean_conf = (
            p.gather(
                1,
                global_class[:, None],
            )
            .squeeze(1)
        )

        rho = (
            clean
            .crrf
            .effective_reliability
            .detach()
        )

        factors = (
            clean
            .crrf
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
            * factors
            .stability
            .detach()
        )

        masks = normalize_masks(
            clean
            .crrf
            .region_field
            .masks
            .detach(),
            image,
        )

        batch_margin_damage = []
        batch_nll_damage = []
        batch_conf_damage = []

        # --------------------------------------------------------------
        # Actual input-space leave-one-region-out intervention.
        #
        # Images are ImageNet-normalized, so zero is mean RGB fill.
        # --------------------------------------------------------------

        for region in range(
            NUM_REGIONS
        ):
            region_mask = masks[
                :,
                region,
            ]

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

            z_cf = (
                counter
                .baseline_logits
            )

            p_cf = torch.softmax(
                z_cf,
                dim=1,
            )

            cf_other = (
                z_cf.masked_fill(
                    mask_global,
                    -torch.inf,
                )
                .amax(
                    dim=1
                )
            )

            cf_margin = (
                z_cf.gather(
                    1,
                    global_class[:, None],
                )
                .squeeze(1)
                - cf_other
            )

            cf_true_nll = (
                F.cross_entropy(
                    z_cf,
                    labels,
                    reduction="none",
                )
            )

            cf_conf = (
                p_cf.gather(
                    1,
                    global_class[:, None],
                )
                .squeeze(1)
            )

            batch_margin_damage.append(
                clean_margin
                - cf_margin
            )

            batch_nll_damage.append(
                cf_true_nll
                - clean_true_nll
            )

            batch_conf_damage.append(
                clean_conf
                - cf_conf
            )

        rho_all.append(
            rho.cpu()
        )

        u_all.append(
            usefulness.cpu()
        )

        as_all.append(
            availability_stability.cpu()
        )

        margin_damage_all.append(
            torch.stack(
                batch_margin_damage,
                dim=1,
            ).cpu()
        )

        nll_damage_all.append(
            torch.stack(
                batch_nll_damage,
                dim=1,
            ).cpu()
        )

        confidence_damage_all.append(
            torch.stack(
                batch_conf_damage,
                dim=1,
            ).cpu()
        )

        clean_correct_all.append(
            clean_correct.cpu()
        )

        labels_all.append(
            labels.cpu()
        )

        if (
            batch_index == 1
            or batch_index % 10 == 0
        ):
            print(
                f"[RICA] batch "
                f"{batch_index}/"
                f"{len(bundle.evaluation_loader)}",
                flush=True,
            )


rho = torch.cat(
    rho_all
).numpy()

usefulness = torch.cat(
    u_all
).numpy()

availability_stability = (
    torch.cat(
        as_all
    ).numpy()
)

margin_damage = torch.cat(
    margin_damage_all
).numpy()

nll_damage = torch.cat(
    nll_damage_all
).numpy()

confidence_damage = torch.cat(
    confidence_damage_all
).numpy()

clean_correct = torch.cat(
    clean_correct_all
).numpy()

labels = torch.cat(
    labels_all
).numpy()


if rho.shape != (
    EXPECTED_N,
    NUM_REGIONS,
):
    raise RuntimeError(
        f"Unexpected rho shape: "
        f"{rho.shape}"
    )


def score_report(
    name,
    score,
):
    top = score.argmax(
        axis=1
    )

    bottom = score.argmin(
        axis=1
    )

    rows = np.arange(
        EXPECTED_N
    )

    margin_difference = (
        margin_damage[
            rows,
            top,
        ]
        - margin_damage[
            rows,
            bottom,
        ]
    )

    nll_difference = (
        nll_damage[
            rows,
            top,
        ]
        - nll_damage[
            rows,
            bottom,
        ]
    )

    confidence_difference = (
        confidence_damage[
            rows,
            top,
        ]
        - confidence_damage[
            rows,
            bottom,
        ]
    )

    spearman_margin = (
        row_spearman(
            score,
            margin_damage,
        )
    )

    return {
        "name": name,

        "top_minus_bottom_margin_damage": (
            bootstrap_mean(
                margin_difference
            )
        ),

        "top_minus_bottom_true_nll_damage": (
            bootstrap_mean(
                nll_difference
            )
        ),

        "top_minus_bottom_confidence_damage": (
            bootstrap_mean(
                confidence_difference
            )
        ),

        "within_sample_spearman_margin_damage": (
            bootstrap_mean(
                spearman_margin
            )
        ),

        "top_region_histogram": {
            str(region): int(
                (
                    top
                    == region
                ).sum()
            )
            for region in range(
                NUM_REGIONS
            )
        },

        "bottom_region_histogram": {
            str(region): int(
                (
                    bottom
                    == region
                ).sum()
            )
            for region in range(
                NUM_REGIONS
            )
        },
    }


reports = {
    "rho": score_report(
        "rho=a*s*u",
        rho,
    ),

    "usefulness": score_report(
        "usefulness",
        usefulness,
    ),

    "availability_x_stability": (
        score_report(
            "availability_x_stability",
            availability_stability,
        )
    ),
}


primary = reports[
    "rho"
][
    "top_minus_bottom_margin_damage"
]

primary_pass = bool(
    primary[
        "ci95"
    ][0]
    > 0.0
)

spearman_pass = bool(
    reports[
        "rho"
    ][
        "within_sample_spearman_margin_damage"
    ][
        "ci95"
    ][0]
    > 0.0
)

secondary_nll_pass = bool(
    reports[
        "rho"
    ][
        "top_minus_bottom_true_nll_damage"
    ][
        "ci95"
    ][0]
    > 0.0
)


result = {
    "status": "PASS",

    "audit": (
        "Reliability Intervention "
        "Causality Audit"
    ),

    "checkpoint": str(
        CKPT
    ),

    "checkpoint_sha256": (
        sha256_file(
            CKPT
        )
    ),

    "checkpoint_epoch": (
        EXPECTED_EPOCH
    ),

    "sample_count": (
        EXPECTED_N
    ),

    "official_test_used": False,

    "intervention": (
        "Input-space soft anatomical "
        "region suppression; normalized "
        "zero = ImageNet mean fill."
    ),

    "reports": reports,

    "gate": {
        "primary_definition": (
            "top-rho minus bottom-rho "
            "original-prediction margin damage"
        ),

        "primary_pass_rule": (
            "paired-bootstrap CI95 "
            "lower bound > 0"
        ),

        "primary_pass": (
            primary_pass
        ),

        "rho_spearman_pass": (
            spearman_pass
        ),

        "true_nll_secondary_pass": (
            secondary_nll_pass
        ),
    },

    "clean_correct_count": int(
        clean_correct.sum()
    ),
}


output_path = (
    OUT
    / "reliability_intervention_"
      "causality_e82_s42.json"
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


print()
print("=" * 112)
print(
    "RELIABILITY INTERVENTION "
    "CAUSALITY AUDIT"
)
print("=" * 112)

print(
    "Checkpoint epoch      :",
    EXPECTED_EPOCH,
)

print(
    "Internal val N        :",
    EXPECTED_N,
)

print(
    "Clean correct         :",
    int(
        clean_correct.sum()
    ),
)

print(
    "Official test used    : NO"
)

print()

for key in (
    "rho",
    "usefulness",
    "availability_x_stability",
):
    report = reports[
        key
    ]

    margin = report[
        "top_minus_bottom_margin_damage"
    ]

    nll = report[
        "top_minus_bottom_true_nll_damage"
    ]

    conf = report[
        "top_minus_bottom_confidence_damage"
    ]

    spear = report[
        "within_sample_spearman_margin_damage"
    ]

    print("-" * 112)
    print(key)
    print("-" * 112)

    print(
        "Top-bottom margin damage : "
        f"{margin['mean']:+.8f} "
        f"CI95=[{margin['ci95'][0]:+.8f}, "
        f"{margin['ci95'][1]:+.8f}] "
        f"P(>0)={margin['positive_fraction']:.4f}"
    )

    print(
        "Top-bottom true NLL      : "
        f"{nll['mean']:+.8f} "
        f"CI95=[{nll['ci95'][0]:+.8f}, "
        f"{nll['ci95'][1]:+.8f}]"
    )

    print(
        "Top-bottom confidence    : "
        f"{conf['mean']:+.8f} "
        f"CI95=[{conf['ci95'][0]:+.8f}, "
        f"{conf['ci95'][1]:+.8f}]"
    )

    print(
        "Within-sample Spearman   : "
        f"{spear['mean']:+.8f} "
        f"CI95=[{spear['ci95'][0]:+.8f}, "
        f"{spear['ci95'][1]:+.8f}]"
    )

print()
print("=" * 112)

print(
    "PRIMARY RHO CAUSAL GATE :",
    (
        "PASS"
        if primary_pass
        else "FAIL"
    ),
)

print(
    "RHO SPEARMAN SUPPORT    :",
    (
        "PASS"
        if spearman_pass
        else "FAIL"
    ),
)

print(
    "TRUE-NLL SUPPORT        :",
    (
        "PASS"
        if secondary_nll_pass
        else "FAIL"
    ),
)

print(
    "OFFICIAL RAF TEST USED  : NO"
)

print(
    "Saved:",
    output_path
)

print("=" * 112)
