from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/home/hifza/RRL_FER")

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

import crrf_hn_long_horizon as lh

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
# LOCK
# =============================================================================

OUT = (
    ROOT
    / "audits/architecture_v11/"
      "global_crrf_headroom_s42"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device("cuda:0")

EXPECTED_N = 1842

CRRF_CKPT = (
    ROOT
    / "audits/architecture_v11/"
      "v23_effectiveness_seed42/"
      "rrlp_v23_s42_e200/"
      "checkpoints/best_accuracy.pth"
)

CRRF_SHA = (
    "f8cc32b90a4881eea7243a440b241c8d"
    "0b09011d5f8f84bcf7bfb8d92d91f838"
)

GLOBAL_ROOT = (
    ROOT
    / "audits/architecture_v11/"
      "frozen_hn_long_horizon_s42_v1"
)

GLOBALS = {
    "PRIMARY_F00_best_mf1": (
        "F00",
        GLOBAL_ROOT
        / "F00/checkpoints/best_macro_f1.pth",
    ),

    "F00_e200": (
        "F00",
        GLOBAL_ROOT
        / "F00/checkpoints/epoch_200.pth",
    ),

    "F01_best_mf1": (
        "F01",
        GLOBAL_ROOT
        / "F01/checkpoints/best_macro_f1.pth",
    ),

    "F01_e200": (
        "F01",
        GLOBAL_ROOT
        / "F01/checkpoints/epoch_200.pth",
    ),
}

TRIGGER_PP = 1.50


def sha256_file(path: Path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


if sha256_file(CRRF_CKPT) != CRRF_SHA:
    raise RuntimeError(
        "CRRF checkpoint SHA mismatch."
    )


# =============================================================================
# CRRF CHECKPOINT / LOCKED VALIDATION
# =============================================================================

crrf_ckpt = torch.load(
    CRRF_CKPT,
    map_location="cpu",
)

cfg = crrf_ckpt["config"]

recipe = get_frozen_training_recipe(
    crrf_ckpt[
        "recipe"
    ][
        "protocol_key"
    ]
)

bundle = build_locked_dataloaders(
    recipe=recipe,

    seed=int(
        cfg["seed"]
    ),

    batch_size=64,

    workers=2,

    train_indices=(
        cfg["train_indices"]
    ),

    evaluation_split=(
        cfg[
            "evaluation_split_override"
        ]
    ),

    evaluation_indices=(
        cfg[
            "evaluation_indices"
        ]
    ),

    pin_memory=True,
)

if bundle.evaluation_split != "train":
    raise RuntimeError(
        "Official RAF-DB test would be used."
    )

if len(bundle.evaluation_dataset) != EXPECTED_N:
    raise RuntimeError(
        "Internal-validation N changed."
    )


# =============================================================================
# CRRF REGIONAL EXPERT
# =============================================================================

crrf_model, _ = build_locked_rrl_poster(
    num_classes=recipe.num_classes,

    device=DEVICE,

    crrf_enabled=True,

    initial_residual_scale=float(
        cfg[
            "initial_residual_scale"
        ]
    ),

    classification_fusion_enabled=False,

    decision_rectifier_enabled=True,
)

incompatible = crrf_model.load_state_dict(
    crrf_ckpt[
        "student_state"
    ],
    strict=False,
)

if incompatible.unexpected_keys:
    raise RuntimeError(
        "Unexpected CRRF checkpoint tensors: "
        f"{incompatible.unexpected_keys}"
    )

allowed_missing = {
    "rectifier.outcome_prior",
}

if not set(
    incompatible.missing_keys
).issubset(
    allowed_missing
):
    raise RuntimeError(
        "Unexpected missing CRRF tensors: "
        f"{incompatible.missing_keys}"
    )

crrf_model.eval()


labels_store = []
regional_probability_store = []
rho_store = []


with torch.inference_mode():

    for batch_index, batch in enumerate(
        bundle.evaluation_loader,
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

        labels = batch.label.to(
            DEVICE,
            dtype=torch.long,
            non_blocking=True,
        )

        output = crrf_model(
            image,

            face_support=support,

            enable_crrf=True,

            enable_classification_fusion=False,

            enable_decision_rectifier=True,

            detach_reliability_for_fusion=True,
        )

        if output.crrf is None:
            raise RuntimeError(
                "CRRF state absent."
            )

        if output.rectifier is None:
            raise RuntimeError(
                "Regional rectifier state absent."
            )

        labels_store.append(
            labels.cpu()
        )

        regional_probability_store.append(
            output.rectifier
            .regional_probabilities
            .cpu()
        )

        rho_store.append(
            output.crrf
            .effective_reliability
            .cpu()
        )

        if (
            batch_index == 1
            or batch_index % 5 == 0
        ):
            print(
                f"[CRRF] batch "
                f"{batch_index}/"
                f"{len(bundle.evaluation_loader)}",
                flush=True,
            )


labels = torch.cat(
    labels_store
).long()

regional_probability = torch.cat(
    regional_probability_store
).float()

rho = torch.cat(
    rho_store
).float()

N, R, K = (
    regional_probability.shape
)

if N != EXPECTED_N:
    raise RuntimeError(
        "CRRF sample count mismatch."
    )


regional_prediction = (
    regional_probability.argmax(
        dim=2
    )
)

any_region_correct = (
    regional_prediction
    == labels.unsqueeze(1)
).any(
    dim=1
)


# =============================================================================
# FIXED PROPOSAL FOR AN ARBITRARY TARGET GLOBAL
# =============================================================================

def proposal_for_global(
    global_prediction,
):
    global_prediction = (
        torch.as_tensor(
            global_prediction,
            dtype=torch.long,
        )
    )

    global_index = (
        global_prediction
        .view(N, 1, 1)
        .expand(
            N,
            R,
            1,
        )
    )

    p_region_global = (
        regional_probability
        .gather(
            2,
            global_index,
        )
        .squeeze(2)
    )

    regional_margin = (
        regional_probability
        - p_region_global.unsqueeze(2)
    )

    rho_normalized = (
        rho
        / (
            rho.sum(
                dim=1,
                keepdim=True,
            )
            + 1e-8
        )
    )

    scores = (
        rho_normalized.unsqueeze(2)
        * regional_margin
    ).sum(
        dim=1
    )

    global_mask = F.one_hot(
        global_prediction,
        num_classes=K,
    ).bool()

    scores = scores.masked_fill(
        global_mask,
        -1e9,
    )

    candidate = scores.argmax(
        dim=1
    )

    candidate_score = scores.gather(
        1,
        candidate.unsqueeze(1),
    ).squeeze(1)

    return (
        candidate,
        candidate_score,
    )


# =============================================================================
# GLOBAL CHECKPOINTS
# =============================================================================

results = {}
per_sample = {
    "label": labels.numpy(),
    "rho": rho.numpy(),
    "regional_probabilities": (
        regional_probability.numpy()
    ),
}


for name, (
    arm,
    checkpoint_path,
) in GLOBALS.items():

    print()
    print(
        f"[GLOBAL] evaluating {name}",
        flush=True,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    model = lh.build_eval_model(
        arm,
        checkpoint,
        DEVICE,
    )

    global_result = (
        lh.collect_eval_predictions(
            arm=arm,

            model=model,

            loader=(
                bundle.evaluation_loader
            ),

            device=DEVICE,
        )
    )

    del model

    torch.cuda.empty_cache()

    global_labels = torch.as_tensor(
        global_result[
            "labels"
        ],
        dtype=torch.long,
    )

    if not torch.equal(
        global_labels,
        labels,
    ):
        raise RuntimeError(
            f"{name}: label alignment failed."
        )

    global_prediction = (
        torch.as_tensor(
            global_result[
                "prediction"
            ],
            dtype=torch.long,
        )
    )

    candidate, candidate_score = (
        proposal_for_global(
            global_prediction
        )
    )

    global_correct = (
        global_prediction
        == labels
    )

    global_wrong = (
        ~global_correct
    )

    proposal_hit = (
        global_wrong
        & (
            candidate
            == labels
        )
    )

    union_hit = (
        global_wrong
        & any_region_correct
    )

    global_correct_count = int(
        global_correct.sum()
    )

    global_error_count = int(
        global_wrong.sum()
    )

    proposal_hits = int(
        proposal_hit.sum()
    )

    union_hits = int(
        union_hit.sum()
    )

    global_accuracy = float(
        global_correct.float().mean()
    )

    proposal_oracle_accuracy = float(
        (
            global_correct
            | proposal_hit
        )
        .float()
        .mean()
    )

    union_oracle_accuracy = float(
        (
            global_correct
            | union_hit
        )
        .float()
        .mean()
    )

    proposal_headroom_pp = float(
        100.0
        * (
            proposal_oracle_accuracy
            - global_accuracy
        )
    )

    union_headroom_pp = float(
        100.0
        * (
            union_oracle_accuracy
            - global_accuracy
        )
    )

    results[name] = {
        "arm": arm,

        "checkpoint": str(
            checkpoint_path
        ),

        "checkpoint_epoch": int(
            checkpoint["epoch"]
            + 1
        ),

        "global_accuracy": (
            global_accuracy
        ),

        "global_correct": (
            global_correct_count
        ),

        "global_errors": (
            global_error_count
        ),

        "proposal_hits": (
            proposal_hits
        ),

        "proposal_hit_rate_given_error": (
            float(
                proposal_hits
                / global_error_count
            )
            if global_error_count
            else 0.0
        ),

        "proposal_oracle_accuracy": (
            proposal_oracle_accuracy
        ),

        "proposal_headroom_pp": (
            proposal_headroom_pp
        ),

        "any_region_rescues": (
            union_hits
        ),

        "union_oracle_accuracy": (
            union_oracle_accuracy
        ),

        "union_headroom_pp": (
            union_headroom_pp
        ),
    }

    per_sample[
        f"{name}_global_prediction"
    ] = global_prediction.numpy()

    per_sample[
        f"{name}_candidate"
    ] = candidate.numpy()

    per_sample[
        f"{name}_candidate_score"
    ] = candidate_score.numpy()

    per_sample[
        f"{name}_proposal_hit"
    ] = proposal_hit.numpy()

    print(
        f"  global acc        = "
        f"{100*global_accuracy:.4f}%"
    )

    print(
        f"  global errors     = "
        f"{global_error_count}"
    )

    print(
        f"  proposal hits     = "
        f"{proposal_hits}"
    )

    print(
        f"  proposal oracle   = "
        f"{100*proposal_oracle_accuracy:.4f}%"
    )

    print(
        f"  proposal headroom = "
        f"{proposal_headroom_pp:+.4f} pp"
    )

    print(
        f"  any-region oracle = "
        f"{100*union_oracle_accuracy:.4f}%"
    )

    print(
        f"  union headroom    = "
        f"{union_headroom_pp:+.4f} pp"
    )


# =============================================================================
# PREDECLARED INVESTMENT DECISION
# =============================================================================

primary = results[
    "PRIMARY_F00_best_mf1"
]

authorize_arbitration = bool(
    primary[
        "proposal_headroom_pp"
    ]
    >= TRIGGER_PP
)


verdict = (
    "AUTHORIZE_CROSS_FITTED_ARBITRATION_RESEARCH"
    if authorize_arbitration
    else
    "DO_NOT_INVEST_IN_ARBITRATION"
)


# =============================================================================
# SAVE
# =============================================================================

artifact_path = (
    OUT
    / "global_crrf_headroom_per_sample.npz"
)

np.savez_compressed(
    artifact_path,
    **per_sample,
)


result = {
    "audit": (
        "Mature Global x CRRF "
        "Complementarity / Proposal Oracle"
    ),

    "status": "PASS",

    "official_test_used": False,

    "sample_count": EXPECTED_N,

    "crrf_checkpoint": str(
        CRRF_CKPT
    ),

    "crrf_checkpoint_sha256": (
        CRRF_SHA
    ),

    "proposal_rule": (
        "mean reliability-weighted "
        "regional margin relative to "
        "target global prediction"
    ),

    "primary_global": (
        "PRIMARY_F00_best_mf1"
    ),

    "investment_trigger_pp": (
        TRIGGER_PP
    ),

    "results": results,

    "authorize_arbitration": (
        authorize_arbitration
    ),

    "formal_verdict": (
        verdict
    ),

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
    OUT
    / "global_crrf_headroom_result.json"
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


print()
print("=" * 112)
print(
    "MATURE GLOBAL x CRRF "
    "PROPOSAL-ORACLE HEADROOM"
)
print("=" * 112)

print(
    f"{'Global':26s}"
    f"{'Acc%':>10s}"
    f"{'Errors':>10s}"
    f"{'Hits':>10s}"
    f"{'Oracle%':>12s}"
    f"{'Headroom':>12s}"
    f"{'Union%':>12s}"
)

for name, row in results.items():
    print(
        f"{name:26s}"
        f"{100*row['global_accuracy']:10.4f}"
        f"{row['global_errors']:10d}"
        f"{row['proposal_hits']:10d}"
        f"{100*row['proposal_oracle_accuracy']:12.4f}"
        f"{row['proposal_headroom_pp']:11.4f}p"
        f"{100*row['union_oracle_accuracy']:12.4f}"
    )

print()
print(
    "PRIMARY GLOBAL           :",
    "PRIMARY_F00_best_mf1",
)

print(
    "PRIMARY HEADROOM         :",
    f"{primary['proposal_headroom_pp']:+.4f} pp",
)

print(
    "INVESTMENT TRIGGER       :",
    f">= {TRIGGER_PP:.2f} pp",
)

print(
    "AUTHORIZE ARBITRATION    :",
    authorize_arbitration,
)

print(
    "FORMAL FEASIBILITY VERDICT:",
    verdict,
)

print()
print(
    "Official RAF-DB test used: NO"
)

print(
    "Saved:",
    result_path,
)

print("=" * 112)
