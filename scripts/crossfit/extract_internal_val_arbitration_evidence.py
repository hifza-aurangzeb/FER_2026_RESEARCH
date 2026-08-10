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
      "crossfit_arbitration_s42/"
      "internal_val_evidence"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device("cuda:0")

EXPECTED_N = 1842
EXPECTED_CLASSES = 7
EXPECTED_REGIONS = 6

EXPECTED_GLOBAL_EPOCH = 35
EXPECTED_CRRF_EPOCH = 82

# This extractor must reproduce the already-audited
# mature-global × CRRF headroom result exactly.
EXPECTED_GLOBAL_ERRORS = 180
EXPECTED_PROPOSAL_HITS = 62

EPS = 1e-12


GLOBAL_CKPT = (
    ROOT
    / "audits/architecture_v11/"
      "frozen_hn_long_horizon_s42_v1/"
      "F00/checkpoints/best_macro_f1.pth"
)

CRRF_CKPT = (
    ROOT
    / "audits/architecture_v11/"
      "v23_effectiveness_seed42/"
      "rrlp_v23_s42_e200/"
      "checkpoints/best_accuracy.pth"
)


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def normalized_entropy(prob):
    p = torch.clamp(
        prob,
        min=EPS,
    )

    return (
        -(
            p
            * torch.log(p)
        ).sum(dim=1)
        / np.log(
            EXPECTED_CLASSES
        )
    )


# =============================================================================
# CHECKPOINTS
# =============================================================================

global_ckpt = torch.load(
    GLOBAL_CKPT,
    map_location="cpu",
)

crrf_ckpt = torch.load(
    CRRF_CKPT,
    map_location="cpu",
)

global_epoch = (
    int(global_ckpt["epoch"])
    + 1
)

crrf_epoch = (
    int(crrf_ckpt["epoch"])
    + 1
)

if global_epoch != EXPECTED_GLOBAL_EPOCH:
    raise RuntimeError(
        f"Global epoch={global_epoch}, "
        f"expected={EXPECTED_GLOBAL_EPOCH}."
    )

if crrf_epoch != EXPECTED_CRRF_EPOCH:
    raise RuntimeError(
        f"CRRF epoch={crrf_epoch}, "
        f"expected={EXPECTED_CRRF_EPOCH}."
    )


# =============================================================================
# LOCKED INTERNAL VALIDATION
# =============================================================================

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
        cfg[
            "train_indices"
        ]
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
        "Official RAF test would be used."
    )

if len(
    bundle.evaluation_dataset
) != EXPECTED_N:
    raise RuntimeError(
        "Internal validation N changed."
    )


# =============================================================================
# GLOBAL EXPERT
# =============================================================================

global_model = lh.build_eval_model(
    "F00",
    global_ckpt,
    DEVICE,
)

global_model.eval()

lh.force_landmark_eval(
    global_model,
    crrf=False,
)


# =============================================================================
# CRRF EXPERT
# =============================================================================

crrf_model, _ = (
    build_locked_rrl_poster(
        num_classes=(
            EXPECTED_CLASSES
        ),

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
)

incompatible = (
    crrf_model.load_state_dict(
        crrf_ckpt[
            "student_state"
        ],
        strict=False,
    )
)

if incompatible.unexpected_keys:
    raise RuntimeError(
        "Unexpected checkpoint tensors: "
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
        "Unexpected missing tensors: "
        f"{incompatible.missing_keys}"
    )

crrf_model.eval()


# =============================================================================
# COLLECT
# =============================================================================

labels_all = []
global_logits_all = []

rho_all = []
a_all = []
s_all = []
u_all = []

regional_prob_all = []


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

        global_logits = (
            global_model(
                image
            )
        )

        crrf_out = crrf_model(
            image,

            face_support=support,

            enable_crrf=True,

            enable_classification_fusion=False,

            enable_decision_rectifier=True,

            detach_reliability_for_fusion=True,
        )

        if crrf_out.crrf is None:
            raise RuntimeError(
                "CRRF state absent."
            )

        if crrf_out.rectifier is None:
            raise RuntimeError(
                "Regional state absent."
            )

        factors = (
            crrf_out
            .crrf
            .reliability_factors
        )

        labels_all.append(
            labels.cpu()
        )

        global_logits_all.append(
            global_logits.cpu()
        )

        rho_all.append(
            crrf_out
            .crrf
            .effective_reliability
            .cpu()
        )

        a_all.append(
            factors
            .availability
            .cpu()
        )

        s_all.append(
            factors
            .stability
            .cpu()
        )

        u_all.append(
            factors
            .usefulness
            .cpu()
        )

        regional_prob_all.append(
            crrf_out
            .rectifier
            .regional_probabilities
            .cpu()
        )

        if (
            batch_index == 1
            or batch_index % 10 == 0
        ):
            print(
                f"[VAL] batch="
                f"{batch_index}/"
                f"{len(bundle.evaluation_loader)}",
                flush=True,
            )


y = torch.cat(
    labels_all
).long()

z = torch.cat(
    global_logits_all
).float()

p0 = torch.softmax(
    z,
    dim=1,
)

rho = torch.cat(
    rho_all
).float()

a = torch.cat(
    a_all
).float()

s = torch.cat(
    s_all
).float()

u = torch.cat(
    u_all
).float()

pr = torch.cat(
    regional_prob_all
).float()


n = len(y)

if n != EXPECTED_N:
    raise RuntimeError(
        f"N={n}, expected={EXPECTED_N}."
    )

if pr.shape != (
    EXPECTED_N,
    EXPECTED_REGIONS,
    EXPECTED_CLASSES,
):
    raise RuntimeError(
        f"Regional shape={tuple(pr.shape)}"
    )


# =============================================================================
# FIXED PROPOSAL
# =============================================================================

g = p0.argmax(
    dim=1
)

g_region_index = (
    g
    .view(
        n,
        1,
        1,
    )
    .expand(
        n,
        EXPECTED_REGIONS,
        1,
    )
)

pr_g = (
    pr.gather(
        2,
        g_region_index,
    )
    .squeeze(2)
)

regional_margin = (
    pr
    - pr_g.unsqueeze(2)
)

rho_norm = (
    rho
    / (
        rho.sum(
            dim=1,
            keepdim=True,
        )
        + EPS
    )
)

S = (
    rho_norm.unsqueeze(2)
    * regional_margin
).sum(
    dim=1
)

global_mask = F.one_hot(
    g,
    num_classes=EXPECTED_CLASSES,
).bool()

S_masked = S.masked_fill(
    global_mask,
    -1e9,
)

candidate = S_masked.argmax(
    dim=1
)

candidate_score = (
    S_masked
    .gather(
        1,
        candidate.unsqueeze(1),
    )
    .squeeze(1)
)

proposal_top2 = (
    S_masked.topk(
        k=2,
        dim=1,
    ).values
)

proposal_gap = (
    proposal_top2[:, 0]
    - proposal_top2[:, 1]
)


# =============================================================================
# FEATURES
# =============================================================================

k_region_index = (
    candidate
    .view(
        n,
        1,
        1,
    )
    .expand(
        n,
        EXPECTED_REGIONS,
        1,
    )
)

pr_k = (
    pr.gather(
        2,
        k_region_index,
    )
    .squeeze(2)
)

region_features = torch.stack(
    [
        a,
        s,
        u,
        rho,
        pr_g,
        pr_k,
        pr_k - pr_g,
    ],
    dim=2,
).reshape(
    n,
    42,
)

p0_g = (
    p0.gather(
        1,
        g.unsqueeze(1),
    )
    .squeeze(1)
)

p0_k = (
    p0.gather(
        1,
        candidate.unsqueeze(1),
    )
    .squeeze(1)
)

entropy = normalized_entropy(
    p0
)

energy = -torch.logsumexp(
    z,
    dim=1,
)

mean_rho = rho.mean(
    dim=1
)

global_features = torch.stack(
    [
        p0_g,
        p0_k,
        p0_g - p0_k,
        entropy,
        energy,
        mean_rho,
        candidate_score,
        proposal_gap,
    ],
    dim=1,
)

features = torch.cat(
    [
        region_features,
        global_features,
    ],
    dim=1,
)

if features.shape != (
    EXPECTED_N,
    50,
):
    raise RuntimeError(
        f"Feature shape={tuple(features.shape)}"
    )


# =============================================================================
# HEADROOM IDENTITY ASSERTION
# =============================================================================

global_correct = (
    g == y
)

proposal_hit = (
    (~global_correct)
    & (
        candidate == y
    )
)

errors = int(
    (~global_correct).sum()
)

hits = int(
    proposal_hit.sum()
)

if errors != EXPECTED_GLOBAL_ERRORS:
    raise RuntimeError(
        f"Global errors={errors}, "
        f"expected={EXPECTED_GLOBAL_ERRORS}."
    )

if hits != EXPECTED_PROPOSAL_HITS:
    raise RuntimeError(
        f"Proposal hits={hits}, "
        f"expected={EXPECTED_PROPOSAL_HITS}."
    )


# =============================================================================
# SAVE
# =============================================================================

artifact = (
    OUT
    / "internal_val_arbitration_evidence.npz"
)

np.savez_compressed(
    artifact,

    label=y.numpy(),

    global_logits=z.numpy(),

    global_probabilities=p0.numpy(),

    global_prediction=g.numpy(),

    candidate=candidate.numpy(),

    candidate_score=(
        candidate_score.numpy()
    ),

    proposal_gap=(
        proposal_gap.numpy()
    ),

    rho=rho.numpy(),

    availability=a.numpy(),

    stability=s.numpy(),

    usefulness=u.numpy(),

    regional_probabilities=(
        pr.numpy()
    ),

    features_50=features.numpy(),
)


summary = {
    "sample_count": EXPECTED_N,

    "official_test_used": False,

    "global_checkpoint": str(
        GLOBAL_CKPT
    ),

    "global_checkpoint_sha256": (
        sha256_file(
            GLOBAL_CKPT
        )
    ),

    "global_epoch": (
        global_epoch
    ),

    "crrf_checkpoint": str(
        CRRF_CKPT
    ),

    "crrf_checkpoint_sha256": (
        sha256_file(
            CRRF_CKPT
        )
    ),

    "crrf_epoch": (
        crrf_epoch
    ),

    "global_errors": (
        errors
    ),

    "proposal_hits": (
        hits
    ),

    "proposal_headroom_pp": float(
        100.0
        * hits
        / EXPECTED_N
    ),

    "artifact": str(
        artifact
    ),

    "artifact_sha256": (
        sha256_file(
            artifact
        )
    ),
}


summary_path = (
    OUT
    / "internal_val_evidence_summary.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)


print()
print("=" * 100)
print(
    "INTERNAL-VALIDATION ARBITRATION EVIDENCE"
)
print("=" * 100)

print(
    "N                    :",
    EXPECTED_N,
)

print(
    "Global errors        :",
    errors,
)

print(
    "Proposal hits        :",
    hits,
)

print(
    "Proposal headroom    :",
    f"{100*hits/EXPECTED_N:+.4f} pp"
)

print(
    "Feature shape        :",
    tuple(
        features.shape
    ),
)

print(
    "Headroom identity    : PASS"
)

print(
    "Official RAF test    : NO"
)

print(
    "Saved:",
    artifact
)

print("=" * 100)
