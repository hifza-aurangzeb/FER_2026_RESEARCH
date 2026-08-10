from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path("/home/hifza/RRL_FER")

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

import crrf_hn_long_horizon as lh

from rrlfer.data.loader_factory import (
    build_locked_evaluation_loader,
)

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)

from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


# =============================================================================
# LOCKED CONFIG
# =============================================================================

AUDIT_ROOT = (
    ROOT
    / "audits/architecture_v11/"
      "crossfit_arbitration_s42"
)

FOLDS_ROOT = (
    AUDIT_ROOT
    / "folds"
)

EXPERTS_ROOT = (
    AUDIT_ROOT
    / "experts"
)

OUT = (
    AUDIT_ROOT
    / "oof_evidence"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device("cuda:0")

NUM_FOLDS = 4
NUM_CLASSES = 7
NUM_REGIONS = 6

EXPECTED_TOTAL_N = 10429

EXPECTED_GLOBAL_EPOCH = 35
EXPECTED_CRRF_EPOCH = 82

HEADROOM_LOW_PP = 2.50
HEADROOM_HIGH_PP = 4.50

HIT_RATE_LOW = 0.25
HIT_RATE_HIGH = 0.45

EPS = 1e-12


# =============================================================================
# UTILITIES
# =============================================================================

def load_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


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
        / np.log(NUM_CLASSES)
    )


# =============================================================================
# OUTPUT STORES
# =============================================================================

all_sample_index = []
all_fold_id = []
all_label = []

all_global_logits = []
all_global_prob = []
all_global_pred = []

all_candidate = []
all_candidate_score = []
all_proposal_gap = []

all_rho = []
all_a = []
all_s = []
all_u = []
all_regional_prob = []

all_features = []
all_outcome = []

fold_reports = {}


# =============================================================================
# FOLDS
# =============================================================================

for fold_id in range(
    1,
    NUM_FOLDS + 1,
):

    print()
    print("=" * 110)
    print(
        f"OOF EXTRACTION — FOLD {fold_id}"
    )
    print("=" * 110)

    fold_dir = (
        FOLDS_ROOT
        / f"fold_{fold_id}"
    )

    expert_dir = (
        EXPERTS_ROOT
        / f"fold_{fold_id}"
    )

    holdout = [
        int(x)
        for x in load_json(
            fold_dir
            / "holdout_indices.json"
        )
    ]

    # -------------------------------------------------------------------------
    # Checkpoints
    # -------------------------------------------------------------------------

    global_ckpt_path = (
        expert_dir
        / "global/F00/checkpoints/"
          "last_checkpoint.pth"
    )

    crrf_ckpt_path = (
        expert_dir
        / "crrf/checkpoints/"
          "last_checkpoint.pth"
    )

    if not global_ckpt_path.is_file():
        raise RuntimeError(
            f"Fold {fold_id}: global checkpoint missing."
        )

    if not crrf_ckpt_path.is_file():
        raise RuntimeError(
            f"Fold {fold_id}: CRRF checkpoint missing."
        )

    global_ckpt = torch.load(
        global_ckpt_path,
        map_location="cpu",
    )

    crrf_ckpt = torch.load(
        crrf_ckpt_path,
        map_location="cpu",
    )

    global_epoch = (
        int(
            global_ckpt["epoch"]
        )
        + 1
    )

    crrf_epoch = (
        int(
            crrf_ckpt["epoch"]
        )
        + 1
    )

    if global_epoch != EXPECTED_GLOBAL_EPOCH:
        raise RuntimeError(
            f"Fold {fold_id}: "
            f"global epoch={global_epoch}."
        )

    if crrf_epoch != EXPECTED_CRRF_EPOCH:
        raise RuntimeError(
            f"Fold {fold_id}: "
            f"CRRF epoch={crrf_epoch}."
        )

    # -------------------------------------------------------------------------
    # Evaluation loader: HOLDOUT ONLY
    # -------------------------------------------------------------------------

    recipe = get_frozen_training_recipe(
        "rafdb"
    )

    loader, dataset, resolved_indices = (
        build_locked_evaluation_loader(
            protocol_key=(
                recipe.protocol_key
            ),

            split=(
                recipe.train_split
            ),

            batch_size=64,

            workers=2,

            seed=42,

            indices=holdout,

            pin_memory=True,
        )
    )

    resolved_indices = [
        int(x)
        for x in resolved_indices
    ]

    if resolved_indices != holdout:
        raise RuntimeError(
            f"Fold {fold_id}: "
            "holdout index order changed."
        )

    # -------------------------------------------------------------------------
    # Global expert
    # -------------------------------------------------------------------------

    global_model = (
        lh.build_eval_model(
            "F00",
            global_ckpt,
            DEVICE,
        )
    )

    global_model.eval()

    lh.force_landmark_eval(
        global_model,
        crrf=False,
    )

    # -------------------------------------------------------------------------
    # CRRF expert
    # -------------------------------------------------------------------------

    crrf_cfg = (
        crrf_ckpt[
            "config"
        ]
    )

    crrf_model, _ = (
        build_locked_rrl_poster(
            num_classes=NUM_CLASSES,

            device=DEVICE,

            crrf_enabled=True,

            initial_residual_scale=float(
                crrf_cfg[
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
            f"Fold {fold_id}: "
            "unexpected CRRF tensors: "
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
            f"Fold {fold_id}: "
            "unexpected missing tensors: "
            f"{incompatible.missing_keys}"
        )

    crrf_model.eval()

    # -------------------------------------------------------------------------
    # Fold stores
    # -------------------------------------------------------------------------

    fold_labels = []

    fold_global_logits = []
    fold_global_prob = []

    fold_rho = []
    fold_a = []
    fold_s = []
    fold_u = []

    fold_region_prob = []

    # -------------------------------------------------------------------------
    # Inference
    # -------------------------------------------------------------------------

    with torch.inference_mode():

        for batch_index, batch in enumerate(
            loader,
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

            # ================================================================
            # Independent global F00 expert
            # ================================================================

            global_logits = (
                global_model(
                    image
                )
            )

            global_prob = (
                torch.softmax(
                    global_logits,
                    dim=-1,
                )
            )

            # ================================================================
            # CRRF expert
            # ================================================================

            crrf_out = (
                crrf_model(
                    image,

                    face_support=support,

                    enable_crrf=True,

                    enable_classification_fusion=False,

                    enable_decision_rectifier=True,

                    detach_reliability_for_fusion=True,
                )
            )

            if crrf_out.crrf is None:
                raise RuntimeError(
                    f"Fold {fold_id}: CRRF state absent."
                )

            if crrf_out.rectifier is None:
                raise RuntimeError(
                    f"Fold {fold_id}: rectifier state absent."
                )

            factors = (
                crrf_out
                .crrf
                .reliability_factors
            )

            region_prob = (
                crrf_out
                .rectifier
                .regional_probabilities
            )

            rho = (
                crrf_out
                .crrf
                .effective_reliability
            )

            if tuple(
                region_prob.shape[1:]
            ) != (
                NUM_REGIONS,
                NUM_CLASSES,
            ):
                raise RuntimeError(
                    f"Fold {fold_id}: "
                    f"regional probability shape="
                    f"{tuple(region_prob.shape)}"
                )

            fold_labels.append(
                labels.cpu()
            )

            fold_global_logits.append(
                global_logits.cpu()
            )

            fold_global_prob.append(
                global_prob.cpu()
            )

            fold_rho.append(
                rho.cpu()
            )

            fold_a.append(
                factors
                .availability
                .cpu()
            )

            fold_s.append(
                factors
                .stability
                .cpu()
            )

            fold_u.append(
                factors
                .usefulness
                .cpu()
            )

            fold_region_prob.append(
                region_prob.cpu()
            )

            if (
                batch_index == 1
                or batch_index % 10 == 0
            ):
                print(
                    f"[FOLD {fold_id}] "
                    f"batch={batch_index}/"
                    f"{len(loader)}",
                    flush=True,
                )

    # -------------------------------------------------------------------------
    # Concatenate
    # -------------------------------------------------------------------------

    y = torch.cat(
        fold_labels
    ).long()

    z = torch.cat(
        fold_global_logits
    ).float()

    p0 = torch.cat(
        fold_global_prob
    ).float()

    rho = torch.cat(
        fold_rho
    ).float()

    a = torch.cat(
        fold_a
    ).float()

    s = torch.cat(
        fold_s
    ).float()

    u = torch.cat(
        fold_u
    ).float()

    pr = torch.cat(
        fold_region_prob
    ).float()

    n = len(y)

    if n != len(holdout):
        raise RuntimeError(
            f"Fold {fold_id}: "
            f"N={n}, expected={len(holdout)}."
        )

    # -------------------------------------------------------------------------
    # Fixed CRRF proposal
    # -------------------------------------------------------------------------

    g = p0.argmax(
        dim=1
    )

    g_index = (
        g
        .view(
            n,
            1,
            1,
        )
        .expand(
            n,
            NUM_REGIONS,
            1,
        )
    )

    p_region_g = (
        pr
        .gather(
            2,
            g_index,
        )
        .squeeze(2)
    )

    regional_margin = (
        pr
        - p_region_g.unsqueeze(2)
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

    global_mask = (
        torch.nn.functional.one_hot(
            g,
            num_classes=NUM_CLASSES,
        )
        .bool()
    )

    S_masked = (
        S.masked_fill(
            global_mask,
            -1e9,
        )
    )

    candidate = (
        S_masked.argmax(
            dim=1
        )
    )

    candidate_score = (
        S_masked
        .gather(
            1,
            candidate.unsqueeze(1),
        )
        .squeeze(1)
    )

    top2_proposals = (
        S_masked.topk(
            k=2,
            dim=1,
        ).values
    )

    proposal_gap = (
        top2_proposals[:, 0]
        - top2_proposals[:, 1]
    )

    # -------------------------------------------------------------------------
    # Outcome
    #
    # 0 = B beneficial
    # 1 = N neutral wrong->wrong
    # 2 = H harmful because global was correct
    # -------------------------------------------------------------------------

    global_correct = (
        g == y
    )

    proposal_correct = (
        candidate == y
    )

    beneficial = (
        (~global_correct)
        & proposal_correct
    )

    neutral = (
        (~global_correct)
        & (~proposal_correct)
    )

    harmful = (
        global_correct
    )

    outcome = torch.empty(
        n,
        dtype=torch.long,
    )

    outcome[
        beneficial
    ] = 0

    outcome[
        neutral
    ] = 1

    outcome[
        harmful
    ] = 2

    # -------------------------------------------------------------------------
    # 50-dimensional fixed arbitration evidence
    # -------------------------------------------------------------------------

    g_region_index = (
        g
        .view(
            n,
            1,
            1,
        )
        .expand(
            n,
            NUM_REGIONS,
            1,
        )
    )

    k_region_index = (
        candidate
        .view(
            n,
            1,
            1,
        )
        .expand(
            n,
            NUM_REGIONS,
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

    pr_k = (
        pr.gather(
            2,
            k_region_index,
        )
        .squeeze(2)
    )

    # Six regions × seven values.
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

    # Higher/less-negative energy corresponds
    # to weaker global logit evidence.
    energy = (
        -torch.logsumexp(
            z,
            dim=1,
        )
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
        n,
        50,
    ):
        raise RuntimeError(
            f"Fold {fold_id}: "
            f"feature shape={tuple(features.shape)}"
        )

    # -------------------------------------------------------------------------
    # Fold report
    # -------------------------------------------------------------------------

    errors = int(
        (~global_correct).sum()
    )

    hits = int(
        beneficial.sum()
    )

    global_accuracy = float(
        global_correct
        .float()
        .mean()
    )

    headroom_pp = float(
        100.0
        * hits
        / n
    )

    conditional_hit_rate = (
        float(
            hits
            / errors
        )
        if errors
        else 0.0
    )

    fold_reports[
        str(fold_id)
    ] = {
        "n": n,

        "global_accuracy": (
            global_accuracy
        ),

        "global_errors": (
            errors
        ),

        "proposal_hits": (
            hits
        ),

        "proposal_headroom_pp": (
            headroom_pp
        ),

        "proposal_hit_rate_given_error": (
            conditional_hit_rate
        ),

        "B": int(
            beneficial.sum()
        ),

        "N": int(
            neutral.sum()
        ),

        "H": int(
            harmful.sum()
        ),

        "global_checkpoint": str(
            global_ckpt_path
        ),

        "global_checkpoint_sha256": (
            sha256_file(
                global_ckpt_path
            )
        ),

        "crrf_checkpoint": str(
            crrf_ckpt_path
        ),

        "crrf_checkpoint_sha256": (
            sha256_file(
                crrf_ckpt_path
            )
        ),
    }

    print(
        f"Fold {fold_id}: "
        f"N={n} "
        f"global_acc="
        f"{100*global_accuracy:.4f}% "
        f"errors={errors} "
        f"hits={hits} "
        f"headroom="
        f"{headroom_pp:+.4f} pp "
        f"hit|error="
        f"{100*conditional_hit_rate:.2f}%"
    )

    # -------------------------------------------------------------------------
    # Save fold evidence
    # -------------------------------------------------------------------------

    fold_path = (
        OUT
        / f"fold_{fold_id}_oof.npz"
    )

    np.savez_compressed(
        fold_path,

        sample_index=np.asarray(
            holdout,
            dtype=np.int64,
        ),

        fold_id=np.full(
            n,
            fold_id,
            dtype=np.int64,
        ),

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

        outcome=(
            outcome.numpy()
        ),

        features_50=(
            features.numpy()
        ),
    )

    # Global stores.
    all_sample_index.extend(
        holdout
    )

    all_fold_id.append(
        torch.full(
            (n,),
            fold_id,
            dtype=torch.long,
        )
    )

    all_label.append(y)

    all_global_logits.append(z)
    all_global_prob.append(p0)
    all_global_pred.append(g)

    all_candidate.append(
        candidate
    )

    all_candidate_score.append(
        candidate_score
    )

    all_proposal_gap.append(
        proposal_gap
    )

    all_rho.append(rho)
    all_a.append(a)
    all_s.append(s)
    all_u.append(u)

    all_regional_prob.append(
        pr
    )

    all_features.append(
        features
    )

    all_outcome.append(
        outcome
    )

    del global_model
    del crrf_model

    torch.cuda.empty_cache()


# =============================================================================
# POOLED OOF EVIDENCE
# =============================================================================

sample_index = np.asarray(
    all_sample_index,
    dtype=np.int64,
)

fold_id_array = torch.cat(
    all_fold_id
).numpy()

y = torch.cat(
    all_label
)

z = torch.cat(
    all_global_logits
)

p0 = torch.cat(
    all_global_prob
)

g = torch.cat(
    all_global_pred
)

candidate = torch.cat(
    all_candidate
)

candidate_score = torch.cat(
    all_candidate_score
)

proposal_gap = torch.cat(
    all_proposal_gap
)

rho = torch.cat(
    all_rho
)

a = torch.cat(
    all_a
)

s = torch.cat(
    all_s
)

u = torch.cat(
    all_u
)

pr = torch.cat(
    all_regional_prob
)

features = torch.cat(
    all_features
)

outcome = torch.cat(
    all_outcome
)


if len(y) != EXPECTED_TOTAL_N:
    raise RuntimeError(
        f"OOF total N={len(y)}, "
        f"expected={EXPECTED_TOTAL_N}."
    )


if len(
    set(
        sample_index.tolist()
    )
) != EXPECTED_TOTAL_N:
    raise RuntimeError(
        "OOF sample identities overlap."
    )


manifest = load_json(
    FOLDS_ROOT
    / "crossfit_fold_manifest.json"
)

locked_ids = set()

for fold in range(
    1,
    NUM_FOLDS + 1,
):
    locked_ids.update(
        load_json(
            FOLDS_ROOT
            / f"fold_{fold}/"
              "holdout_indices.json"
        )
    )


if set(
    sample_index.tolist()
) != locked_ids:
    raise RuntimeError(
        "OOF identities do not match "
        "the frozen fold partition."
    )


global_correct = (
    g == y
)

proposal_correct = (
    candidate == y
)

beneficial = (
    (~global_correct)
    & proposal_correct
)

errors = int(
    (~global_correct).sum()
)

hits = int(
    beneficial.sum()
)

global_accuracy = float(
    global_correct
    .float()
    .mean()
)

headroom_pp = float(
    100.0
    * hits
    / EXPECTED_TOTAL_N
)

conditional_hit_rate = float(
    hits / errors
)


headroom_pass = bool(
    HEADROOM_LOW_PP
    <= headroom_pp
    <= HEADROOM_HIGH_PP
)

hit_rate_pass = bool(
    HIT_RATE_LOW
    <= conditional_hit_rate
    <= HIT_RATE_HIGH
)

representativeness_pass = bool(
    headroom_pass
    and hit_rate_pass
)


# =============================================================================
# SAVE POOLED ARTIFACT
# =============================================================================

pooled_path = (
    OUT
    / "oof_arbitration_evidence_all.npz"
)

np.savez_compressed(
    pooled_path,

    sample_index=sample_index,

    fold_id=fold_id_array,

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

    outcome=outcome.numpy(),

    features_50=features.numpy(),
)


result = {
    "audit": (
        "Cross-Fitted OOF Arbitration "
        "Evidence Representativeness"
    ),

    "official_test_used": False,

    "sample_count": (
        EXPECTED_TOTAL_N
    ),

    "fold_count": (
        NUM_FOLDS
    ),

    "global_fixed_epoch": (
        EXPECTED_GLOBAL_EPOCH
    ),

    "crrf_fixed_epoch": (
        EXPECTED_CRRF_EPOCH
    ),

    "fold_reports": (
        fold_reports
    ),

    "pooled": {
        "global_accuracy": (
            global_accuracy
        ),

        "global_errors": (
            errors
        ),

        "proposal_hits": (
            hits
        ),

        "proposal_headroom_pp": (
            headroom_pp
        ),

        "proposal_hit_rate_given_error": (
            conditional_hit_rate
        ),

        "B": int(
            (outcome == 0).sum()
        ),

        "N": int(
            (outcome == 1).sum()
        ),

        "H": int(
            (outcome == 2).sum()
        ),
    },

    "sanity_contract": {
        "headroom_window_pp": [
            HEADROOM_LOW_PP,
            HEADROOM_HIGH_PP,
        ],

        "conditional_hit_rate_window": [
            HIT_RATE_LOW,
            HIT_RATE_HIGH,
        ],

        "headroom_pass": (
            headroom_pass
        ),

        "conditional_hit_rate_pass": (
            hit_rate_pass
        ),

        "representativeness_pass": (
            representativeness_pass
        ),
    },

    "pooled_artifact": {
        "path": str(
            pooled_path
        ),

        "sha256": (
            sha256_file(
                pooled_path
            )
        ),
    },
}


result_path = (
    OUT
    / "oof_representativeness_result.json"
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
print("=" * 110)
print(
    "CROSS-FITTED OOF REPRESENTATIVENESS"
)
print("=" * 110)

for fold, row in (
    fold_reports.items()
):
    print(
        f"Fold {fold}: "
        f"N={row['n']:4d} "
        f"Acc={100*row['global_accuracy']:7.3f}% "
        f"Err={row['global_errors']:4d} "
        f"B={row['proposal_hits']:3d} "
        f"H={row['proposal_headroom_pp']:+.4f} pp "
        f"Hit|Err="
        f"{100*row['proposal_hit_rate_given_error']:6.2f}%"
    )

print("-" * 110)

print(
    "POOLED GLOBAL ACC       :",
    f"{100*global_accuracy:.4f}%"
)

print(
    "POOLED GLOBAL ERRORS    :",
    errors,
)

print(
    "POOLED BENEFICIAL B     :",
    hits,
)

print(
    "POOLED HEADROOM         :",
    f"{headroom_pp:+.4f} pp"
)

print(
    "POOLED HIT RATE | ERROR :",
    f"{100*conditional_hit_rate:.4f}%"
)

print()
print(
    "HEADROOM WINDOW         :",
    f"[{HEADROOM_LOW_PP:.2f}, "
    f"{HEADROOM_HIGH_PP:.2f}] pp"
)

print(
    "HEADROOM PASS           :",
    headroom_pass,
)

print(
    "HIT-RATE WINDOW         :",
    f"[{100*HIT_RATE_LOW:.1f}%, "
    f"{100*HIT_RATE_HIGH:.1f}%]"
)

print(
    "HIT-RATE PASS           :",
    hit_rate_pass,
)

print()
print(
    "OOF REPRESENTATIVENESS  :",
    (
        "PASS"
        if representativeness_pass
        else "FAIL"
    )
)

print(
    "ARBITER TRAINING        :",
    (
        "AUTHORIZED"
        if representativeness_pass
        else "NOT AUTHORIZED"
    )
)

print(
    "Official RAF-DB test    : NO"
)

print()
print(
    "Saved:",
    result_path
)

print("=" * 110)


if not representativeness_pass:
    raise SystemExit(2)
