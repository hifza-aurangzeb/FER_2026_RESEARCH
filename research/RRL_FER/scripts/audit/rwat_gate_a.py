from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scipy.stats import rankdata
from sklearn.metrics import f1_score
from torch.utils.data import Subset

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

ROOT = Path("/home/hifza/RRL_FER")

OUT = (
    ROOT
    / "audits/architecture_v11/rwat_gate_a_s42"
)
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")

SEED = 42
NUM_CLASSES = 7
NUM_REGIONS = 6
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20260809
EPS = 1e-12

EXPECTED_TRAIN_N = 10429
EXPECTED_VAL_N = 1842
EXPECTED_GLOBAL_HN_ACTIVE = 1567

E82_CKPT = (
    ROOT
    / "audits/architecture_v11/"
      "v23_effectiveness_seed42/"
      "rrlp_v23_s42_e200/"
      "checkpoints/best_accuracy.pth"
)

EXPECTED_E82_SHA256 = (
    "f8cc32b90a4881eea7243a440b241c8d"
    "0b09011d5f8f84bcf7bfb8d92d91f838"
)

FROZEN_MAP = (
    ROOT
    / "audits/architecture_v11/frcpt_gate_b/"
      "frcpt_frozen_teacher_map_e82_s42_v2.json"
)

EXPECTED_MAP_SHA256 = (
    "28683c17662455ced22013cf60710e3b"
    "8449f00d269700b1055fd881ec6ffbc0"
)

GATEB_ROOT = (
    ROOT
    / "audits/architecture_v11/frcpt_gate_b/"
      "gate_b_40e_s42_v1"
)

EXPECTED_C0_VAL_CORRECT = 1649
EXPECTED_C1_VAL_CORRECT = 1658

EXPECTED_GLOBAL_HN_TRUE_HIST = [
    173, 152, 165, 447, 195, 218, 217,
]

EXPECTED_GLOBAL_HN_CANDIDATE_HIST = [
    269, 261, 275, 45, 334, 201, 182,
]


# =============================================================================
# BASIC UTILITIES
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile_ci(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise RuntimeError("No finite bootstrap statistics.")

    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    x = x - x.mean()
    y = y - y.mean()

    denom = np.sqrt(
        np.square(x).sum()
        * np.square(y).sum()
    )

    if denom <= EPS:
        return np.nan

    return float((x * y).sum() / denom)


def spearman(x, y):
    return pearson(
        rankdata(np.asarray(x), method="average"),
        rankdata(np.asarray(y), method="average"),
    )


def residualize_rank(target_rank, control_rank):
    y = np.asarray(target_rank, dtype=np.float64)
    x = np.asarray(control_rank, dtype=np.float64)

    X = np.column_stack(
        [
            np.ones(len(x), dtype=np.float64),
            x,
        ]
    )

    beta, *_ = np.linalg.lstsq(
        X,
        y,
        rcond=None,
    )

    return y - X @ beta


def partial_spearman(x, y, control):
    rx = rankdata(
        np.asarray(x),
        method="average",
    )
    ry = rankdata(
        np.asarray(y),
        method="average",
    )
    rz = rankdata(
        np.asarray(control),
        method="average",
    )

    ex = residualize_rank(rx, rz)
    ey = residualize_rank(ry, rz)

    return pearson(ex, ey)


def helped_du_difference(du, gain):
    du = np.asarray(du, dtype=np.float64)
    gain = np.asarray(gain, dtype=np.float64)

    helped = gain > 0.0

    if not helped.any() or helped.all():
        return np.nan

    return float(
        du[helped].mean()
        - du[~helped].mean()
    )


def bootstrap_report(
    *,
    arrays,
    statistic,
    seed_offset,
):
    arrays = [
        np.asarray(x)
        for x in arrays
    ]

    n = len(arrays[0])

    if any(len(x) != n for x in arrays):
        raise RuntimeError(
            "Bootstrap array length mismatch."
        )

    point = float(
        statistic(*arrays)
    )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
        + int(seed_offset)
    )

    samples = np.empty(
        BOOTSTRAPS,
        dtype=np.float64,
    )

    for b in range(BOOTSTRAPS):
        index = rng.integers(
            0,
            n,
            size=n,
        )

        samples[b] = statistic(
            *[
                x[index]
                for x in arrays
            ]
        )

    return {
        "estimate": point,
        "ci95": percentile_ci(samples),
        "bootstrap_replicates": BOOTSTRAPS,
    }


def summary_vector(x):
    x = np.asarray(x, dtype=np.float64)

    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "minimum": float(x.min()),
        "q05": float(np.quantile(x, 0.05)),
        "q25": float(np.quantile(x, 0.25)),
        "median": float(np.quantile(x, 0.50)),
        "q75": float(np.quantile(x, 0.75)),
        "q95": float(np.quantile(x, 0.95)),
        "maximum": float(x.max()),
    }


# =============================================================================
# CHECKPOINT DISCOVERY
# =============================================================================

def checkpoint_arm(checkpoint):
    objects = [
        checkpoint.get("provenance", {}),
        checkpoint.get("config", {}),
        checkpoint,
    ]

    for obj in objects:
        if not isinstance(obj, dict):
            continue

        for key in (
            "arm",
            "pairwise_arm",
            "gate_b_arm",
        ):
            if key in obj:
                return str(
                    obj[key]
                ).strip().lower()

    return None


def checkpoint_epoch(checkpoint):
    if "epoch" not in checkpoint:
        return None

    return int(checkpoint["epoch"]) + 1


def discover_gateb_checkpoint(arm):
    if not GATEB_ROOT.is_dir():
        raise FileNotFoundError(
            f"Missing Gate-B root: {GATEB_ROOT}"
        )

    matches = []

    for path in GATEB_ROOT.rglob("*.pth"):
        name = path.name.lower()

        # Avoid loading every intermediate checkpoint if many exist.
        if (
            "040" not in name
            and "last" not in name
        ):
            continue

        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
            )
        except Exception:
            continue

        if (
            checkpoint.get("architecture")
            != "RRL-P-F-RCPT-GateB"
        ):
            continue

        if checkpoint_epoch(checkpoint) != 40:
            continue

        if checkpoint_arm(checkpoint) != arm:
            continue

        matches.append(
            (path, checkpoint)
        )

    if not matches:
        raise RuntimeError(
            f"No epoch-40 Gate-B checkpoint "
            f"found for arm={arm} under {GATEB_ROOT}"
        )

    def priority(item):
        name = item[0].name.lower()

        if name == "epoch_040.pth":
            return 0

        if "epoch_040" in name:
            return 1

        if "040" in name:
            return 2

        if "last" in name:
            return 3

        return 4

    matches.sort(
        key=lambda x: (
            priority(x),
            str(x[0]),
        )
    )

    best_priority = priority(
        matches[0]
    )

    best = [
        item
        for item in matches
        if priority(item) == best_priority
    ]

    if len(best) != 1:
        text = "\n".join(
            str(path)
            for path, _ in best
        )

        raise RuntimeError(
            "Ambiguous Gate-B checkpoint discovery:\n"
            + text
        )

    return best[0]


# =============================================================================
# MODEL / DATA HELPERS
# =============================================================================

def build_model(
    *,
    state,
    initial_residual_scale,
    rectifier,
):
    model, _ = build_locked_rrl_poster(
        num_classes=NUM_CLASSES,
        device=DEVICE,
        crrf_enabled=True,
        initial_residual_scale=float(
            initial_residual_scale
        ),
        classification_fusion_enabled=False,
        decision_rectifier_enabled=bool(
            rectifier
        ),
    )

    incompatible = model.load_state_dict(
        state,
        strict=False,
    )

    missing = list(
        incompatible.missing_keys
    )
    unexpected = list(
        incompatible.unexpected_keys
    )

    if rectifier:
        allowed_missing = (
            [],
            ["rectifier.outcome_prior"],
        )

        if (
            missing not in allowed_missing
            or unexpected
        ):
            raise RuntimeError(
                "Teacher checkpoint/source mismatch: "
                f"missing={missing}, "
                f"unexpected={unexpected}"
            )
    else:
        if missing or unexpected:
            raise RuntimeError(
                "Gate-B checkpoint/source mismatch: "
                f"missing={missing}, "
                f"unexpected={unexpected}"
            )

    model.eval()
    return model


def base_index_map(dataset):
    current = dataset

    while isinstance(
        current,
        Subset,
    ):
        current = current.dataset

    if not hasattr(
        current,
        "records",
    ):
        raise RuntimeError(
            "Dataset has no manifest records."
        )

    mapping = {}

    for index, record in enumerate(
        current.records
    ):
        sample_id = str(
            record.sample_id
        )

        if sample_id in mapping:
            raise RuntimeError(
                f"Duplicate sample_id={sample_id}"
            )

        mapping[
            sample_id
        ] = int(index)

    return mapping


def protected_global_forward(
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

    if output.rectifier is not None:
        raise RuntimeError(
            "Rectifier unexpectedly active "
            "for Gate-B global model."
        )

    if not torch.equal(
        output.logits,
        output.baseline_logits,
    ):
        raise RuntimeError(
            "Protected-global identity violation."
        )

    return output.baseline_logits


def ambiguity_from_probabilities(
    probabilities,
):
    values = probabilities.topk(
        2,
        dim=1,
    ).values

    return (
        1.0
        - (
            values[:, 0]
            - values[:, 1]
        )
    )


def usefulness_disagreement(
    regional_probabilities,
    usefulness,
):
    pr = regional_probabilities.clamp_min(
        EPS
    )

    u = usefulness.clamp_min(
        0.0
    )

    mass = u.sum(
        dim=1,
        keepdim=True,
    )

    uniform = torch.full_like(
        u,
        1.0 / float(NUM_REGIONS),
    )

    ubar = torch.where(
        mass > EPS,
        u / mass.clamp_min(EPS),
        uniform,
    )

    q = (
        ubar.unsqueeze(-1)
        * pr
    ).sum(
        dim=1
    )

    q = q.clamp_min(EPS)

    mixture = (
        0.5
        * (
            pr
            + q.unsqueeze(1)
        )
    ).clamp_min(EPS)

    kl_region = (
        pr
        * (
            pr.log()
            - mixture.log()
        )
    ).sum(
        dim=-1
    )

    q_expanded = q.unsqueeze(1).expand_as(
        pr
    )

    kl_consensus = (
        q_expanded
        * (
            q_expanded.log()
            - mixture.log()
        )
    ).sum(
        dim=-1
    )

    js = 0.5 * (
        kl_region
        + kl_consensus
    )

    return (
        ubar
        * js
    ).sum(
        dim=1
    )


def collect_domain(
    *,
    loader,
    dataset,
    teacher,
    c0,
    c1,
    name,
):
    id_to_index = base_index_map(
        dataset
    )

    sample_ids = []
    dataset_indices = []

    labels_store = []

    teacher_p0_store = []
    regional_store = []
    usefulness_store = []
    du_store = []
    a_teacher_store = []
    u_std_store = []

    c0_p_store = []
    c1_p_store = []
    a_c0_store = []
    c0_nll_store = []
    c1_nll_store = []

    with torch.inference_mode():

        for batch_number, batch in enumerate(
            loader,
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

            # -------------------------------------------------------------
            # Frozen e82 evidence source.
            # -------------------------------------------------------------
            teacher_output = teacher(
                image,
                face_support=support,
                enable_crrf=True,
                enable_classification_fusion=False,
                enable_decision_rectifier=True,
                detach_reliability_for_fusion=True,
            )

            if teacher_output.crrf is None:
                raise RuntimeError(
                    "Teacher CRRF output absent."
                )

            if teacher_output.rectifier is None:
                raise RuntimeError(
                    "Teacher regional classifier absent."
                )

            teacher_logits = (
                teacher_output.baseline_logits
            )

            teacher_p0 = F.softmax(
                teacher_logits,
                dim=1,
            )

            regional = (
                teacher_output
                .rectifier
                .regional_probabilities
            )

            usefulness = (
                teacher_output
                .crrf
                .reliability_factors
                .usefulness
            )

            if tuple(
                regional.shape[1:]
            ) != (
                NUM_REGIONS,
                NUM_CLASSES,
            ):
                raise RuntimeError(
                    "Unexpected regional probability shape: "
                    f"{tuple(regional.shape)}"
                )

            if usefulness.shape[1] != NUM_REGIONS:
                raise RuntimeError(
                    "Unexpected usefulness shape: "
                    f"{tuple(usefulness.shape)}"
                )

            du = usefulness_disagreement(
                regional,
                usefulness,
            )

            a_teacher = ambiguity_from_probabilities(
                teacher_p0
            )

            # -------------------------------------------------------------
            # Historical Gate-B treatment models.
            # -------------------------------------------------------------
            z0 = protected_global_forward(
                c0,
                image,
                support,
            )

            z1 = protected_global_forward(
                c1,
                image,
                support,
            )

            p0 = F.softmax(
                z0,
                dim=1,
            )

            p1 = F.softmax(
                z1,
                dim=1,
            )

            nll0 = F.cross_entropy(
                z0,
                labels,
                reduction="none",
            )

            nll1 = F.cross_entropy(
                z1,
                labels,
                reduction="none",
            )

            a_c0 = ambiguity_from_probabilities(
                p0
            )

            # -------------------------------------------------------------
            # Stable identity.
            # -------------------------------------------------------------
            batch_ids = [
                str(x)
                for x in batch.sample_id
            ]

            for sid in batch_ids:
                if sid not in id_to_index:
                    raise RuntimeError(
                        f"Unknown sample_id={sid}"
                    )

                sample_ids.append(
                    sid
                )

                dataset_indices.append(
                    id_to_index[sid]
                )

            labels_store.append(
                labels.cpu()
            )
            teacher_p0_store.append(
                teacher_p0.cpu()
            )
            regional_store.append(
                regional.cpu()
            )
            usefulness_store.append(
                usefulness.cpu()
            )
            du_store.append(
                du.cpu()
            )
            a_teacher_store.append(
                a_teacher.cpu()
            )
            u_std_store.append(
                usefulness.std(
                    dim=1,
                    unbiased=False,
                ).cpu()
            )

            c0_p_store.append(
                p0.cpu()
            )
            c1_p_store.append(
                p1.cpu()
            )
            a_c0_store.append(
                a_c0.cpu()
            )
            c0_nll_store.append(
                nll0.cpu()
            )
            c1_nll_store.append(
                nll1.cpu()
            )

            if (
                batch_number == 1
                or batch_number % 25 == 0
                or batch_number == len(loader)
            ):
                print(
                    f"[{name}] "
                    f"batch {batch_number}/"
                    f"{len(loader)}"
                )

    if len(sample_ids) != len(
        set(sample_ids)
    ):
        raise RuntimeError(
            f"{name}: duplicate sample IDs."
        )

    return {
        "sample_id": np.asarray(
            sample_ids,
            dtype=str,
        ),
        "dataset_index": np.asarray(
            dataset_indices,
            dtype=np.int64,
        ),
        "label": torch.cat(
            labels_store
        ).numpy(),
        "teacher_p0": torch.cat(
            teacher_p0_store
        ).numpy(),
        "regional_probabilities": torch.cat(
            regional_store
        ).numpy(),
        "usefulness": torch.cat(
            usefulness_store
        ).numpy(),
        "du": torch.cat(
            du_store
        ).numpy(),
        "a_e82": torch.cat(
            a_teacher_store
        ).numpy(),
        "u_std": torch.cat(
            u_std_store
        ).numpy(),
        "c0_probabilities": torch.cat(
            c0_p_store
        ).numpy(),
        "c1_probabilities": torch.cat(
            c1_p_store
        ).numpy(),
        "a_c0": torch.cat(
            a_c0_store
        ).numpy(),
        "nll_c0": torch.cat(
            c0_nll_store
        ).numpy(),
        "nll_c1": torch.cat(
            c1_nll_store
        ).numpy(),
    }


# =============================================================================
# PROVENANCE / LOAD
# =============================================================================

if sha256_file(E82_CKPT) != EXPECTED_E82_SHA256:
    raise RuntimeError(
        "e82 checkpoint SHA mismatch."
    )

if sha256_file(FROZEN_MAP) != EXPECTED_MAP_SHA256:
    raise RuntimeError(
        "Frozen Gate-B map SHA mismatch."
    )

e82_checkpoint = torch.load(
    E82_CKPT,
    map_location="cpu",
)

if int(
    e82_checkpoint["epoch"]
) + 1 != 82:
    raise RuntimeError(
        "Teacher is not epoch 82."
    )

config = e82_checkpoint["config"]

if int(config["seed"]) != SEED:
    raise RuntimeError(
        "Teacher seed is not 42."
    )

if str(
    config["evaluation_split_override"]
) != "train":
    raise RuntimeError(
        "ABORT: official RAF test would be used."
    )

recipe = get_frozen_training_recipe(
    e82_checkpoint[
        "recipe"
    ][
        "protocol_key"
    ]
)

c0_path, c0_checkpoint = (
    discover_gateb_checkpoint(
        "control"
    )
)

c1_path, c1_checkpoint = (
    discover_gateb_checkpoint(
        "global_hn"
    )
)

print("C0 checkpoint:", c0_path)
print("C1 checkpoint:", c1_path)

teacher = build_model(
    state=e82_checkpoint[
        "student_state"
    ],
    initial_residual_scale=config[
        "initial_residual_scale"
    ],
    rectifier=True,
)

c0_model = build_model(
    state=c0_checkpoint[
        "student_state"
    ],
    initial_residual_scale=config[
        "initial_residual_scale"
    ],
    rectifier=False,
)

c1_model = build_model(
    state=c1_checkpoint[
        "student_state"
    ],
    initial_residual_scale=config[
        "initial_residual_scale"
    ],
    rectifier=False,
)


# =============================================================================
# LOCKED CLEAN LOADERS
# =============================================================================

(
    train_loader,
    train_dataset,
    train_indices,
) = build_locked_evaluation_loader(
    protocol_key=recipe.protocol_key,
    split=recipe.train_split,
    batch_size=64,
    workers=2,
    seed=SEED,
    indices=config["train_indices"],
    pin_memory=True,
)

(
    val_loader,
    val_dataset,
    val_indices,
) = build_locked_evaluation_loader(
    protocol_key=recipe.protocol_key,
    split=config[
        "evaluation_split_override"
    ],
    batch_size=64,
    workers=2,
    seed=SEED,
    indices=config[
        "evaluation_indices"
    ],
    pin_memory=True,
)

if len(train_dataset) != EXPECTED_TRAIN_N:
    raise RuntimeError(
        f"Unexpected train N={len(train_dataset)}"
    )

if len(val_dataset) != EXPECTED_VAL_N:
    raise RuntimeError(
        f"Unexpected val N={len(val_dataset)}"
    )


# =============================================================================
# COLLECT
# =============================================================================

print()
print("=" * 100)
print("COLLECT CLEAN SUBTRAIN")
print("=" * 100)

train = collect_domain(
    loader=train_loader,
    dataset=train_dataset,
    teacher=teacher,
    c0=c0_model,
    c1=c1_model,
    name="subtrain-clean",
)

print()
print("=" * 100)
print("COLLECT INTERNAL VALIDATION")
print("=" * 100)

val = collect_domain(
    loader=val_loader,
    dataset=val_dataset,
    teacher=teacher,
    c0=c0_model,
    c1=c1_model,
    name="internal-val",
)


# =============================================================================
# REPRODUCE HISTORICAL C0/C1 VAL CHECKPOINTS
# =============================================================================

y_val = val["label"]

c0_pred = val[
    "c0_probabilities"
].argmax(axis=1)

c1_pred = val[
    "c1_probabilities"
].argmax(axis=1)

c0_correct = int(
    (c0_pred == y_val).sum()
)

c1_correct = int(
    (c1_pred == y_val).sum()
)

if c0_correct != EXPECTED_C0_VAL_CORRECT:
    raise RuntimeError(
        "C0 epoch-40 reproduction failed: "
        f"correct={c0_correct}, "
        f"expected={EXPECTED_C0_VAL_CORRECT}"
    )

if c1_correct != EXPECTED_C1_VAL_CORRECT:
    raise RuntimeError(
        "C1 epoch-40 reproduction failed: "
        f"correct={c1_correct}, "
        f"expected={EXPECTED_C1_VAL_CORRECT}"
    )

c0_acc = c0_correct / EXPECTED_VAL_N
c1_acc = c1_correct / EXPECTED_VAL_N

c0_mf1 = float(
    f1_score(
        y_val,
        c0_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        average="macro",
        zero_division=0,
    )
)

c1_mf1 = float(
    f1_score(
        y_val,
        c1_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        average="macro",
        zero_division=0,
    )
)


# =============================================================================
# LOAD HISTORICAL GLOBAL-HN SUPPORT FROM THE SHA-LOCKED FROZEN MAP
#
# IMPORTANT:
# The frozen map is the source of truth for what C1 actually trained on.
# Fresh e82 reconstruction below is an integrity diagnostic only.
# =============================================================================

y_train = train["label"]

teacher_train_p0 = train[
    "teacher_p0"
]

teacher_train_pred = (
    teacher_train_p0.argmax(
        axis=1
    )
)

teacher_train_accuracy = float(
    (
        teacher_train_pred
        == y_train
    ).mean()
)

if teacher_train_accuracy != 1.0:
    raise RuntimeError(
        "e82 clean subtrain global accuracy "
        "is no longer exactly 1.0."
    )


frozen_payload = json.loads(
    FROZEN_MAP.read_text(
        encoding="utf-8"
    )
)

if int(
    frozen_payload[
        "schema_version"
    ]
) != 2:
    raise RuntimeError(
        "Expected frozen-map schema v2."
    )

if bool(
    frozen_payload[
        "official_test_used"
    ]
):
    raise RuntimeError(
        "Frozen map unexpectedly used "
        "the official test."
    )

if int(
    frozen_payload[
        "training_seed"
    ]
) != SEED:
    raise RuntimeError(
        "Frozen-map training seed mismatch."
    )

if int(
    frozen_payload[
        "checkpoint_epoch"
    ]
) != 82:
    raise RuntimeError(
        "Frozen-map teacher epoch mismatch."
    )

if (
    str(
        frozen_payload[
            "checkpoint_sha256"
        ]
    )
    != EXPECTED_E82_SHA256
):
    raise RuntimeError(
        "Frozen map points to a different "
        "e82 checkpoint."
    )


frozen_rows = (
    frozen_payload[
        "rows"
    ]
)

if len(
    frozen_rows
) != EXPECTED_TRAIN_N:
    raise RuntimeError(
        "Frozen-map row count changed: "
        f"{len(frozen_rows)}"
    )


row_by_dataset_index = {}

for row in frozen_rows:

    dataset_index = int(
        row[
            "dataset_index"
        ]
    )

    if dataset_index in row_by_dataset_index:
        raise RuntimeError(
            "Duplicate frozen-map dataset_index="
            f"{dataset_index}"
        )

    row_by_dataset_index[
        dataset_index
    ] = row


# ---------------------------------------------------------------------
# Align the historical frozen targets to the current deterministic
# clean-evaluation order using immutable base-dataset index.
# ---------------------------------------------------------------------

global_hn_active = np.zeros(
    EXPECTED_TRAIN_N,
    dtype=bool,
)

global_hn_candidate = np.empty(
    EXPECTED_TRAIN_N,
    dtype=np.int64,
)

global_hn_score = np.empty(
    EXPECTED_TRAIN_N,
    dtype=np.float64,
)

global_hn_weight = np.empty(
    EXPECTED_TRAIN_N,
    dtype=np.float64,
)

frozen_label = np.empty(
    EXPECTED_TRAIN_N,
    dtype=np.int64,
)

frozen_teacher_class = np.empty(
    EXPECTED_TRAIN_N,
    dtype=np.int64,
)


for position, dataset_index in enumerate(
    train[
        "dataset_index"
    ]
):
    dataset_index = int(
        dataset_index
    )

    if dataset_index not in row_by_dataset_index:
        raise RuntimeError(
            "Current clean subtrain contains "
            "dataset_index absent from frozen map: "
            f"{dataset_index}"
        )

    row = row_by_dataset_index[
        dataset_index
    ]

    global_hn_active[
        position
    ] = bool(
        row[
            "global_hn_active"
        ]
    )

    global_hn_candidate[
        position
    ] = int(
        row[
            "global_hn_candidate"
        ]
    )

    global_hn_score[
        position
    ] = float(
        row[
            "global_hn_strength"
        ]
    )

    global_hn_weight[
        position
    ] = float(
        row[
            "global_hn_weight"
        ]
    )

    frozen_label[
        position
    ] = int(
        row[
            "label"
        ]
    )

    frozen_teacher_class[
        position
    ] = int(
        row[
            "teacher_global_class"
        ]
    )


if not np.array_equal(
    frozen_label,
    y_train,
):
    mismatch = np.flatnonzero(
        frozen_label
        != y_train
    )

    raise RuntimeError(
        "Frozen-map label alignment failure. "
        f"mismatch_count={len(mismatch)}, "
        f"first={mismatch[:10].tolist()}"
    )


if not np.array_equal(
    frozen_teacher_class,
    teacher_train_pred,
):
    mismatch = np.flatnonzero(
        frozen_teacher_class
        != teacher_train_pred
    )

    raise RuntimeError(
        "Frozen-map teacher-class alignment failure. "
        f"mismatch_count={len(mismatch)}, "
        f"first={mismatch[:10].tolist()}"
    )


locked_active_count = int(
    global_hn_active.sum()
)

if (
    locked_active_count
    != EXPECTED_GLOBAL_HN_ACTIVE
):
    raise RuntimeError(
        "Frozen-map Global-HN active count "
        "changed: "
        f"{locked_active_count}"
    )


# Gate-B v2 contract:
# active samples have unit weight,
# inactive samples have zero weight.
if not np.all(
    global_hn_weight[
        global_hn_active
    ]
    == 1.0
):
    raise RuntimeError(
        "Frozen-map active Global-HN weights "
        "are not exactly 1."
    )

if not np.all(
    global_hn_weight[
        ~global_hn_active
    ]
    == 0.0
):
    raise RuntimeError(
        "Frozen-map inactive Global-HN weights "
        "are not exactly 0."
    )


# ---------------------------------------------------------------------
# Historical map histograms — these are authoritative.
# ---------------------------------------------------------------------

true_hist = np.bincount(
    y_train[
        global_hn_active
    ],
    minlength=NUM_CLASSES,
).tolist()

candidate_hist = np.bincount(
    global_hn_candidate[
        global_hn_active
    ],
    minlength=NUM_CLASSES,
).tolist()


if (
    true_hist
    != EXPECTED_GLOBAL_HN_TRUE_HIST
):
    raise RuntimeError(
        "LOCKED Global-HN true-label "
        "histogram mismatch.\n"
        f"actual={true_hist}\n"
        f"expected="
        f"{EXPECTED_GLOBAL_HN_TRUE_HIST}"
    )


if (
    candidate_hist
    != EXPECTED_GLOBAL_HN_CANDIDATE_HIST
):
    raise RuntimeError(
        "LOCKED Global-HN candidate "
        "histogram mismatch.\n"
        f"actual={candidate_hist}\n"
        f"expected="
        f"{EXPECTED_GLOBAL_HN_CANDIDATE_HIST}"
    )


summary_hist = [
    int(
        frozen_payload[
            "summary"
        ][
            "global_hn_candidate_histogram"
        ][
            str(k)
        ]
    )
    for k in range(
        NUM_CLASSES
    )
]

if (
    summary_hist
    != candidate_hist
):
    raise RuntimeError(
        "Frozen-map row histogram does not "
        "match frozen-map summary.\n"
        f"rows={candidate_hist}\n"
        f"summary={summary_hist}"
    )


# =============================================================================
# INDEPENDENT E82 RECONSTRUCTION — DIAGNOSTIC ONLY
#
# This is NOT allowed to redefine historical Gate-B supervision.
# =============================================================================

reconstructed_negative_prob = (
    teacher_train_p0.copy()
)

reconstructed_negative_prob[
    np.arange(
        EXPECTED_TRAIN_N
    ),
    y_train,
] = -np.inf


reconstructed_candidate = (
    reconstructed_negative_prob.argmax(
        axis=1
    )
)

reconstructed_score = (
    reconstructed_negative_prob[
        np.arange(
            EXPECTED_TRAIN_N
        ),
        reconstructed_candidate,
    ]
)


reconstructed_order = np.argsort(
    -reconstructed_score,
    kind="mergesort",
)

reconstructed_active_position = (
    reconstructed_order[
        :EXPECTED_GLOBAL_HN_ACTIVE
    ]
)

reconstructed_next_position = (
    reconstructed_order[
        EXPECTED_GLOBAL_HN_ACTIVE
    ]
)

boundary_gap = float(
    reconstructed_score[
        reconstructed_active_position[-1]
    ]
    - reconstructed_score[
        reconstructed_next_position
    ]
)


reconstructed_active = np.zeros(
    EXPECTED_TRAIN_N,
    dtype=bool,
)

reconstructed_active[
    reconstructed_active_position
] = True


active_identity_mismatch = np.flatnonzero(
    reconstructed_active
    != global_hn_active
)

active_identity_mismatch_count = int(
    len(
        active_identity_mismatch
    )
)


# ---------------------------------------------------------------------
# Fresh top-M support reconstruction is DIAGNOSTIC ONLY.
#
# The SHA-locked frozen map is the authoritative record of the treatment
# actually received by historical C1. A later floating-point reconstruction
# is not allowed to redefine those historical targets.
#
# Domain V — the only domain that decides Gate-A Q1/Q2 — does not depend on
# this top-M support reconstruction. Domain T uses the locked map directly.
# ---------------------------------------------------------------------

active_identity_mismatch_details = []

for position in active_identity_mismatch[:20]:
    position = int(position)

    active_identity_mismatch_details.append(
        {
            "position": position,

            "dataset_index": int(
                train[
                    "dataset_index"
                ][
                    position
                ]
            ),

            "label": int(
                y_train[
                    position
                ]
            ),

            "locked_active": bool(
                global_hn_active[
                    position
                ]
            ),

            "reconstructed_active": bool(
                reconstructed_active[
                    position
                ]
            ),

            "locked_candidate": int(
                global_hn_candidate[
                    position
                ]
            ),

            "reconstructed_candidate": int(
                reconstructed_candidate[
                    position
                ]
            ),

            "locked_strength": float(
                global_hn_score[
                    position
                ]
            ),

            "reconstructed_strength": float(
                reconstructed_score[
                    position
                ]
            ),
        }
    )


locked_min_active_strength = float(
    global_hn_score[
        global_hn_active
    ].min()
)

locked_max_inactive_strength = float(
    global_hn_score[
        ~global_hn_active
    ].max()
)

locked_boundary_gap = float(
    locked_min_active_strength
    - locked_max_inactive_strength
)


if active_identity_mismatch_count:
    print()
    print(
        "NOTE: Fresh e82 top-M reconstruction "
        "differs from historical locked support."
    )

    print(
        "This is NON-BLOCKING because the "
        "SHA-locked map defines historical C1."
    )

    print(
        "Active-support symmetric difference:",
        active_identity_mismatch_count,
    )

    for item in active_identity_mismatch_details:
        print(
            "  SUPPORT_MISMATCH:",
            item,
        )


candidate_mismatch_all = np.flatnonzero(
    reconstructed_candidate
    != global_hn_candidate
)

candidate_mismatch_active = np.flatnonzero(
    global_hn_active
    & (
        reconstructed_candidate
        != global_hn_candidate
    )
)

candidate_mismatch_all_count = int(
    len(
        candidate_mismatch_all
    )
)

candidate_mismatch_active_count = int(
    len(
        candidate_mismatch_active
    )
)


candidate_mismatch_details = []

for position in candidate_mismatch_active[
    :20
]:
    position = int(
        position
    )

    locked_candidate = int(
        global_hn_candidate[
            position
        ]
    )

    reconstructed_class = int(
        reconstructed_candidate[
            position
        ]
    )

    locked_probability = float(
        teacher_train_p0[
            position,
            locked_candidate,
        ]
    )

    reconstructed_probability = float(
        teacher_train_p0[
            position,
            reconstructed_class,
        ]
    )

    candidate_mismatch_details.append(
        {
            "position": position,

            "dataset_index": int(
                train[
                    "dataset_index"
                ][
                    position
                ]
            ),

            "label": int(
                y_train[
                    position
                ]
            ),

            "locked_candidate": (
                locked_candidate
            ),

            "reconstructed_candidate": (
                reconstructed_class
            ),

            "locked_candidate_probability": (
                locked_probability
            ),

            "reconstructed_candidate_probability": (
                reconstructed_probability
            ),

            "probability_gap_reconstructed_minus_locked": (
                reconstructed_probability
                - locked_probability
            ),

            "locked_strength": float(
                global_hn_score[
                    position
                ]
            ),

            "reconstructed_strength": float(
                reconstructed_score[
                    position
                ]
            ),
        }
    )


reconstructed_true_hist = np.bincount(
    y_train[
        reconstructed_active
    ],
    minlength=NUM_CLASSES,
).tolist()

reconstructed_candidate_hist = (
    np.bincount(
        reconstructed_candidate[
            reconstructed_active
        ],
        minlength=NUM_CLASSES,
    ).tolist()
)


print()
print("-" * 100)
print(
    "GLOBAL-HN HISTORICAL MAP "
    "VS FRESH E82 RECONSTRUCTION"
)
print("-" * 100)

print(
    "Locked active count                  :",
    locked_active_count,
)

print(
    "Fresh active count                   :",
    int(
        reconstructed_active.sum()
    ),
)

print(
    "Active identity mismatches           :",
    active_identity_mismatch_count,
)

print(
    "Candidate mismatches — all train     :",
    candidate_mismatch_all_count,
)

print(
    "Candidate mismatches — active set    :",
    candidate_mismatch_active_count,
)

print(
    "Locked candidate histogram           :",
    candidate_hist,
)

print(
    "Fresh candidate histogram            :",
    reconstructed_candidate_hist,
)

print(
    "Top-M cutoff strict score gap        :",
    f"{boundary_gap:.12g}",
)

if candidate_mismatch_details:
    print()
    print(
        "ACTIVE CANDIDATE MISMATCH DETAILS"
    )

    for item in candidate_mismatch_details:
        print(
            json.dumps(
                item,
                sort_keys=True,
            )
        )

print()
print(
    "INTERPRETATION: "
    "LOCKED MAP DEFINES HISTORICAL C1 TARGETS; "
    "FRESH RECONSTRUCTION IS DIAGNOSTIC ONLY."
)


# =============================================================================
# DOMAIN V — PRIMARY
# =============================================================================

gain_val = (
    val["nll_c0"]
    - val["nll_c1"]
)

q1 = bootstrap_report(
    arrays=[
        val["a_e82"],
        gain_val,
    ],
    statistic=spearman,
    seed_offset=100,
)

du_raw_v = bootstrap_report(
    arrays=[
        val["du"],
        gain_val,
    ],
    statistic=spearman,
    seed_offset=200,
)

q2 = bootstrap_report(
    arrays=[
        val["du"],
        gain_val,
        val["a_e82"],
    ],
    statistic=partial_spearman,
    seed_offset=300,
)

du_help_v = bootstrap_report(
    arrays=[
        val["du"],
        gain_val,
    ],
    statistic=helped_du_difference,
    seed_offset=400,
)

ambiguity_transfer = bootstrap_report(
    arrays=[
        val["a_e82"],
        val["a_c0"],
    ],
    statistic=spearman,
    seed_offset=500,
)


# =============================================================================
# DOMAIN T — SECONDARY / RANGE-RESTRICTED
# =============================================================================

gain_train = (
    train["nll_c0"]
    - train["nll_c1"]
)

mask_t = global_hn_active

du_raw_t = bootstrap_report(
    arrays=[
        train["du"][mask_t],
        gain_train[mask_t],
    ],
    statistic=spearman,
    seed_offset=600,
)

du_partial_t = bootstrap_report(
    arrays=[
        train["du"][mask_t],
        gain_train[mask_t],
        train["a_e82"][mask_t],
    ],
    statistic=partial_spearman,
    seed_offset=700,
)

du_help_t = bootstrap_report(
    arrays=[
        train["du"][mask_t],
        gain_train[mask_t],
    ],
    statistic=helped_du_difference,
    seed_offset=800,
)

a_all_train_summary = summary_vector(
    train["a_e82"]
)

a_t_summary = summary_vector(
    train["a_e82"][mask_t]
)

range_std_ratio = float(
    a_t_summary["std"]
    / max(
        a_all_train_summary["std"],
        EPS,
    )
)


# =============================================================================
# DECISION
# =============================================================================

ambiguity_keep = bool(
    q1["ci95"][0] > 0.0
)

du_retain_explanatory = bool(
    q2["ci95"][0] > 0.0
)

# CRITICAL GATE-C GUARDRAIL:
# D_u never earns direct classification-gradient control here.
du_classification_control_authorized = False

if ambiguity_keep:
    authorized_gate_b = (
        "FOUR_ARM_FACTORIAL: "
        "C0=BASE; "
        "C1=CRRF_AUX; "
        "C2=PLAIN_LIVE_AMBIGUITY; "
        "C3=CRRF_AUX+PLAIN_LIVE_AMBIGUITY. "
        "D_u does NOT scale classification gradients."
    )
else:
    authorized_gate_b = (
        "NO_AMBIGUITY_GATE_B: "
        "GLOBAL_MARGIN_AMBIGUITY_REJECTED_BY_GATE_A."
    )


# =============================================================================
# SAVE PER-SAMPLE ARTIFACT
# =============================================================================

npz_path = (
    OUT
    / "rwat_gate_a_per_sample_s42.npz"
)

np.savez_compressed(
    npz_path,

    # Validation — primary decision domain
    val_sample_id=val["sample_id"],
    val_dataset_index=val["dataset_index"],
    val_label=val["label"],
    val_a_e82=val["a_e82"],
    val_a_c0=val["a_c0"],
    val_du=val["du"],
    val_u_std=val["u_std"],
    val_gain_nll=gain_val,
    val_nll_c0=val["nll_c0"],
    val_nll_c1=val["nll_c1"],
    val_teacher_p0=val["teacher_p0"],
    val_regional_probabilities=(
        val["regional_probabilities"]
    ),
    val_usefulness=val["usefulness"],

    # Full clean subtrain — supports exact Domain-T reconstruction
    train_sample_id=train["sample_id"],
    train_dataset_index=train[
        "dataset_index"
    ],
    train_label=train["label"],
    train_a_e82=train["a_e82"],
    train_du=train["du"],
    train_u_std=train["u_std"],
    train_gain_nll=gain_train,
    train_nll_c0=train["nll_c0"],
    train_nll_c1=train["nll_c1"],
    train_teacher_p0=train["teacher_p0"],
    train_global_hn_candidate=(
        global_hn_candidate
    ),
    train_global_hn_score=(
        global_hn_score
    ),
    train_global_hn_active=(
        global_hn_active
    ),
    train_global_hn_weight=(
        global_hn_weight
    ),

    train_global_hn_reconstructed_candidate=(
        reconstructed_candidate
    ),
    train_global_hn_reconstructed_score=(
        reconstructed_score
    ),
    train_global_hn_reconstructed_active=(
        reconstructed_active
    ),
    train_regional_probabilities=(
        train["regional_probabilities"]
    ),
    train_usefulness=train["usefulness"],
)

npz_sha = sha256_file(
    npz_path
)


# =============================================================================
# JSON RESULT
# =============================================================================

result = {
    "audit": (
        "RWAT Gate A — "
        "Ambiguity and Usefulness-Disagreement Qualification"
    ),

    "status": "PASS",
    "seed": SEED,
    "official_test_used": False,

    "bootstrap": {
        "replicates": BOOTSTRAPS,
        "base_seed": BOOTSTRAP_SEED,
        "method": (
            "sample-level percentile bootstrap; "
            "Spearman by rank+Pearson; "
            "partial Spearman by rank+linear residualization"
        ),
    },

    "provenance": {
        "e82_checkpoint": str(
            E82_CKPT
        ),
        "e82_checkpoint_sha256": (
            EXPECTED_E82_SHA256
        ),
        "frozen_map": str(
            FROZEN_MAP
        ),
        "frozen_map_sha256": (
            EXPECTED_MAP_SHA256
        ),
        "c0_epoch40_checkpoint": str(
            c0_path
        ),
        "c0_epoch40_sha256": (
            sha256_file(c0_path)
        ),
        "c1_epoch40_checkpoint": str(
            c1_path
        ),
        "c1_epoch40_sha256": (
            sha256_file(c1_path)
        ),
    },

    "historical_checkpoint_reproduction": {
        "c0_accuracy": c0_acc,
        "c0_macro_f1": c0_mf1,
        "c0_correct": c0_correct,

        "c1_accuracy": c1_acc,
        "c1_macro_f1": c1_mf1,
        "c1_correct": c1_correct,
    },

    "domain_v_primary": {
        "sample_count": EXPECTED_VAL_N,

        "q1_margin_ambiguity_vs_gain": q1,

        "raw_du_vs_gain": (
            du_raw_v
        ),

        "q2_du_vs_gain_controlling_margin": (
            q2
        ),

        "du_helped_minus_not_helped": (
            du_help_v
        ),

        "e82_vs_c0_ambiguity_transfer_sanity": (
            ambiguity_transfer
        ),
    },

    "domain_t_secondary": {
        "sample_count": (
            EXPECTED_GLOBAL_HN_ACTIVE
        ),

        "selection_basis": (
            "Top-M frozen-e82 global hard-negative "
            "runner-up probability; globally ambiguity-selected."
        ),

        "selection_bias_warning": (
            "Range-restricted high-ambiguity subpopulation. "
            "No A_margin-vs-G statistic from Domain T "
            "is used for Gate-A Q1. Domain V wins on disagreement."
        ),

        "top_m_cutoff_strict_gap": (
            boundary_gap
        ),

        "historical_target_source": (
            "SHA-locked F-RCPT Gate-B v2 frozen map"
        ),

        "fresh_e82_reconstruction_diagnostic": {
            "active_identity_mismatch_count": (
                active_identity_mismatch_count
            ),

            "active_identity_mismatch_details": (
                active_identity_mismatch_details
            ),

            "locked_min_active_strength": (
                locked_min_active_strength
            ),

            "locked_max_inactive_strength": (
                locked_max_inactive_strength
            ),

            "locked_boundary_gap": (
                locked_boundary_gap
            ),

            "fresh_boundary_gap": (
                boundary_gap
            ),

            "candidate_mismatch_all_count": (
                candidate_mismatch_all_count
            ),

            "candidate_mismatch_active_count": (
                candidate_mismatch_active_count
            ),

            "locked_candidate_histogram": (
                candidate_hist
            ),

            "reconstructed_candidate_histogram": (
                reconstructed_candidate_hist
            ),

            "candidate_mismatch_details": (
                candidate_mismatch_details
            ),
        },

        "true_label_histogram": (
            true_hist
        ),

        "candidate_histogram": (
            candidate_hist
        ),

        "raw_du_vs_gain": (
            du_raw_t
        ),

        "du_vs_gain_controlling_margin": (
            du_partial_t
        ),

        "du_helped_minus_not_helped": (
            du_help_t
        ),

        "a_margin_all_train": (
            a_all_train_summary
        ),

        "a_margin_domain_t": (
            a_t_summary
        ),

        "domain_t_to_full_train_ambiguity_std_ratio": (
            range_std_ratio
        ),
    },

    "gate_a_decision": {
        "global_margin_ambiguity": (
            "KEEP"
            if ambiguity_keep
            else "REJECT"
        ),

        "global_margin_keep_rule": (
            "Domain-V 95% bootstrap CI lower bound "
            "for Spearman(A_e82, G) > 0"
        ),

        "u_disagreement_explanatory_signal": (
            "RETAIN"
            if du_retain_explanatory
            else "DROP"
        ),

        "u_disagreement_rule": (
            "Domain-V 95% bootstrap CI lower bound "
            "for partial Spearman(D_u, G | A_e82) > 0"
        ),

        "u_disagreement_classification_gradient_control_authorized": (
            du_classification_control_authorized
        ),

        "authorized_gate_b": (
            authorized_gate_b
        ),
    },

    "per_sample_artifact": {
        "path": str(
            npz_path
        ),
        "sha256": npz_sha,
    },
}

json_path = (
    OUT
    / "rwat_gate_a_s42.json"
)

json_path.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)


# =============================================================================
# REPORT
# =============================================================================

print()
print("=" * 108)
print("RWAT GATE-A")
print("=" * 108)

print()
print("Historical C0/C1 reproduction")
print(
    f"C0 epoch40 : "
    f"Acc={100*c0_acc:.6f}% "
    f"MF1={100*c0_mf1:.6f}% "
    f"correct={c0_correct}"
)
print(
    f"C1 epoch40 : "
    f"Acc={100*c1_acc:.6f}% "
    f"MF1={100*c1_mf1:.6f}% "
    f"correct={c1_correct}"
)

print()
print("-" * 108)
print("DOMAIN V — PRIMARY / UNSELECTED INTERNAL VALIDATION")
print("-" * 108)

print(
    "Q1 Spearman(A_e82, G)              : "
    f"{q1['estimate']:+.6f} "
    f"CI95=[{q1['ci95'][0]:+.6f}, "
    f"{q1['ci95'][1]:+.6f}]"
)

print(
    "Raw Spearman(D_u, G)               : "
    f"{du_raw_v['estimate']:+.6f} "
    f"CI95=[{du_raw_v['ci95'][0]:+.6f}, "
    f"{du_raw_v['ci95'][1]:+.6f}]"
)

print(
    "Q2 Partial Spearman(D_u,G|A_e82)   : "
    f"{q2['estimate']:+.6f} "
    f"CI95=[{q2['ci95'][0]:+.6f}, "
    f"{q2['ci95'][1]:+.6f}]"
)

print(
    "Mean D_u(helped)-D_u(not helped)   : "
    f"{du_help_v['estimate']:+.8f} "
    f"CI95=[{du_help_v['ci95'][0]:+.8f}, "
    f"{du_help_v['ci95'][1]:+.8f}]"
)

print(
    "Sanity Spearman(A_e82,A_c0)        : "
    f"{ambiguity_transfer['estimate']:+.6f} "
    f"CI95=["
    f"{ambiguity_transfer['ci95'][0]:+.6f}, "
    f"{ambiguity_transfer['ci95'][1]:+.6f}]"
)

print()
print("-" * 108)
print("DOMAIN T — SECONDARY / RANGE-RESTRICTED")
print("-" * 108)

print(
    "N                                      :",
    EXPECTED_GLOBAL_HN_ACTIVE,
)

print(
    "Top-M cutoff strict score gap          :",
    f"{boundary_gap:.12g}",
)

print(
    "Active identity reconstruction mismatch:",
    active_identity_mismatch_count,
)

print(
    "Locked min active strength             :",
    f"{locked_min_active_strength:.12g}",
)

print(
    "Locked max inactive strength           :",
    f"{locked_max_inactive_strength:.12g}",
)

print(
    "Locked support boundary gap            :",
    f"{locked_boundary_gap:.12g}",
)

if active_identity_mismatch_details:
    print(
        "Support reconstruction details       :"
    )

    for item in active_identity_mismatch_details:
        print(
            "  ",
            json.dumps(
                item,
                sort_keys=True,
            ),
        )

print(
    "Candidate mismatch on active set       :",
    candidate_mismatch_active_count,
)

print(
    "Locked candidate histogram             :",
    candidate_hist,
)

print(
    "Fresh candidate histogram              :",
    reconstructed_candidate_hist,
)

print(
    "Ambiguity std(T)/std(full train)       :",
    f"{range_std_ratio:.6f}",
)

print(
    "Raw Spearman(D_u, G)                   : "
    f"{du_raw_t['estimate']:+.6f} "
    f"CI95=[{du_raw_t['ci95'][0]:+.6f}, "
    f"{du_raw_t['ci95'][1]:+.6f}]"
)

print(
    "Partial Spearman(D_u,G|A_e82)          : "
    f"{du_partial_t['estimate']:+.6f} "
    f"CI95=["
    f"{du_partial_t['ci95'][0]:+.6f}, "
    f"{du_partial_t['ci95'][1]:+.6f}]"
)

print(
    "Mean D_u(helped)-D_u(not helped)       : "
    f"{du_help_t['estimate']:+.8f} "
    f"CI95=[{du_help_t['ci95'][0]:+.8f}, "
    f"{du_help_t['ci95'][1]:+.8f}]"
)

print()
print(
    "DOMAIN-T INTERPRETATION: "
    "SECONDARY ONLY — RANGE RESTRICTED BY GLOBAL AMBIGUITY."
)

print()
print("=" * 108)
print("GATE-A DECISION")
print("=" * 108)

print(
    "GLOBAL MARGIN AMBIGUITY :",
    "KEEP"
    if ambiguity_keep
    else "REJECT",
)

print(
    "U-DISAGREEMENT SIGNAL   :",
    "RETAIN AS EXPLANATORY"
    if du_retain_explanatory
    else "DROP",
)

print(
    "U -> CLASS GRADIENT GATE:",
    "NOT AUTHORIZED",
)

print()
print("AUTHORIZED NEXT DESIGN:")
print(authorized_gate_b)

print()
print("Official RAF-DB test used : NO")
print("Saved JSON                :", json_path)
print("Saved per-sample artifact :", npz_path)
print("Per-sample SHA256         :", npz_sha)

print("=" * 108)
