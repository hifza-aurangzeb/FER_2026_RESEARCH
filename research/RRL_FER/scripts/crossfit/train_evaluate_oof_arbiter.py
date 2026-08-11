from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


ROOT = Path("/home/hifza/RRL_FER")

AUDIT = (
    ROOT
    / "audits/architecture_v11/"
      "crossfit_arbitration_s42"
)

OOF_PATH = (
    AUDIT
    / "oof_evidence/"
      "oof_arbitration_evidence_all.npz"
)

VAL_PATH = (
    AUDIT
    / "internal_val_evidence/"
      "internal_val_arbitration_evidence.npz"
)

OUT = (
    AUDIT
    / "arbiter_gate_a"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# FROZEN CONFIG
# =============================================================================

SEED = 20260810

EPOCHS = 100
BATCH_SIZE = 256

LR = 1e-3
WEIGHT_DECAY = 1e-4

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20260810

ACC_GATE_PP = 1.50

EXPECTED_TRAIN_N = 10429
EXPECTED_VAL_N = 1842
EXPECTED_FEATURES = 50

EPS = 1e-12


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def ece(
    probabilities,
    labels,
    bins=15,
):
    confidence = probabilities.max(
        axis=1
    )

    prediction = probabilities.argmax(
        axis=1
    )

    correct = (
        prediction == labels
    ).astype(
        np.float64
    )

    result = 0.0

    edges = np.linspace(
        0.0,
        1.0,
        bins + 1,
    )

    for i in range(bins):
        lo = edges[i]
        hi = edges[i + 1]

        if i == bins - 1:
            mask = (
                (confidence >= lo)
                & (confidence <= hi)
            )
        else:
            mask = (
                (confidence >= lo)
                & (confidence < hi)
            )

        if not mask.any():
            continue

        result += (
            mask.mean()
            * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )
        )

    return float(result)


def metric_report(
    logits,
    labels,
):
    logits = np.asarray(
        logits,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    shifted = (
        logits
        - logits.max(
            axis=1,
            keepdims=True,
        )
    )

    exp = np.exp(
        shifted
    )

    prob = (
        exp
        / exp.sum(
            axis=1,
            keepdims=True,
        )
    )

    pred = prob.argmax(
        axis=1
    )

    true_prob = np.clip(
        prob[
            np.arange(
                len(labels)
            ),
            labels,
        ],
        EPS,
        1.0,
    )

    return {
        "accuracy": float(
            accuracy_score(
                labels,
                pred,
            )
        ),

        "macro_f1": float(
            f1_score(
                labels,
                pred,
                labels=list(
                    range(
                        logits.shape[1]
                    )
                ),
                average="macro",
                zero_division=0,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                pred,
            )
        ),

        "nll": float(
            -np.log(
                true_prob
            ).mean()
        ),

        "ece": ece(
            prob,
            labels,
        ),

        "prediction": pred,

        "probabilities": prob,
    }


class Arbiter(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                50,
                32,
            ),

            nn.ReLU(),

            nn.Linear(
                32,
                3,
            ),
        )

    def forward(
        self,
        x,
    ):
        return self.net(
            x
        )


# =============================================================================
# DETERMINISM
# =============================================================================

random.seed(
    SEED
)

np.random.seed(
    SEED
)

torch.manual_seed(
    SEED
)

torch.use_deterministic_algorithms(
    True
)


# =============================================================================
# LOAD
# =============================================================================

oof = np.load(
    OOF_PATH,
    allow_pickle=False,
)

val = np.load(
    VAL_PATH,
    allow_pickle=False,
)


x_train = np.asarray(
    oof[
        "features_50"
    ],
    dtype=np.float32,
)

y_train = np.asarray(
    oof[
        "outcome"
    ],
    dtype=np.int64,
)

x_val = np.asarray(
    val[
        "features_50"
    ],
    dtype=np.float32,
)

labels_val = np.asarray(
    val[
        "label"
    ],
    dtype=np.int64,
)

global_logits = np.asarray(
    val[
        "global_logits"
    ],
    dtype=np.float32,
)

global_pred = np.asarray(
    val[
        "global_prediction"
    ],
    dtype=np.int64,
)

candidate = np.asarray(
    val[
        "candidate"
    ],
    dtype=np.int64,
)


if x_train.shape != (
    EXPECTED_TRAIN_N,
    EXPECTED_FEATURES,
):
    raise RuntimeError(
        f"OOF shape={x_train.shape}"
    )

if x_val.shape != (
    EXPECTED_VAL_N,
    EXPECTED_FEATURES,
):
    raise RuntimeError(
        f"VAL shape={x_val.shape}"
    )


# =============================================================================
# OOF-ONLY STANDARDIZATION
# =============================================================================

mean = x_train.mean(
    axis=0
)

std = x_train.std(
    axis=0
)

std_safe = np.where(
    std > 1e-8,
    std,
    1.0,
)

x_train_z = (
    x_train
    - mean
) / std_safe

x_val_z = (
    x_val
    - mean
) / std_safe


# =============================================================================
# OOF EMPIRICAL PRIOR + BALANCED CE
# =============================================================================

counts = np.bincount(
    y_train,
    minlength=3,
).astype(
    np.int64
)

prior = (
    counts.astype(
        np.float64
    )
    / len(
        y_train
    )
)

if np.any(
    prior <= 0
):
    raise RuntimeError(
        f"Invalid prior {prior}"
    )


class_weight = (
    1.0
    / (
        3.0
        * prior
    )
)


print("=" * 105)
print(
    "CROSS-FITTED COUNTERFACTUAL ARBITER — GATE A"
)
print("=" * 105)

print(
    "OOF counts B/N/H :",
    counts.tolist(),
)

print(
    "OOF priors       :",
    [
        float(x)
        for x in prior
    ],
)

print(
    "Class weights    :",
    [
        float(x)
        for x in class_weight
    ],
)

print(
    "Train N          :",
    len(
        y_train
    ),
)

print(
    "Internal val N   :",
    len(
        labels_val
    ),
)

print(
    "Threshold tuning : NO"
)

print(
    "Official test    : NO"
)

print("=" * 105)


# =============================================================================
# DATA
# =============================================================================

dataset = torch.utils.data.TensorDataset(
    torch.from_numpy(
        x_train_z
    ),

    torch.from_numpy(
        y_train
    ),
)

generator = torch.Generator()

generator.manual_seed(
    SEED
)

loader = torch.utils.data.DataLoader(
    dataset,

    batch_size=(
        BATCH_SIZE
    ),

    shuffle=True,

    generator=generator,

    num_workers=0,

    drop_last=False,
)


# =============================================================================
# TRAIN FIXED 100 EPOCHS
# =============================================================================

model = Arbiter()

optimizer = torch.optim.AdamW(
    model.parameters(),

    lr=LR,

    weight_decay=(
        WEIGHT_DECAY
    ),
)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(
        class_weight,
        dtype=torch.float32,
    )
)


history = []


for epoch in range(
    1,
    EPOCHS + 1,
):

    model.train()

    total = 0.0
    seen = 0

    for xb, yb in loader:

        optimizer.zero_grad(
            set_to_none=True
        )

        raw = model(
            xb
        )

        loss = criterion(
            raw,
            yb,
        )

        loss.backward()

        optimizer.step()

        total += (
            float(
                loss.item()
            )
            * len(yb)
        )

        seen += len(yb)

    mean_loss = (
        total
        / seen
    )

    history.append(
        {
            "epoch": epoch,
            "balanced_ce": mean_loss,
        }
    )

    if (
        epoch == 1
        or epoch % 10 == 0
        or epoch == EPOCHS
    ):
        print(
            f"[ARBITER TRAIN] "
            f"epoch={epoch:03d}/"
            f"{EPOCHS} "
            f"balanced_ce="
            f"{mean_loss:.8f}",
            flush=True,
        )


# =============================================================================
# VALIDATION — NO FITTING
# =============================================================================

model.eval()

with torch.inference_mode():

    raw_val = (
        model(
            torch.from_numpy(
                x_val_z
            )
        )
        .numpy()
        .astype(
            np.float64
        )
    )


# Restore empirical OOF B/N/H prior.
posterior_logits = (
    raw_val
    + np.log(
        prior
    )[
        None,
        :
    ]
)

posterior_logits -= (
    posterior_logits.max(
        axis=1,
        keepdims=True,
    )
)

posterior = np.exp(
    posterior_logits
)

posterior /= posterior.sum(
    axis=1,
    keepdims=True,
)


p_b = posterior[
    :,
    0
]

p_n = posterior[
    :,
    1
]

p_h = posterior[
    :,
    2
]


utility = (
    p_b
    - p_h
)

accepted = (
    utility > 0.0
)


# =============================================================================
# SPARSE PAIRWISE SWAP
# =============================================================================

final_logits = (
    global_logits.copy()
)

accepted_idx = np.flatnonzero(
    accepted
)

for i in accepted_idx:

    g = int(
        global_pred[i]
    )

    k = int(
        candidate[i]
    )

    if g == k:
        raise RuntimeError(
            "Candidate equals global class."
        )

    temp = float(
        final_logits[
            i,
            g
        ]
    )

    final_logits[
        i,
        g
    ] = final_logits[
        i,
        k
    ]

    final_logits[
        i,
        k
    ] = temp


# =============================================================================
# METRICS
# =============================================================================

baseline = metric_report(
    global_logits,
    labels_val,
)

final = metric_report(
    final_logits,
    labels_val,
)


delta_acc_pp = (
    100.0
    * (
        final[
            "accuracy"
        ]
        - baseline[
            "accuracy"
        ]
    )
)

delta_mf1_pp = (
    100.0
    * (
        final[
            "macro_f1"
        ]
        - baseline[
            "macro_f1"
        ]
    )
)


global_correct = (
    global_pred
    == labels_val
)

candidate_correct = (
    candidate
    == labels_val
)

w2c = int(
    (
        accepted
        & (~global_correct)
        & candidate_correct
    ).sum()
)

c2w = int(
    (
        accepted
        & global_correct
    ).sum()
)

w2w = int(
    (
        accepted
        & (~global_correct)
        & (~candidate_correct)
    ).sum()
)

net = (
    w2c
    - c2w
)


# =============================================================================
# PAIRED ACCURACY BOOTSTRAP
# =============================================================================

baseline_correct = (
    baseline[
        "prediction"
    ]
    == labels_val
).astype(
    np.float64
)

final_correct = (
    final[
        "prediction"
    ]
    == labels_val
).astype(
    np.float64
)

per_sample_gain = (
    final_correct
    - baseline_correct
)


rng = np.random.default_rng(
    BOOTSTRAP_SEED
)

n = len(
    labels_val
)

bootstrap_delta = np.empty(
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

    bootstrap_delta[b] = (
        100.0
        * per_sample_gain[
            index
        ].mean()
    )


ci = np.percentile(
    bootstrap_delta,
    [
        2.5,
        97.5,
    ],
)


# =============================================================================
# FORMAL GATE
# =============================================================================

accuracy_gate = bool(
    delta_acc_pp
    >= ACC_GATE_PP
)

ci_gate = bool(
    ci[0] > 0.0
)

mf1_gate = bool(
    delta_mf1_pp
    >= 0.0
)

gate_pass = bool(
    accuracy_gate
    and ci_gate
    and mf1_gate
)


verdict = (
    "ARBITRATION_GATE_A_PASS"
    if gate_pass
    else
    "ARBITRATION_GATE_A_FAIL"
)


# =============================================================================
# SAVE
# =============================================================================

model_path = (
    OUT
    / "arbiter_final.pth"
)

torch.save(
    {
        "seed": SEED,

        "epochs": EPOCHS,

        "model_state": (
            model.state_dict()
        ),

        "feature_mean": (
            mean
        ),

        "feature_std": (
            std_safe
        ),

        "class_counts": (
            counts
        ),

        "class_prior": (
            prior
        ),

        "class_weight": (
            class_weight
        ),

        "history": history,
    },

    model_path,
)


per_sample_path = (
    OUT
    / "arbiter_gate_a_per_sample.npz"
)

np.savez_compressed(
    per_sample_path,

    label=labels_val,

    global_prediction=(
        baseline[
            "prediction"
        ]
    ),

    candidate=candidate,

    final_prediction=(
        final[
            "prediction"
        ]
    ),

    accepted=accepted,

    utility=utility,

    p_B=p_b,
    p_N=p_n,
    p_H=p_h,

    per_sample_accuracy_gain=(
        per_sample_gain
    ),
)


result = {
    "experiment": (
        "Cross-Fitted Counterfactual "
        "Arbitration Gate A"
    ),

    "official_test_used": False,

    "arbiter": (
        "50->32->3 ReLU"
    ),

    "training": {
        "seed": SEED,

        "epochs": EPOCHS,

        "batch_size": (
            BATCH_SIZE
        ),

        "learning_rate": (
            LR
        ),

        "weight_decay": (
            WEIGHT_DECAY
        ),

        "early_stopping": False,

        "threshold_tuning": False,
    },

    "oof_training_population": {
        "N": int(
            len(
                y_train
            )
        ),

        "B_N_H": (
            counts.tolist()
        ),

        "prior": (
            prior.tolist()
        ),
    },

    "baseline": {
        key: value
        for key, value
        in baseline.items()
        if key
        not in (
            "prediction",
            "probabilities",
        )
    },

    "arbitrated": {
        key: value
        for key, value
        in final.items()
        if key
        not in (
            "prediction",
            "probabilities",
        )
    },

    "transitions": {
        "accepted": int(
            accepted.sum()
        ),

        "W2C": w2c,

        "C2W": c2w,

        "W2W": w2w,

        "net_corrections": (
            net
        ),
    },

    "delta": {
        "accuracy_pp": (
            delta_acc_pp
        ),

        "macro_f1_pp": (
            delta_mf1_pp
        ),

        "balanced_accuracy_pp": (
            100.0
            * (
                final[
                    "balanced_accuracy"
                ]
                - baseline[
                    "balanced_accuracy"
                ]
            )
        ),

        "nll": (
            final["nll"]
            - baseline["nll"]
        ),

        "ece": (
            final["ece"]
            - baseline["ece"]
        ),
    },

    "paired_accuracy_bootstrap": {
        "replicates": (
            BOOTSTRAPS
        ),

        "mean_pp": float(
            bootstrap_delta.mean()
        ),

        "ci95_pp": [
            float(
                ci[0]
            ),
            float(
                ci[1]
            ),
        ],
    },

    "formal_gate": {
        "required_accuracy_gain_pp": (
            ACC_GATE_PP
        ),

        "accuracy_gate": (
            accuracy_gate
        ),

        "ci_lower_gt_zero": (
            ci_gate
        ),

        "macro_f1_nonnegative": (
            mf1_gate
        ),

        "pass": (
            gate_pass
        ),

        "verdict": (
            verdict
        ),
    },

    "artifacts": {
        "model": str(
            model_path
        ),

        "model_sha256": (
            sha256_file(
                model_path
            )
        ),

        "per_sample": str(
            per_sample_path
        ),

        "per_sample_sha256": (
            sha256_file(
                per_sample_path
            )
        ),
    },
}


result_path = (
    OUT
    / "arbiter_gate_a_result.json"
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
print("=" * 105)
print(
    "CROSS-FITTED COUNTERFACTUAL "
    "ARBITRATION — GATE A"
)
print("=" * 105)

print(
    "Baseline Acc           :",
    f"{100*baseline['accuracy']:.4f}%"
)

print(
    "Arbitrated Acc         :",
    f"{100*final['accuracy']:.4f}%"
)

print(
    "Delta Acc              :",
    f"{delta_acc_pp:+.4f} pp"
)

print(
    "Delta Acc CI95         :",
    f"[{ci[0]:+.4f}, "
    f"{ci[1]:+.4f}] pp"
)

print()

print(
    "Baseline Macro-F1      :",
    f"{100*baseline['macro_f1']:.4f}%"
)

print(
    "Arbitrated Macro-F1    :",
    f"{100*final['macro_f1']:.4f}%"
)

print(
    "Delta Macro-F1         :",
    f"{delta_mf1_pp:+.4f} pp"
)

print()

print(
    "Accepted               :",
    int(
        accepted.sum()
    )
)

print(
    "W->C                   :",
    w2c
)

print(
    "C->W                   :",
    c2w
)

print(
    "W->W                   :",
    w2w
)

print(
    "Net corrections        :",
    net
)

print()

print(
    "Accuracy >= +1.50 pp   :",
    accuracy_gate
)

print(
    "CI lower > 0           :",
    ci_gate
)

print(
    "Macro-F1 >= baseline   :",
    mf1_gate
)

print()

print(
    "FORMAL VERDICT         :",
    verdict
)

print(
    "Official RAF test used : NO"
)

print()
print(
    "Saved:",
    result_path
)

print("=" * 105)
