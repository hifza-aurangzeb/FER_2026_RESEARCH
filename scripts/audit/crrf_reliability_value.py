from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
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
# LOCKED CONFIGURATION
# =============================================================================

ROOT = Path("/home/hifza/RRL_FER")

OUT = (
    ROOT
    / "audits/architecture_v11/"
      "crrf_reliability_value_s42"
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

EXPECTED_EPOCH = 82
EXPECTED_N = 1842
EXPECTED_CLASSES = 7

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20260810

PRACTICAL_AUROC_DELTA = 0.020

COVERAGES = (
    0.80,
    0.90,
    0.95,
)

EPS = 1e-12

DEVICE = torch.device(
    "cuda:0"
)


# =============================================================================
# UTILITIES
# =============================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def percentile_ci(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    low, high = np.percentile(
        values,
        [2.5, 97.5],
    )

    return [
        float(low),
        float(high),
    ]


def error_metrics(
    *,
    error,
    uncertainty,
):
    error = np.asarray(
        error,
        dtype=np.int64,
    )

    uncertainty = np.asarray(
        uncertainty,
        dtype=np.float64,
    )

    if not np.all(
        np.isfinite(uncertainty)
    ):
        raise RuntimeError(
            "Non-finite uncertainty score."
        )

    auroc = float(
        roc_auc_score(
            error,
            uncertainty,
        )
    )

    auprc = float(
        average_precision_score(
            error,
            uncertainty,
        )
    )

    # Lower uncertainty = more trusted = retained first.
    order = np.argsort(
        uncertainty,
        kind="mergesort",
    )

    sorted_error = (
        error[order]
        .astype(np.float64)
    )

    cumulative_risk = (
        np.cumsum(sorted_error)
        / np.arange(
            1,
            len(sorted_error) + 1,
            dtype=np.float64,
        )
    )

    aurc = float(
        cumulative_risk.mean()
    )

    coverage_report = {}

    for coverage in COVERAGES:
        keep = max(
            1,
            int(
                np.floor(
                    coverage
                    * len(error)
                )
            ),
        )

        selected_error = (
            sorted_error[:keep]
        )

        risk = float(
            selected_error.mean()
        )

        coverage_report[
            f"{coverage:.2f}"
        ] = {
            "coverage": float(
                keep / len(error)
            ),

            "retained": int(
                keep
            ),

            "risk": risk,

            "accuracy": float(
                1.0 - risk
            ),
        }

    return {
        "auroc": auroc,
        "auprc": auprc,
        "aurc": aurc,
        "coverage": coverage_report,
    }


def bootstrap_auroc_difference(
    *,
    error,
    score_a,
    score_b,
    seed_offset,
):
    """
    Paired sample-level bootstrap:
        AUROC(score_a) - AUROC(score_b)
    """

    error = np.asarray(
        error,
        dtype=np.int64,
    )

    score_a = np.asarray(
        score_a,
        dtype=np.float64,
    )

    score_b = np.asarray(
        score_b,
        dtype=np.float64,
    )

    n = len(error)

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
        + int(seed_offset)
    )

    values = []

    while len(values) < BOOTSTRAPS:
        index = rng.integers(
            0,
            n,
            size=n,
        )

        y = error[index]

        # Extremely unlikely here, but required
        # for a valid AUROC bootstrap draw.
        if (
            y.min()
            == y.max()
        ):
            continue

        auc_a = roc_auc_score(
            y,
            score_a[index],
        )

        auc_b = roc_auc_score(
            y,
            score_b[index],
        )

        values.append(
            float(
                auc_a
                - auc_b
            )
        )

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return {
        "mean": float(
            values.mean()
        ),

        "median": float(
            np.median(values)
        ),

        "ci95": (
            percentile_ci(
                values
            )
        ),

        "replicates": int(
            len(values)
        ),
    }


def normalized_entropy(probabilities):
    p = np.clip(
        probabilities,
        EPS,
        1.0,
    )

    entropy = -(
        p
        * np.log(p)
    ).sum(
        axis=1
    )

    return (
        entropy
        / np.log(
            p.shape[1]
        )
    )


def weighted_regional_disagreement(
    regional_probabilities,
    reliability,
):
    """
    Reliability-weighted Jensen-Shannon
    disagreement among the six regional
    class distributions.

    Diagnostic only.
    """

    pr = np.asarray(
        regional_probabilities,
        dtype=np.float64,
    )

    rho = np.asarray(
        reliability,
        dtype=np.float64,
    )

    mass = rho.sum(
        axis=1,
        keepdims=True,
    )

    weights = (
        rho
        / np.maximum(
            mass,
            EPS,
        )
    )

    q = (
        weights[
            :,
            :,
            None,
        ]
        * pr
    ).sum(
        axis=1
    )

    q_expand = q[
        :,
        None,
        :
    ]

    mixture = 0.5 * (
        pr
        + q_expand
    )

    pr_safe = np.clip(
        pr,
        EPS,
        1.0,
    )

    q_safe = np.clip(
        q_expand,
        EPS,
        1.0,
    )

    mixture_safe = np.clip(
        mixture,
        EPS,
        1.0,
    )

    kl_pr = (
        pr_safe
        * (
            np.log(pr_safe)
            - np.log(
                mixture_safe
            )
        )
    ).sum(
        axis=2
    )

    kl_q = (
        q_safe
        * (
            np.log(q_safe)
            - np.log(
                mixture_safe
            )
        )
    ).sum(
        axis=2
    )

    js = 0.5 * (
        kl_pr
        + kl_q
    )

    # Normalize because JS <= log(2).
    js = (
        js
        / np.log(2.0)
    )

    disagreement = (
        weights
        * js
    ).sum(
        axis=1
    )

    return disagreement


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
    checkpoint["epoch"]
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
# INTERNAL VALIDATION ONLY
# =============================================================================

bundle = build_locked_dataloaders(
    recipe=recipe,

    seed=int(
        config["seed"]
    ),

    batch_size=64,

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
        "Checkpoint/source mismatch: "
        f"missing={missing}, "
        f"unexpected={unexpected}"
    )


model.eval()


# =============================================================================
# COLLECT PROTECTED GLOBAL + CRRF STATE
# =============================================================================

label_store = []
logit_store = []
prob_store = []

rho_store = []
availability_store = []
stability_store = []
usefulness_store = []
regional_prob_store = []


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


        output = model(
            image,

            face_support=support,

            enable_crrf=True,

            enable_classification_fusion=False,

            enable_decision_rectifier=False,

            detach_reliability_for_fusion=True,
        )


        if (
            output.crrf
            is None
        ):
            raise RuntimeError(
                "CRRF output absent."
            )


        if (
            output.rectifier
            is not None
        ):
            raise RuntimeError(
                "Decision rectifier unexpectedly active."
            )


        maximum_difference = float(
            (
                output.logits
                - output.baseline_logits
            )
            .abs()
            .max()
            .item()
        )

        if (
            maximum_difference
            != 0.0
        ):
            raise RuntimeError(
                "Protected-global identity violation: "
                f"max_abs={maximum_difference:.12g}"
            )


        logits = (
            output
            .baseline_logits
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=-1,
            )
        )

        factors = (
            output
            .crrf
            .reliability_factors
        )


        label_store.append(
            labels.cpu()
        )

        logit_store.append(
            logits.cpu()
        )

        prob_store.append(
            probabilities.cpu()
        )

        rho_store.append(
            output
            .crrf
            .effective_reliability
            .cpu()
        )

        availability_store.append(
            factors
            .availability
            .cpu()
        )

        stability_store.append(
            factors
            .stability
            .cpu()
        )

        usefulness_store.append(
            factors
            .usefulness
            .cpu()
        )

        regional_prob_store.append(
            output
            .crrf
            .region_probabilities
            .cpu()
        )


        if (
            batch_index == 1
            or batch_index % 5 == 0
        ):
            print(
                f"[COLLECT] batch "
                f"{batch_index}/"
                f"{len(bundle.evaluation_loader)}",
                flush=True,
            )


labels = torch.cat(
    label_store,
    dim=0,
).numpy()

logits = torch.cat(
    logit_store,
    dim=0,
).numpy()

probabilities = torch.cat(
    prob_store,
    dim=0,
).numpy()

rho = torch.cat(
    rho_store,
    dim=0,
).numpy()

availability = torch.cat(
    availability_store,
    dim=0,
).numpy()

stability = torch.cat(
    stability_store,
    dim=0,
).numpy()

usefulness = torch.cat(
    usefulness_store,
    dim=0,
).numpy()

regional_probabilities = (
    torch.cat(
        regional_prob_store,
        dim=0,
    )
    .numpy()
)


if (
    len(labels)
    != EXPECTED_N
):
    raise RuntimeError(
        "Collected sample count changed."
    )


if (
    probabilities.shape[1]
    != EXPECTED_CLASSES
):
    raise RuntimeError(
        "Unexpected class count."
    )


# =============================================================================
# ERROR LABEL
# =============================================================================

prediction = (
    probabilities.argmax(
        axis=1
    )
)

error = (
    prediction
    != labels
).astype(
    np.int64
)


# =============================================================================
# PREDECLARED STANDARD UNCERTAINTY SCORES
# =============================================================================

maximum_probability = (
    probabilities.max(
        axis=1
    )
)

sorted_probability = np.sort(
    probabilities,
    axis=1,
)

top1 = (
    sorted_probability[
        :,
        -1
    ]
)

top2 = (
    sorted_probability[
        :,
        -2
    ]
)

global_scores = {
    "global_1_minus_msp": (
        1.0
        - maximum_probability
    ),

    "global_entropy": (
        normalized_entropy(
            probabilities
        )
    ),

    "global_margin_uncertainty": (
        1.0
        - (
            top1
            - top2
        )
    ),

    # Higher (less negative) energy indicates
    # lower logit evidence / greater uncertainty.
    "global_energy": (
        -np.logaddexp.reduce(
            logits,
            axis=1,
        )
    ),
}


# =============================================================================
# PRIMARY CRRF SCORE
# =============================================================================

reliable_mass = rho.mean(
    axis=1
)

primary_crrf_score = (
    1.0
    - reliable_mass
)


# =============================================================================
# EXPLORATORY CRRF SCORES — CANNOT CHANGE PRIMARY VERDICT
# =============================================================================

regional_disagreement = (
    weighted_regional_disagreement(
        regional_probabilities,
        rho,
    )
)

exploratory_crrf_scores = {
    "crrf_1_minus_mean_usefulness": (
        1.0
        - usefulness.mean(
            axis=1
        )
    ),

    "crrf_1_minus_min_rho": (
        1.0
        - rho.min(
            axis=1
        )
    ),

    "crrf_rho_dispersion": (
        rho.std(
            axis=1
        )
    ),

    "crrf_regional_disagreement": (
        regional_disagreement
    ),

    "crrf_reliable_conflict": (
        reliable_mass
        * regional_disagreement
    ),
}


# =============================================================================
# METRICS
# =============================================================================

all_scores = {
    "PRIMARY_I_rho": (
        primary_crrf_score
    ),

    **global_scores,

    **exploratory_crrf_scores,
}


metrics = {
    name: error_metrics(
        error=error,
        uncertainty=score,
    )
    for name, score
    in all_scores.items()
}


# =============================================================================
# FORMAL PAIRED AUROC TESTS
# =============================================================================

bootstrap_differences = {}

for baseline_index, (
    baseline_name,
    baseline_score,
) in enumerate(
    global_scores.items(),
    start=1,
):

    print(
        "[BOOTSTRAP] "
        f"PRIMARY_I_rho vs "
        f"{baseline_name}",
        flush=True,
    )

    bootstrap_differences[
        baseline_name
    ] = bootstrap_auroc_difference(
        error=error,

        score_a=(
            primary_crrf_score
        ),

        score_b=(
            baseline_score
        ),

        seed_offset=(
            100 * baseline_index
        ),
    )


# =============================================================================
# PREDECLARED VERDICT
# =============================================================================

standard_aurocs = {
    name: (
        metrics[
            name
        ][
            "auroc"
        ]
    )
    for name
    in global_scores
}


strongest_global_name = max(
    standard_aurocs,
    key=(
        standard_aurocs.get
    ),
)

strongest_global_auroc = (
    standard_aurocs[
        strongest_global_name
    ]
)

primary_auroc = (
    metrics[
        "PRIMARY_I_rho"
    ][
        "auroc"
    ]
)

delta_vs_strongest = float(
    primary_auroc
    - strongest_global_auroc
)


all_ci_lower_positive = all(
    report[
        "ci95"
    ][0] > 0.0
    for report
    in bootstrap_differences.values()
)


practical_delta_pass = bool(
    delta_vs_strongest
    >= PRACTICAL_AUROC_DELTA
)


primary_pass = bool(
    all_ci_lower_positive
    and practical_delta_pass
)


standard_aurcs = {
    name: (
        metrics[
            name
        ][
            "aurc"
        ]
    )
    for name
    in global_scores
}


best_global_aurc_name = min(
    standard_aurcs,
    key=(
        standard_aurcs.get
    ),
)

best_global_aurc = (
    standard_aurcs[
        best_global_aurc_name
    ]
)

primary_aurc = (
    metrics[
        "PRIMARY_I_rho"
    ][
        "aurc"
    ]
)

aurc_support = bool(
    primary_aurc
    < best_global_aurc
)


coverage_wins = {}

for coverage in COVERAGES:
    key = f"{coverage:.2f}"

    primary_accuracy = (
        metrics[
            "PRIMARY_I_rho"
        ][
            "coverage"
        ][
            key
        ][
            "accuracy"
        ]
    )

    best_global_accuracy = max(
        metrics[
            name
        ][
            "coverage"
        ][
            key
        ][
            "accuracy"
        ]
        for name
        in global_scores
    )

    coverage_wins[
        key
    ] = {
        "primary_accuracy": float(
            primary_accuracy
        ),

        "best_global_accuracy": float(
            best_global_accuracy
        ),

        "delta_pp": float(
            100.0
            * (
                primary_accuracy
                - best_global_accuracy
            )
        ),

        "win": bool(
            primary_accuracy
            > best_global_accuracy
        ),
    }


coverage_win_count = sum(
    int(
        value["win"]
    )
    for value
    in coverage_wins.values()
)


strong_selective_support = bool(
    primary_pass
    and aurc_support
    and coverage_win_count >= 2
)


if strong_selective_support:
    verdict = (
        "STRONG_CRRF_RELIABILITY_VALUE_PASS"
    )

elif primary_pass:
    verdict = (
        "ERROR_DETECTION_PASS_"
        "SELECTIVE_SUPPORT_INCOMPLETE"
    )

else:
    verdict = (
        "CRRF_PRIMARY_RELIABILITY_VALUE_FAIL"
    )


# =============================================================================
# SAVE ARTIFACTS
# =============================================================================

per_sample_path = (
    OUT
    / "crrf_reliability_value_per_sample.npz"
)

np.savez_compressed(
    per_sample_path,

    label=labels,
    prediction=prediction,
    error=error,

    logits=logits,
    probabilities=probabilities,

    rho=rho,
    availability=availability,
    stability=stability,
    usefulness=usefulness,

    reliable_mass=reliable_mass,

    regional_probabilities=(
        regional_probabilities
    ),

    PRIMARY_I_rho=(
        primary_crrf_score
    ),

    **global_scores,

    **exploratory_crrf_scores,
)


result = {
    "audit": (
        "CRRF Reliability / "
        "Error-Detection / "
        "Selective-Prediction"
    ),

    "status": "PASS",

    "checkpoint": str(
        CKPT
    ),

    "checkpoint_epoch": int(
        checkpoint_epoch
    ),

    "checkpoint_sha256": (
        actual_checkpoint_sha
    ),

    "sample_count": int(
        len(labels)
    ),

    "error_count": int(
        error.sum()
    ),

    "error_prevalence": float(
        error.mean()
    ),

    "global_accuracy": float(
        1.0
        - error.mean()
    ),

    "official_test_used": False,

    "primary_score": (
        "I_rho = 1 - mean_r(rho_r)"
    ),

    "primary_endpoint": (
        "error-detection AUROC"
    ),

    "practical_auroc_delta_required": (
        PRACTICAL_AUROC_DELTA
    ),

    "bootstrap_replicates": (
        BOOTSTRAPS
    ),

    "metrics": metrics,

    "formal_pairwise_auroc_bootstrap": (
        bootstrap_differences
    ),

    "strongest_standard_baseline": {
        "name": (
            strongest_global_name
        ),

        "auroc": float(
            strongest_global_auroc
        ),
    },

    "primary_auroc": float(
        primary_auroc
    ),

    "primary_delta_auroc_vs_strongest": (
        delta_vs_strongest
    ),

    "all_pairwise_ci_lower_gt_zero": (
        all_ci_lower_positive
    ),

    "practical_delta_pass": (
        practical_delta_pass
    ),

    "primary_gate_pass": (
        primary_pass
    ),

    "selective_support": {
        "primary_aurc": float(
            primary_aurc
        ),

        "best_global_aurc_name": (
            best_global_aurc_name
        ),

        "best_global_aurc": float(
            best_global_aurc
        ),

        "aurc_support": (
            aurc_support
        ),

        "coverage": (
            coverage_wins
        ),

        "coverage_win_count": int(
            coverage_win_count
        ),

        "strong_selective_support": (
            strong_selective_support
        ),
    },

    "formal_verdict": verdict,

    "per_sample_artifact": {
        "path": str(
            per_sample_path
        ),

        "sha256": (
            sha256_file(
                per_sample_path
            )
        ),
    },
}


result_path = (
    OUT
    / "crrf_reliability_value_result.json"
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


# =============================================================================
# HUMAN-READABLE REPORT
# =============================================================================

print()
print("=" * 124)
print(
    "CRRF RELIABILITY / ERROR-DETECTION / "
    "SELECTIVE-PREDICTION AUDIT"
)
print("=" * 124)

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
    len(labels),
)

print(
    "Global accuracy        :",
    f"{100.0 * (1.0-error.mean()):.4f}%"
)

print(
    "Errors                 :",
    int(error.sum()),
)

print(
    "Error prevalence       :",
    f"{100.0 * error.mean():.4f}%"
)

print(
    "Official RAF test used : NO"
)

print()
print("-" * 124)

print(
    f"{'Score':38s}"
    f"{'AUROC':>12s}"
    f"{'AUPRC':>12s}"
    f"{'AURC':>12s}"
    f"{'Acc@80':>12s}"
    f"{'Acc@90':>12s}"
    f"{'Acc@95':>12s}"
)

print("-" * 124)

display_order = [
    "PRIMARY_I_rho",
    "global_1_minus_msp",
    "global_entropy",
    "global_margin_uncertainty",
    "global_energy",
    "crrf_1_minus_mean_usefulness",
    "crrf_1_minus_min_rho",
    "crrf_rho_dispersion",
    "crrf_regional_disagreement",
    "crrf_reliable_conflict",
]

for name in display_order:
    report = metrics[name]

    print(
        f"{name:38s}"
        f"{report['auroc']:12.6f}"
        f"{report['auprc']:12.6f}"
        f"{report['aurc']:12.6f}"
        f"{100*report['coverage']['0.80']['accuracy']:12.4f}"
        f"{100*report['coverage']['0.90']['accuracy']:12.4f}"
        f"{100*report['coverage']['0.95']['accuracy']:12.4f}"
    )


print()
print("-" * 124)
print("PRIMARY PAIRED AUROC TESTS")
print("-" * 124)

for name, report in (
    bootstrap_differences.items()
):
    print(
        f"I_rho - {name:30s} "
        f"mean={report['mean']:+.6f} "
        f"CI95=["
        f"{report['ci95'][0]:+.6f}, "
        f"{report['ci95'][1]:+.6f}]"
    )


print()
print(
    "Strongest standard AUROC :",
    strongest_global_name,
    f"{strongest_global_auroc:.6f}",
)

print(
    "Primary I_rho AUROC      :",
    f"{primary_auroc:.6f}",
)

print(
    "Delta vs strongest       :",
    f"{delta_vs_strongest:+.6f}",
)

print(
    "All paired CI lower > 0  :",
    all_ci_lower_positive,
)

print(
    "Practical delta >= .020  :",
    practical_delta_pass,
)

print(
    "PRIMARY GATE             :",
    (
        "PASS"
        if primary_pass
        else "FAIL"
    ),
)

print()
print(
    "Primary AURC             :",
    f"{primary_aurc:.6f}",
)

print(
    "Best global AURC         :",
    best_global_aurc_name,
    f"{best_global_aurc:.6f}",
)

print(
    "AURC support             :",
    aurc_support,
)

for key, value in (
    coverage_wins.items()
):
    print(
        f"Coverage {key}: "
        f"I_rho Acc="
        f"{100*value['primary_accuracy']:.4f}% "
        f"best-global="
        f"{100*value['best_global_accuracy']:.4f}% "
        f"delta="
        f"{value['delta_pp']:+.4f} pp "
        f"win={value['win']}"
    )

print()
print(
    "FORMAL VERDICT           :",
    verdict,
)

print()
print(
    "Saved result             :",
    result_path,
)

print(
    "Saved per-sample         :",
    per_sample_path,
)

print("=" * 124)
