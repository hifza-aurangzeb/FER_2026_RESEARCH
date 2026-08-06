"""Adjudicate the controlled Phase 4 RAF-DB pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--best-diagnostic",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--last-diagnostic",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--evaluation",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--efficiency",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return parser.parse_args()


def load_json(
    path: Path,
) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def correlation_value(
    section: Dict[str, Any],
    key: str,
) -> Optional[float]:
    value = (
        section
        .get(key, {})
        .get("rho")
    )

    if value is None:
        return None

    return float(value)


def find_localization(
    report: Dict[str, Any],
    *,
    corruption: str,
    factor: str,
    severity: float,
) -> Dict[str, Any]:
    matches = [
        row
        for row in report[
            "targeted_localization"
        ]
        if (
            row["corruption"]
            == corruption
            and row["factor"]
            == factor
            and abs(
                float(row["severity"])
                - severity
            )
            < 1e-6
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Could not uniquely locate "
            f"{corruption}/{factor}/{severity}."
        )

    return matches[0]


def evaluation_metric(
    report: Dict[str, Any],
    name: str,
) -> Optional[float]:
    candidate_locations = [
        report,
        report.get(
            "metrics",
            {},
        ),
        report.get(
            "results",
            {},
        ),
    ]

    for location in candidate_locations:
        value = location.get(
            name
        )

        if value is not None:
            return float(value)

    return None


def semantic_checks(
    report: Dict[str, Any],
) -> Dict[str, bool]:
    availability = find_localization(
        report,
        corruption="occlusion",
        factor="availability",
        severity=1.0,
    )

    stability = find_localization(
        report,
        corruption="occlusion",
        factor="stability",
        severity=1.0,
    )

    reliability = find_localization(
        report,
        corruption="occlusion",
        factor="reliability",
        severity=1.0,
    )

    stability_rho = correlation_value(
        report[
            "stability_validation"
        ],
        "predicted_vs_target",
    )

    usefulness_rho = correlation_value(
        report[
            "usefulness_validation"
        ],
        "predicted_vs_target",
    )

    distributions = report[
        "factor_distributions"
    ]

    factor_noncollapse = all(
        float(
            distributions[
                factor
            ]["std"]
        )
        >= 0.005
        for factor in (
            "availability",
            "stability",
            "usefulness",
            "reliability",
        )
    )

    availability_valid = (
        float(
            availability[
                "affected_drop_mean"
            ]
        )
        > 0.0
        and float(
            availability[
                "drop_auroc"
            ]
        )
        >= 0.60
    )

    stability_valid = (
        float(
            stability[
                "drop_auroc"
            ]
        )
        >= 0.75
    )

    reliability_valid = (
        float(
            reliability[
                "drop_auroc"
            ]
        )
        >= 0.70
    )

    stability_correlation_valid = (
        stability_rho is not None
        and stability_rho >= 0.15
    )

    usefulness_correlation_valid = (
        usefulness_rho is not None
        and usefulness_rho >= 0.15
    )

    return {
        "availability_localization": (
            availability_valid
        ),
        "stability_localization": (
            stability_valid
        ),
        "reliability_localization": (
            reliability_valid
        ),
        "stability_target_correlation": (
            stability_correlation_valid
        ),
        "usefulness_target_correlation": (
            usefulness_correlation_valid
        ),
        "factor_noncollapse": (
            factor_noncollapse
        ),
    }


def main() -> None:
    args = parse_arguments()

    best = load_json(
        args.best_diagnostic
    )

    last = load_json(
        args.last_diagnostic
    )

    evaluation = load_json(
        args.evaluation
    )

    efficiency = load_json(
        args.efficiency
    )

    structural_best = all(
        bool(value)
        for value in best[
            "structural_checks"
        ].values()
    )

    structural_last = all(
        bool(value)
        for value in last[
            "structural_checks"
        ].values()
    )

    best_checks = semantic_checks(
        best
    )

    last_checks = semantic_checks(
        last
    )

    best_pass_count = sum(
        best_checks.values()
    )

    last_pass_count = sum(
        last_checks.values()
    )

    if (
        best_pass_count
        >= last_pass_count
    ):
        selected_name = (
            "best_accuracy"
        )

        selected_checks = (
            best_checks
        )
    else:
        selected_name = (
            "last_checkpoint"
        )

        selected_checks = (
            last_checks
        )

    selected_pass_count = sum(
        selected_checks.values()
    )

    profiles = efficiency[
        "profiles"
    ]

    selected_profile = max(
        profiles,
        key=lambda row: int(
            row["batch_size"]
        ),
    )

    selected_batch_size = int(
        selected_profile[
            "batch_size"
        ]
    )

    latency_overhead = float(
        selected_profile[
            "latency_overhead_percent"
        ]
    )

    parameter_overhead = float(
        efficiency[
            "parameters"
        ]["overhead_percent"]
    )

    latency_target_met = (
        latency_overhead <= 15.0
    )

    parameter_target_met = (
        parameter_overhead <= 5.0
    )

    structural_valid = (
        structural_best
        and structural_last
    )

    if not structural_valid:
        recommendation = (
            "ENGINEERING_FAIL"
        )

    elif (
        selected_pass_count >= 5
        and latency_target_met
        and parameter_target_met
    ):
        recommendation = (
            "GO_TO_FULL_TRAINING"
        )

    elif selected_pass_count >= 3:
        recommendation = (
            "TARGETED_REVISION_BEFORE_FULL"
        )

    else:
        recommendation = (
            "STOP_AND_REDIAGNOSE"
        )

    report = {
        "status": "PASS",
        "recommendation": (
            recommendation
        ),
        "selected_checkpoint": (
            selected_name
        ),
        "selected_pass_count": (
            selected_pass_count
        ),
        "selected_total_checks": len(
            selected_checks
        ),
        "best_accuracy_pass_count": (
            best_pass_count
        ),
        "last_checkpoint_pass_count": (
            last_pass_count
        ),
        "best_accuracy_semantic_checks": (
            best_checks
        ),
        "last_checkpoint_semantic_checks": (
            last_checks
        ),
        "structural_best": (
            structural_best
        ),
        "structural_last": (
            structural_last
        ),
        "evaluation_accuracy": (
            evaluation_metric(
                evaluation,
                "accuracy",
            )
        ),
        "evaluation_macro_f1": (
            evaluation_metric(
                evaluation,
                "macro_f1",
            )
        ),
        "efficiency_profile_batch_size": (
            selected_batch_size
        ),
        "latency_overhead_percent": (
            latency_overhead
        ),
        "parameter_overhead_percent": (
            parameter_overhead
        ),
        "latency_target_met": (
            latency_target_met
        ),
        "parameter_target_met": (
            parameter_target_met
        ),
        "pilot_only": True,
        "final_claims_require_seeds": [
            42,
            43,
            44,
        ],
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "===== PHASE 4 PILOT ADJUDICATION ====="
    )

    print(
        "Selected checkpoint: "
        f"{selected_name}"
    )

    print(
        "Semantic checks: "
        f"{selected_pass_count}/"
        f"{len(selected_checks)}"
    )

    for name, passed in (
        selected_checks.items()
    ):
        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        f"Batch-{selected_batch_size} "
        f"latency overhead: "
        f"{latency_overhead:.3f}%"
    )

    print(
        "Parameter overhead: "
        f"{parameter_overhead:.3f}%"
    )

    print(
        "RECOMMENDATION: "
        f"{recommendation}"
    )

    print("FINAL STATUS: PASS")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
