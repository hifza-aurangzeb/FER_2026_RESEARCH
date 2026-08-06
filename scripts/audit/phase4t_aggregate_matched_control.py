"""Aggregate the Phase 4T full-versus-fusion-disabled experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(
    "audits/phase4/"
    "phase4t_matched_control_e20_s42"
)

VARIANTS = {
    "full_rrlp": True,
    "fusion_disabled": False,
}


def load_summary(directory: Path):
    path = directory / "training_summary.json"

    if not path.is_file():
        raise RuntimeError(
            f"Missing training summary: {path}"
        )

    return path, json.loads(
        path.read_text(encoding="utf-8")
    )


def main() -> None:
    rows = []

    for name, expected_fusion in VARIANTS.items():
        directory = ROOT / name
        path, summary = load_summary(directory)

        if summary.get("status") != "PASS":
            raise RuntimeError(
                f"{name}: status is not PASS."
            )

        if int(
            summary.get(
                "completed_epoch_count",
                -1,
            )
        ) != 20:
            raise RuntimeError(
                f"{name}: expected 20 epochs."
            )

        config = summary["config"]

        checks = {
            "evaluation_split": (
                config.get(
                    "evaluation_split_override"
                )
                == "train"
            ),
            "subtrain_count": (
                len(
                    config.get(
                        "train_indices"
                    )
                    or []
                )
                == 10429
            ),
            "internal_validation_count": (
                len(
                    config.get(
                        "evaluation_indices"
                    )
                    or []
                )
                == 1842
            ),
            "scale": (
                abs(
                    float(
                        config.get(
                            "initial_residual_scale"
                        )
                    )
                    - 0.128
                )
                < 1e-10
            ),
            "fusion_flag": (
                config.get(
                    "classification_fusion_enabled"
                )
                is expected_fusion
            ),
        }

        failed = [
            key
            for key, passed in checks.items()
            if not passed
        ]

        if failed:
            raise RuntimeError(
                f"{name}: protocol failures={failed}"
            )

        rows.append(
            {
                "variant": name,
                "classification_fusion_enabled": (
                    expected_fusion
                ),
                "best_accuracy": float(
                    summary["best_accuracy"]
                ),
                "best_macro_f1": float(
                    summary["best_macro_f1"]
                ),
                "completed_epochs": 20,
                "training_summary": str(path),
            }
        )

    by_name = {
        row["variant"]: row
        for row in rows
    }

    full = by_name["full_rrlp"]
    control = by_name["fusion_disabled"]

    delta_accuracy = (
        full["best_accuracy"]
        - control["best_accuracy"]
    )

    delta_macro_f1 = (
        full["best_macro_f1"]
        - control["best_macro_f1"]
    )

    report = {
        "status": "PASS",
        "scientific_status": (
            "MATCHED_INTERNAL_CONTROL_"
            "NOT_FINAL_TEST_RESULT"
        ),
        "official_test_used": False,
        "rows": rows,
        "full_minus_control": {
            "accuracy": delta_accuracy,
            "macro_f1": delta_macro_f1,
            "accuracy_percentage_points": (
                100.0 * delta_accuracy
            ),
            "macro_f1_percentage_points": (
                100.0 * delta_macro_f1
            ),
        },
    }

    csv_path = ROOT / "phase4t_matched_control.csv"
    json_path = ROOT / "phase4t_matched_control.json"
    md_path = ROOT / "phase4t_matched_control.md"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 4T Matched Fusion Control",
        "",
        "| Variant | Fusion active | Accuracy (%) "
        "| Macro-F1 (%) |",
        "| --- | --- | ---: | ---: |",
    ]

    for row in rows:
        lines.append(
            "| "
            f"{row['variant']} | "
            f"{row['classification_fusion_enabled']} | "
            f"{100.0 * row['best_accuracy']:.4f} | "
            f"{100.0 * row['best_macro_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "Full minus control:",
            "",
            f"- Accuracy: "
            f"{100.0 * delta_accuracy:+.4f} pp",
            f"- Macro-F1: "
            f"{100.0 * delta_macro_f1:+.4f} pp",
            "",
            "Official RAF-DB test used: no",
            "",
            "FINAL STATUS: PASS",
        ]
    )

    md_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(md_path.read_text(encoding="utf-8"))
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
