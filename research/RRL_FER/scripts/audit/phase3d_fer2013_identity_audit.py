"""Audit FER2013 canonical manifest identity fields."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Dict, List


PROJECT = Path("/home/hifza/RRL_FER")

PROTOCOL_ROOT = Path(
    "/home/hifza/Datasets/FER_locked/"
    "FER2013_CANONICAL_v1/protocol_v1"
)

MANIFESTS = {
    split: PROTOCOL_ROOT / f"{split}.csv"
    for split in ("train", "val", "test")
}

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3d_fer2013_identity_audit.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase3d_fer2013_identity_audit.txt"
)


def duplicate_groups(
    rows: List[Dict[str, str]],
    column: str,
) -> Dict[str, List[Dict[str, str]]]:
    groups: Dict[str, List[Dict[str, str]]] = (
        defaultdict(list)
    )

    for row in rows:
        groups[row[column]].append(row)

    return {
        key: values
        for key, values in groups.items()
        if len(values) > 1
    }


def compact_row(
    row: Dict[str, str],
) -> Dict[str, str]:
    return {
        "row_index": row["row_index"],
        "image": row["image"],
        "path": row["path"],
        "label": row["label"],
        "class_name": row["class_name"],
        "sha256": row["sha256"],
        "source_path": row["source_path"],
    }


def main() -> None:
    reports = {}
    overall_status = "PASS"

    lines = [
        "===== FER2013 CANONICAL IDENTITY AUDIT =====",
        "",
    ]

    for split, manifest in MANIFESTS.items():
        if not manifest.is_file():
            raise FileNotFoundError(manifest)

        with manifest.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            rows = list(csv.DictReader(handle))

        duplicate_images = duplicate_groups(
            rows,
            "image",
        )

        duplicate_paths = duplicate_groups(
            rows,
            "path",
        )

        duplicate_row_indices = duplicate_groups(
            rows,
            "row_index",
        )

        image_label_conflicts = {}

        for image_name, group in duplicate_images.items():
            labels = {
                row["label"]
                for row in group
            }

            if len(labels) > 1:
                image_label_conflicts[image_name] = [
                    compact_row(row)
                    for row in group
                ]

        split_status = (
            "PASS"
            if not duplicate_paths
            and not duplicate_row_indices
            else "FAIL"
        )

        if split_status != "PASS":
            overall_status = "FAIL"

        example_groups = {}

        for image_name in sorted(
            duplicate_images
        )[:10]:
            example_groups[image_name] = [
                compact_row(row)
                for row in duplicate_images[image_name]
            ]

        reports[split] = {
            "status": split_status,
            "manifest": str(manifest),
            "row_count": len(rows),
            "unique_image_count": len(
                {
                    row["image"]
                    for row in rows
                }
            ),
            "unique_path_count": len(
                {
                    row["path"]
                    for row in rows
                }
            ),
            "duplicate_image_group_count": len(
                duplicate_images
            ),
            "duplicate_path_group_count": len(
                duplicate_paths
            ),
            "duplicate_row_index_group_count": len(
                duplicate_row_indices
            ),
            "duplicate_image_label_conflict_count": len(
                image_label_conflicts
            ),
            "duplicate_image_examples": (
                example_groups
            ),
            "image_label_conflict_examples": {
                key: image_label_conflicts[key]
                for key in sorted(
                    image_label_conflicts
                )[:10]
            },
        }

        lines.extend(
            [
                f"[{split.upper()}] {split_status}",
                f"  rows: {len(rows)}",
                (
                    "  duplicate image-name groups: "
                    f"{len(duplicate_images)}"
                ),
                (
                    "  duplicate path groups: "
                    f"{len(duplicate_paths)}"
                ),
                (
                    "  duplicate row-index groups: "
                    f"{len(duplicate_row_indices)}"
                ),
                (
                    "  duplicate-name label conflicts: "
                    f"{len(image_label_conflicts)}"
                ),
                "",
            ]
        )

    report = {
        "status": overall_status,
        "identity_decision": (
            "Use canonical manifest path as the stable "
            "sample ID within each split."
        ),
        "splits": reports,
    }

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    lines.extend(
        [
            f"FINAL STATUS: {overall_status}",
            (
                "IDENTITY DECISION: use path, not image basename."
            ),
        ]
    )

    OUTPUT_TEXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")

    if overall_status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
