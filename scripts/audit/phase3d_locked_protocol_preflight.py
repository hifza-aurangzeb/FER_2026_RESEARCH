"""Read-only preflight for every registered locked FER protocol.

The audit validates:

- manifest existence and SHA-256;
- complete manifest parsing;
- label range and class coverage;
- protocol/split contracts;
- deterministic first/middle/last and class-representative samples;
- image-path existence;
- PIL decoding and RGB conversion.

This does not scan every image file. Full image-validity checks remain
grounded in the locked dataset audits.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence

from PIL import Image

from rrlfer.data import (
    LOCKED_PROTOCOLS,
    LockedManifestRecord,
    LockedProtocolSplit,
    load_locked_manifest_records,
)


PROJECT = Path("/home/hifza/RRL_FER")

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3d_locked_protocol_preflight.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase3d_locked_protocol_preflight.txt"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def representative_indices(
    records: Sequence[LockedManifestRecord],
    num_classes: int,
) -> List[int]:
    """Select endpoints, midpoint, and one sample per observed class."""

    selected = {
        0,
        len(records) // 2,
        len(records) - 1,
    }

    first_by_label: Dict[int, int] = {}

    for index, record in enumerate(records):
        if record.label not in first_by_label:
            first_by_label[record.label] = index

        if len(first_by_label) == num_classes:
            break

    selected.update(first_by_label.values())

    return sorted(selected)


def inspect_image(
    record: LockedManifestRecord,
    index: int,
) -> Dict[str, object]:
    path = record.image_path

    if not path.is_file():
        raise FileNotFoundError(
            "Representative locked image is missing: "
            f"sample_id={record.sample_id}, path={path}"
        )

    with Image.open(path) as image:
        original_mode = image.mode
        original_size = image.size
        original_format = image.format

        image.load()

        rgb = image.convert("RGB")
        rgb_size = rgb.size
        rgb_mode = rgb.mode

    if rgb_mode != "RGB":
        raise AssertionError(
            f"RGB conversion failed for {path}"
        )

    if rgb_size[0] <= 0 or rgb_size[1] <= 0:
        raise AssertionError(
            f"Invalid decoded image dimensions for {path}"
        )

    return {
        "record_index": index,
        "sample_id": record.sample_id,
        "path": str(path),
        "label": record.label,
        "class_name": record.class_name,
        "original_mode": original_mode,
        "original_size": list(original_size),
        "format": original_format,
        "rgb_size": list(rgb_size),
    }


def audit_split(
    specification: LockedProtocolSplit,
) -> Dict[str, object]:
    started = time.perf_counter()

    manifest = specification.manifest_path

    if not manifest.is_file():
        raise FileNotFoundError(
            f"Registered manifest is missing: {manifest}"
        )

    records = load_locked_manifest_records(
        specification
    )

    label_histogram = Counter(
        record.label
        for record in records
    )

    observed_labels = sorted(label_histogram)
    expected_labels = list(
        range(specification.num_classes)
    )

    missing_labels = sorted(
        set(expected_labels) - set(observed_labels)
    )

    unexpected_labels = sorted(
        set(observed_labels) - set(expected_labels)
    )

    if unexpected_labels:
        raise AssertionError(
            f"{specification.key}:{specification.split} "
            f"contains unexpected labels {unexpected_labels}."
        )

    # Every training split must cover the complete class space.
    if (
        specification.split == "train"
        and missing_labels
    ):
        raise AssertionError(
            f"{specification.key}:train is missing labels "
            f"{missing_labels}."
        )

    indices = representative_indices(
        records,
        specification.num_classes,
    )

    representative_samples = [
        inspect_image(
            records[index],
            index,
        )
        for index in indices
    ]

    elapsed = time.perf_counter() - started

    return {
        "key": specification.key,
        "dataset": specification.dataset,
        "protocol": specification.protocol,
        "split": specification.split,
        "num_classes": specification.num_classes,
        "manifest_path": str(manifest),
        "manifest_size_bytes": manifest.stat().st_size,
        "manifest_sha256": sha256_file(manifest),
        "record_count": len(records),
        "label_histogram": {
            str(label): int(label_histogram[label])
            for label in expected_labels
        },
        "observed_labels": observed_labels,
        "missing_labels": missing_labels,
        "representative_sample_count": len(
            representative_samples
        ),
        "representative_samples": (
            representative_samples
        ),
        "elapsed_seconds": elapsed,
    }


def render_text(
    split_reports: Sequence[Dict[str, object]],
    elapsed_seconds: float,
) -> str:
    lines = [
        "===== RRL-FER PHASE 3D LOCKED PROTOCOL PREFLIGHT =====",
        "",
    ]

    total_records = 0

    for report in split_reports:
        total_records += int(report["record_count"])

        split_name = (
            f"{report['key']}:{report['split']}"
        )

        lines.append(
            f"[PASS] {split_name}"
        )
        lines.append(
            f"       dataset:  {report['dataset']}"
        )
        lines.append(
            f"       protocol: {report['protocol']}"
        )
        lines.append(
            f"       records:  {report['record_count']}"
        )
        lines.append(
            f"       classes:  {report['num_classes']}"
        )
        lines.append(
            "       histogram: "
            + json.dumps(
                report["label_histogram"],
                sort_keys=True,
            )
        )
        lines.append(
            "       missing labels: "
            + repr(report["missing_labels"])
        )
        lines.append(
            "       representative images decoded: "
            + str(
                report["representative_sample_count"]
            )
        )
        lines.append(
            "       manifest SHA-256: "
            + str(report["manifest_sha256"])
        )
        lines.append(
            "       elapsed: "
            f"{float(report['elapsed_seconds']):.3f}s"
        )
        lines.append("")

    lines.extend(
        [
            "===== SUMMARY =====",
            f"Registered splits: {len(split_reports)}",
            f"Manifest rows parsed: {total_records}",
            f"Total elapsed: {elapsed_seconds:.3f}s",
            "",
            "FINAL STATUS: PASS",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    overall_start = time.perf_counter()

    split_reports: List[Dict[str, object]] = []

    for lookup_key in sorted(LOCKED_PROTOCOLS):
        specification = LOCKED_PROTOCOLS[
            lookup_key
        ]

        print(
            "[RUN] "
            f"{specification.key}:"
            f"{specification.split}"
        )

        report = audit_split(specification)
        split_reports.append(report)

        print(
            "[PASS] "
            f"{specification.key}:"
            f"{specification.split} "
            f"records={report['record_count']} "
            f"decoded={report['representative_sample_count']}"
        )

    elapsed = time.perf_counter() - overall_start

    report = {
        "status": "PASS",
        "registered_split_count": len(
            split_reports
        ),
        "total_manifest_rows": sum(
            int(item["record_count"])
            for item in split_reports
        ),
        "elapsed_seconds": elapsed,
        "splits": split_reports,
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

    rendered = render_text(
        split_reports,
        elapsed,
    )

    OUTPUT_TEXT.write_text(
        rendered,
        encoding="utf-8",
    )

    print()
    print(rendered, end="")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
