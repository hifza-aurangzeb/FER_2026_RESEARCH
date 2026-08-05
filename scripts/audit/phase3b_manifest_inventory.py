"""Inventory candidate locked FER manifests without assuming their schemas."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


SEARCH_ROOTS = (
    Path("/home/hifza/Datasets"),
    Path("/home/hifza/datasets_project/Datasets"),
)

OUTPUT_JSON = Path(
    "/home/hifza/RRL_FER/audits/phase3/phase3b_manifest_inventory.json"
)

OUTPUT_TEXT = Path(
    "/home/hifza/RRL_FER/audits/phase3b_manifest_inventory.txt"
)

SUPPORTED_SUFFIXES = {
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".txt",
}


def is_candidate(path: Path) -> bool:
    name = path.name.lower()

    keywords = (
        "manifest",
        "split",
        "train",
        "val",
        "valid",
        "test",
        "metadata",
    )

    return (
        path.suffix.lower() in SUPPORTED_SUFFIXES
        and any(keyword in name for keyword in keywords)
    )


def inspect_delimited(path: Path) -> Dict[str, Any]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","

    with path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as handle:
        reader = csv.reader(handle, delimiter=delimiter)

        rows: List[List[str]] = []

        for _ in range(4):
            try:
                rows.append(next(reader))
            except StopIteration:
                break

    return {
        "format": "tsv" if delimiter == "\t" else "csv",
        "header_or_first_row": rows[0] if rows else [],
        "sample_rows": rows[1:],
    }


def inspect_jsonl(path: Path) -> Dict[str, Any]:
    records: List[Any] = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
    ) as handle:
        for _ in range(3):
            line = handle.readline()

            if not line:
                break

            line = line.strip()

            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    records.append({"unparsed": line[:500]})

    keys = []

    if records and isinstance(records[0], dict):
        keys = sorted(records[0].keys())

    return {
        "format": "jsonl",
        "keys": keys,
        "sample_records": records,
    }


def inspect_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            errors="replace",
        ) as handle:
            value = json.load(handle)

        if isinstance(value, list):
            samples = value[:3]
            keys = (
                sorted(samples[0].keys())
                if samples and isinstance(samples[0], dict)
                else []
            )

            return {
                "format": "json_list",
                "record_count": len(value),
                "keys": keys,
                "sample_records": samples,
            }

        if isinstance(value, dict):
            return {
                "format": "json_object",
                "keys": sorted(value.keys()),
                "sample": {
                    key: value[key]
                    for key in list(value.keys())[:5]
                },
            }

        return {
            "format": "json_scalar",
            "sample": value,
        }

    except Exception as error:
        return {
            "format": "json",
            "inspection_error": repr(error),
        }


def inspect_text(path: Path) -> Dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
    ) as handle:
        lines = []

        for _ in range(4):
            line = handle.readline()

            if not line:
                break

            lines.append(line.rstrip("\n"))

    return {
        "format": "text",
        "sample_lines": lines,
    }


def inspect_file(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()

    try:
        if suffix in {".csv", ".tsv"}:
            details = inspect_delimited(path)
        elif suffix == ".jsonl":
            details = inspect_jsonl(path)
        elif suffix == ".json":
            details = inspect_json(path)
        else:
            details = inspect_text(path)

    except Exception as error:
        details = {
            "inspection_error": repr(error),
        }

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        **details,
    }


def main() -> None:
    candidates: List[Path] = []

    for root in SEARCH_ROOTS:
        if not root.is_dir():
            continue

        for path in root.rglob("*"):
            if path.is_file() and is_candidate(path):
                candidates.append(path)

    candidates = sorted(set(candidates))

    records = [
        inspect_file(path)
        for path in candidates
    ]

    report = {
        "search_roots": [
            str(root)
            for root in SEARCH_ROOTS
        ],
        "candidate_count": len(records),
        "records": records,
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
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "===== RRL-FER PHASE 3B MANIFEST INVENTORY =====",
        f"Candidate count: {len(records)}",
        "",
    ]

    for index, record in enumerate(records):
        lines.append(f"[{index:03d}] {record['path']}")
        lines.append(
            f"      size: {record['size_bytes']} bytes"
        )
        lines.append(
            f"      format: {record.get('format', 'unknown')}"
        )

        if "header_or_first_row" in record:
            lines.append(
                "      header/first row: "
                + repr(record["header_or_first_row"])
            )

            for sample_index, row in enumerate(
                record.get("sample_rows", [])
            ):
                lines.append(
                    f"      row {sample_index + 1}: {row!r}"
                )

        if "keys" in record:
            lines.append(
                f"      keys: {record['keys']!r}"
            )

        if "sample_records" in record:
            for sample_index, sample in enumerate(
                record["sample_records"]
            ):
                lines.append(
                    f"      sample {sample_index + 1}: {sample!r}"
                )

        if "sample_lines" in record:
            for sample_index, sample in enumerate(
                record["sample_lines"]
            ):
                lines.append(
                    f"      line {sample_index + 1}: {sample!r}"
                )

        if "inspection_error" in record:
            lines.append(
                "      ERROR: "
                + record["inspection_error"]
            )

        lines.append("")

    OUTPUT_TEXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
