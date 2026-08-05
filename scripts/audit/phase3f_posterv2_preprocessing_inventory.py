"""Inventory POSTER++ preprocessing and augmentation source contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple


PROJECT = Path("/home/hifza/RRL_FER")

ROOTS = (
    Path("/home/hifza/POSTER_V2"),
    PROJECT / "third_party" / "posterv2_locked_v2",
)

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3f_posterv2_preprocessing_inventory.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase3f_posterv2_preprocessing_inventory.txt"
)

PATTERNS: Dict[str, re.Pattern[str]] = {
    "compose": re.compile(r"\b(?:transforms\.)?Compose\s*\("),
    "resize": re.compile(
        r"\b(?:transforms\.)?(?:Resize|RandomResizedCrop)\s*\("
    ),
    "crop": re.compile(
        r"\b(?:CenterCrop|RandomCrop|RandomResizedCrop)\s*\("
    ),
    "horizontal_flip": re.compile(
        r"\b(?:transforms\.)?RandomHorizontalFlip\s*\("
    ),
    "random_erasing": re.compile(
        r"\b(?:transforms\.)?RandomErasing\s*\("
    ),
    "tensor_conversion": re.compile(
        r"\b(?:transforms\.)?(?:ToTensor|PILToTensor)\s*\("
    ),
    "normalization": re.compile(
        r"\b(?:transforms\.)?Normalize\s*\("
    ),
    "functional_normalization": re.compile(
        r"\b(?:normalize|TF\.normalize)\s*\("
    ),
    "image_size": re.compile(
        r"\b(?:image_size|img_size|input_size|crop_size)\b",
        re.IGNORECASE,
    ),
    "mean_std": re.compile(
        r"\b(?:mean|std)\b",
        re.IGNORECASE,
    ),
    "interpolation": re.compile(
        r"\b(?:InterpolationMode|interpolation|BILINEAR|BICUBIC)\b"
    ),
    "pixel_scaling": re.compile(
        r"(?:/|div\s*\()\s*255(?:\.0)?\b"
    ),
    "loader_transform": re.compile(
        r"\b(?:transform|train_transform|test_transform|"
        r"val_transform)\s*="
    ),
}

EXCLUDED_PARTS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "logs",
    "results",
    "checkpoints",
    "weights",
}

CONTEXT_RADIUS = 4


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def should_include(path: Path) -> bool:
    return (
        path.suffix == ".py"
        and not any(
            part in EXCLUDED_PARTS
            for part in path.parts
        )
    )


def merge_windows(
    windows: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    if not windows:
        return []

    ordered = sorted(windows)
    merged: List[Tuple[int, int]] = [
        ordered[0]
    ]

    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]

        if start <= previous_end + 1:
            merged[-1] = (
                previous_start,
                max(previous_end, end),
            )
        else:
            merged.append((start, end))

    return merged


def inspect_file(
    root: Path,
    path: Path,
) -> Dict[str, object] | None:
    try:
        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return None

    lines = text.splitlines()
    matches = []

    for line_index, line in enumerate(lines):
        categories = [
            name
            for name, pattern in PATTERNS.items()
            if pattern.search(line)
        ]

        if categories:
            matches.append(
                {
                    "line": line_index + 1,
                    "categories": categories,
                    "text": line.rstrip(),
                }
            )

    if not matches:
        return None

    windows = merge_windows(
        [
            (
                max(0, int(match["line"]) - 1 - CONTEXT_RADIUS),
                min(
                    len(lines),
                    int(match["line"]) + CONTEXT_RADIUS,
                ),
            )
            for match in matches
        ]
    )

    contexts = []

    for start, end in windows:
        contexts.append(
            {
                "start_line": start + 1,
                "end_line": end,
                "lines": [
                    {
                        "line": index + 1,
                        "text": lines[index],
                    }
                    for index in range(start, end)
                ],
            }
        )

    return {
        "root": str(root),
        "path": str(path),
        "relative_path": str(
            path.relative_to(root)
        ),
        "sha256": file_sha256(path),
        "match_count": len(matches),
        "matches": matches,
        "contexts": contexts,
    }


def main() -> None:
    records: List[Dict[str, object]] = []

    for root in ROOTS:
        if not root.is_dir():
            print(f"[MISSING ROOT] {root}")
            continue

        for path in sorted(root.rglob("*.py")):
            if not should_include(path):
                continue

            record = inspect_file(root, path)

            if record is not None:
                records.append(record)

    category_counts = {
        category: 0
        for category in PATTERNS
    }

    for record in records:
        for match in record["matches"]:
            for category in match["categories"]:
                category_counts[category] += 1

    report = {
        "status": "PASS",
        "roots": [str(root) for root in ROOTS],
        "matching_file_count": len(records),
        "category_counts": category_counts,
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
        )
        + "\n",
        encoding="utf-8",
    )

    output_lines = [
        "===== POSTER++ PREPROCESSING SOURCE INVENTORY =====",
        "",
        "Roots:",
        *[
            f"  - {root}"
            for root in ROOTS
        ],
        "",
        f"Matching files: {len(records)}",
        "",
        "Category counts:",
        *[
            f"  {name}: {count}"
            for name, count
            in sorted(category_counts.items())
        ],
        "",
    ]

    for record in records:
        output_lines.append(
            f"[FILE] {record['path']}"
        )
        output_lines.append(
            f"  relative: {record['relative_path']}"
        )
        output_lines.append(
            f"  sha256: {record['sha256']}"
        )

        for context in record["contexts"]:
            output_lines.append(
                "  --- "
                f"lines {context['start_line']}-"
                f"{context['end_line']} ---"
            )

            for item in context["lines"]:
                output_lines.append(
                    f"  {int(item['line']):05d}: "
                    f"{item['text']}"
                )

        output_lines.append("")

    output_lines.extend(
        [
            "FINAL STATUS: PASS",
            f"JSON report: {OUTPUT_JSON}",
        ]
    )

    OUTPUT_TEXT.write_text(
        "\n".join(output_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(output_lines))


if __name__ == "__main__":
    main()
