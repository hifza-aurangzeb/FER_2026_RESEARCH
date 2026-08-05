"""Inventory frozen POSTER++ model initialization and weight loading.

This audit extracts:

- model constructors;
- IR50/landmark pretrained paths;
- torch.load calls;
- state-dict extraction and key rewriting;
- strictness of load_state_dict;
- complete-model checkpoint loading;
- optimizer and resume loading.

It is read-only and does not instantiate the models.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


PROJECT = Path("/home/hifza/RRL_FER")
ROOT = (
    PROJECT
    / "third_party"
    / "posterv2_locked_v2"
)

FILES = {
    "affectnet7_training": (
        ROOT
        / "training_reference"
        / "main_affectnet7_locked_full_eval.py"
    ),
    "affectnet8_training": (
        ROOT
        / "training_reference"
        / "main_affectnet8_locked_full_eval.py"
    ),
    "rafdb_training": (
        ROOT
        / "training_reference"
        / "main_rafdb_official_code_full_eval.py"
    ),
    "fer2013_training": (
        ROOT
        / "training_reference"
        / "main_fer2013_locked_full_eval.py"
    ),
    "expw_training": (
        ROOT
        / "training_reference"
        / "main_expw_locked_full_eval.py"
    ),
    "poster7_model": (
        ROOT
        / "models"
        / "PosterV2_7cls.py"
    ),
    "poster8_model": (
        ROOT
        / "models"
        / "PosterV2_8cls.py"
    ),
    "mobilefacenet": (
        ROOT
        / "models"
        / "mobilefacenet.py"
    ),
}

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3h_posterv2_initialization_inventory.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase3h_posterv2_initialization_inventory.txt"
)

KEYWORDS = (
    "torch.load",
    "load_state_dict",
    "state_dict",
    "checkpoint",
    "resume",
    "pretrained",
    "ir50",
    "backbone",
    "face_landback",
    "landmark",
    "mobilefacenet",
    "pyramid_trans_expr",
    "strict=",
    "module.",
    "optimizer.load_state_dict",
)

CONTEXT_RADIUS = 8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def merge_windows(
    windows: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    if not windows:
        return []

    windows = sorted(windows)
    merged = [windows[0]]

    for start, end in windows[1:]:
        previous_start, previous_end = merged[-1]

        if start <= previous_end + 1:
            merged[-1] = (
                previous_start,
                max(previous_end, end),
            )
        else:
            merged.append((start, end))

    return merged


def call_name(node: ast.Call) -> str:
    function = node.func

    if isinstance(function, ast.Name):
        return function.id

    if isinstance(function, ast.Attribute):
        parts = []
        current = function

        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value

        if isinstance(current, ast.Name):
            parts.append(current.id)

        return ".".join(reversed(parts))

    return "<unknown>"


def source_segment(
    text: str,
    node: ast.AST,
) -> str:
    segment = ast.get_source_segment(
        text,
        node,
    )

    if segment is not None:
        return segment

    return ast.unparse(node)


def inspect_file(
    key: str,
    path: Path,
) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing frozen source: {path}"
        )

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()
    matching_lines = []

    for index, line in enumerate(lines):
        lowered = line.lower()

        matched_keywords = [
            keyword
            for keyword in KEYWORDS
            if keyword.lower() in lowered
        ]

        if matched_keywords:
            matching_lines.append(
                {
                    "line": index + 1,
                    "keywords": matched_keywords,
                    "text": line,
                }
            )

    windows = merge_windows(
        [
            (
                max(
                    0,
                    int(item["line"])
                    - 1
                    - CONTEXT_RADIUS,
                ),
                min(
                    len(lines),
                    int(item["line"])
                    + CONTEXT_RADIUS,
                ),
            )
            for item in matching_lines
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

    tree = ast.parse(
        text,
        filename=str(path),
    )

    important_calls = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        name = call_name(node)

        if any(
            token in name.lower()
            for token in (
                "load",
                "state_dict",
                "pyramid_trans",
                "backbone",
                "mobilefacenet",
            )
        ):
            important_calls.append(
                {
                    "line": int(
                        getattr(node, "lineno", -1)
                    ),
                    "name": name,
                    "source": source_segment(
                        text,
                        node,
                    ),
                }
            )

    important_calls.sort(
        key=lambda item: int(item["line"])
    )

    return {
        "key": key,
        "path": str(path),
        "sha256": sha256_file(path),
        "matching_line_count": len(
            matching_lines
        ),
        "matching_lines": matching_lines,
        "contexts": contexts,
        "important_calls": important_calls,
    }


def render(
    records: Dict[str, Dict[str, object]],
) -> str:
    lines = [
        "===== PHASE 3H POSTER++ INITIALIZATION INVENTORY =====",
        "",
    ]

    for key, record in records.items():
        lines.extend(
            [
                "=" * 88,
                f"SOURCE: {key}",
                "=" * 88,
                f"path: {record['path']}",
                f"sha256: {record['sha256']}",
                "",
                "----- IMPORTANT CALLS -----",
            ]
        )

        calls = record["important_calls"]

        if not calls:
            lines.append(
                "[NONE]"
            )

        for call in calls:
            compact = " ".join(
                str(call["source"]).split()
            )

            lines.append(
                f"line {call['line']}: "
                f"{compact}"
            )

        lines.append("")
        lines.append(
            "----- SOURCE CONTEXTS -----"
        )

        contexts = record["contexts"]

        if not contexts:
            lines.append(
                "[NO MATCHING CONTEXTS]"
            )

        for context in contexts:
            lines.append(
                f"[CONTEXT] lines "
                f"{context['start_line']}-"
                f"{context['end_line']}"
            )

            for item in context["lines"]:
                lines.append(
                    f"{int(item['line']):05d}: "
                    f"{item['text']}"
                )

            lines.append("")

    lines.extend(
        [
            "=" * 88,
            "FINAL STATUS: PASS",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    records = {
        key: inspect_file(key, path)
        for key, path in FILES.items()
    }

    report = {
        "status": "PASS",
        "source_root": str(ROOT),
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

    text = render(records)

    OUTPUT_TEXT.write_text(
        text,
        encoding="utf-8",
    )

    print(text, end="")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
