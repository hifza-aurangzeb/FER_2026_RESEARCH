"""Extract the exact frozen POSTER++ training recipes.

The audit records:

- important command-line defaults;
- model construction;
- loss construction;
- SAM and base-optimizer construction;
- scheduler construction and stepping;
- DataLoader arguments;
- early-stopping logic;
- checkpoint and resume behavior.

This script is read-only.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT = Path("/home/hifza/RRL_FER")

REFERENCE_ROOT = (
    PROJECT
    / "third_party"
    / "posterv2_locked_v2"
    / "training_reference"
)

FILES = {
    "affectnet7": (
        REFERENCE_ROOT
        / "main_affectnet7_locked_full_eval.py"
    ),
    "affectnet8": (
        REFERENCE_ROOT
        / "main_affectnet8_locked_full_eval.py"
    ),
    "rafdb": (
        REFERENCE_ROOT
        / "main_rafdb_official_code_full_eval.py"
    ),
    "fer2013": (
        REFERENCE_ROOT
        / "main_fer2013_locked_full_eval.py"
    ),
    "expw": (
        REFERENCE_ROOT
        / "main_expw_locked_full_eval.py"
    ),
}

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3j_posterv2_training_recipe_inventory.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase3j_posterv2_training_recipe_inventory.txt"
)

RELEVANT_ARGUMENT_TERMS = (
    "batch",
    "epoch",
    "patience",
    "lr",
    "learning",
    "rho",
    "gamma",
    "weight_decay",
    "worker",
    "seed",
    "resume",
    "eval",
    "output",
    "device",
)

RELEVANT_CALL_NAMES = {
    "pyramid_trans_expr2",
    "CrossEntropyLoss",
    "SAM",
    "Adam",
    "ExponentialLR",
    "DataLoader",
    "save",
    "load",
    "load_state_dict",
    "step",
    "first_step",
    "second_step",
}

EARLY_STOPPING_TERMS = (
    "patience",
    "epochs_without",
    "early stop",
    "early_stop",
    "best_accuracy",
    "best_macro",
    "scheduler.step",
)

CONTEXT_RADIUS = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def call_name(node: ast.Call) -> str:
    function = node.func

    if isinstance(function, ast.Name):
        return function.id

    if isinstance(function, ast.Attribute):
        return function.attr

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


def literal_or_source(
    text: str,
    node: ast.AST,
) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return source_segment(text, node)


def merge_windows(
    windows: List[List[int]],
) -> List[List[int]]:
    if not windows:
        return []

    ordered = sorted(windows)
    merged = [ordered[0]]

    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]

        if start <= previous_end + 1:
            merged[-1] = [
                previous_start,
                max(previous_end, end),
            ]
        else:
            merged.append([start, end])

    return merged


def extract_arguments(
    text: str,
    tree: ast.AST,
) -> List[Dict[str, Any]]:
    arguments: List[Dict[str, Any]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if call_name(node) != "add_argument":
            continue

        options = []

        for argument in node.args:
            try:
                value = ast.literal_eval(argument)
            except Exception:
                continue

            if isinstance(value, str):
                options.append(value)

        searchable = " ".join(options).lower()

        if not any(
            term in searchable
            for term in RELEVANT_ARGUMENT_TERMS
        ):
            continue

        keyword_values = {
            keyword.arg: literal_or_source(
                text,
                keyword.value,
            )
            for keyword in node.keywords
            if keyword.arg is not None
        }

        arguments.append(
            {
                "line": int(node.lineno),
                "options": options,
                "keywords": keyword_values,
                "source": source_segment(
                    text,
                    node,
                ),
            }
        )

    arguments.sort(
        key=lambda record: int(record["line"])
    )

    return arguments


def extract_calls(
    text: str,
    tree: ast.AST,
) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        name = call_name(node)

        if name not in RELEVANT_CALL_NAMES:
            continue

        source = source_segment(
            text,
            node,
        )

        lowered = source.lower()

        if name == "step" and not any(
            token in lowered
            for token in (
                "scheduler",
                "optimizer",
                "first_step",
                "second_step",
            )
        ):
            continue

        calls.append(
            {
                "line": int(node.lineno),
                "name": name,
                "source": source,
            }
        )

    calls.sort(
        key=lambda record: int(record["line"])
    )

    return calls


def extract_contexts(
    lines: List[str],
) -> List[Dict[str, Any]]:
    matched_indices = []

    for index, line in enumerate(lines):
        lowered = line.lower()

        if any(
            term in lowered
            for term in EARLY_STOPPING_TERMS
        ):
            matched_indices.append(index)

    windows = merge_windows(
        [
            [
                max(0, index - CONTEXT_RADIUS),
                min(
                    len(lines),
                    index + CONTEXT_RADIUS + 1,
                ),
            ]
            for index in matched_indices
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
                        "line": line_index + 1,
                        "text": lines[line_index],
                    }
                    for line_index
                    in range(start, end)
                ],
            }
        )

    return contexts


def inspect_file(
    key: str,
    path: Path,
) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()

    tree = ast.parse(
        text,
        filename=str(path),
    )

    return {
        "key": key,
        "path": str(path),
        "sha256": sha256_file(path),
        "arguments": extract_arguments(
            text,
            tree,
        ),
        "calls": extract_calls(
            text,
            tree,
        ),
        "early_stopping_contexts": (
            extract_contexts(lines)
        ),
    }


def compact(source: str) -> str:
    return " ".join(source.split())


def render(
    records: Dict[str, Dict[str, Any]],
) -> str:
    lines = [
        "===== PHASE 3J EXACT POSTER++ TRAINING RECIPES =====",
        "",
    ]

    for key in FILES:
        record = records[key]

        lines.extend(
            [
                "=" * 88,
                f"DATASET: {key}",
                "=" * 88,
                f"source: {record['path']}",
                f"sha256: {record['sha256']}",
                "",
                "----- ARGUMENT DEFAULTS -----",
            ]
        )

        for argument in record["arguments"]:
            lines.append(
                f"line {argument['line']}: "
                f"{compact(argument['source'])}"
            )

        lines.extend(
            [
                "",
                "----- IMPORTANT CALLS -----",
            ]
        )

        for call in record["calls"]:
            lines.append(
                f"line {call['line']}: "
                f"{compact(call['source'])}"
            )

        lines.extend(
            [
                "",
                "----- EARLY STOPPING / SCHEDULER CONTEXT -----",
            ]
        )

        for context in record[
            "early_stopping_contexts"
        ]:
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

    rendered = render(records)

    OUTPUT_TEXT.write_text(
        rendered,
        encoding="utf-8",
    )

    print(rendered, end="")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
