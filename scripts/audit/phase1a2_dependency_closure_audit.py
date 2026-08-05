#!/usr/bin/env python3
"""Audit whether the vendored POSTER++ snapshot is dependency-complete."""

from __future__ import annotations

import ast
import difflib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT = Path("/home/hifza/RRL_FER")
BASELINE = Path("/home/hifza/POSTER_V2")
VENDOR = PROJECT / "third_party" / "posterv2_locked"
REPORT_DIR = PROJECT / "audits" / "phase1"
JSON_REPORT = REPORT_DIR / "phase1a2_dependency_closure.json"

TARGET_FILES = (
    VENDOR / "models" / "PosterV2_7cls.py",
    VENDOR / "models" / "PosterV2_8cls.py",
)

INTERNAL_ROOTS = {
    "models",
    "datasets",
    "evaluation",
    "data_preprocessing",
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def module_to_candidates(module: str) -> list[Path]:
    relative = Path(*module.split("."))

    return [
        VENDOR / relative.with_suffix(".py"),
        VENDOR / relative / "__init__.py",
    ]


def extract_imports(path: Path) -> list[dict[str, Any]]:
    tree = ast.parse(read_text(path), filename=str(path))
    imports: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    {
                        "line": node.lineno,
                        "kind": "import",
                        "module": alias.name,
                        "name": None,
                    }
                )

        elif isinstance(node, ast.ImportFrom):
            imported_names = [alias.name for alias in node.names]

            imports.append(
                {
                    "line": node.lineno,
                    "kind": "from",
                    "module": node.module or "",
                    "name": ", ".join(imported_names),
                    "level": node.level,
                }
            )

    return sorted(imports, key=lambda item: item["line"])


def extract_string_paths(path: Path) -> list[dict[str, Any]]:
    tree = ast.parse(read_text(path), filename=str(path))
    findings: list[dict[str, Any]] = []

    patterns = (
        "/home/",
        "/media/",
        "models/pretrain",
        "checkpoint/",
        "results/",
        "logs/",
    )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue

        if not isinstance(node.value, str):
            continue

        if any(pattern in node.value for pattern in patterns):
            findings.append(
                {
                    "line": getattr(node, "lineno", None),
                    "value": node.value,
                }
            )

    return sorted(
        findings,
        key=lambda item: (
            item["line"] is None,
            item["line"] or 0,
        ),
    )


def extract_constructor_calls(
    path: Path,
    target_names: set[str],
) -> list[dict[str, Any]]:
    tree = ast.parse(read_text(path), filename=str(path))
    calls: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        call_name: str | None = None

        if isinstance(node.func, ast.Name):
            call_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            call_name = node.func.attr

        if call_name not in target_names:
            continue

        calls.append(
            {
                "line": node.lineno,
                "name": call_name,
                "positional_arguments": [
                    ast.unparse(argument)
                    for argument in node.args
                ],
                "keyword_arguments": {
                    keyword.arg or "**kwargs": ast.unparse(keyword.value)
                    for keyword in node.keywords
                },
            }
        )

    return sorted(calls, key=lambda item: item["line"])


def resolve_internal_import(
    import_record: dict[str, Any],
) -> dict[str, Any] | None:
    module = str(import_record["module"])

    if not module:
        return None

    root = module.split(".", maxsplit=1)[0]

    if root not in INTERNAL_ROOTS:
        return None

    candidates = module_to_candidates(module)
    existing = [candidate for candidate in candidates if candidate.exists()]

    return {
        "module": module,
        "line": import_record["line"],
        "candidates": [str(path) for path in candidates],
        "existing": [str(path) for path in existing],
        "resolved": bool(existing),
    }


def relative_file_names(directory: Path) -> set[str]:
    if not directory.exists():
        return set()

    return {
        str(path.relative_to(directory))
        for path in directory.rglob("*.py")
    }


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    missing_targets = [
        str(path)
        for path in TARGET_FILES
        if not path.is_file()
    ]

    if missing_targets:
        print("ERROR: Required target files are missing:")
        for path in missing_targets:
            print(f"  {path}")
        return 1

    print("===== RRL-FER PHASE 1A.2 DEPENDENCY-CLOSURE AUDIT =====")
    print(f"Project:  {PROJECT}")
    print(f"Baseline: {BASELINE}")
    print(f"Vendor:   {VENDOR}")
    print()

    complete_report: dict[str, Any] = {
        "target_files": {},
        "original_model_files_not_vendored": [],
        "vendored_model_files_not_in_original": [],
        "missing_internal_dependencies": [],
    }

    all_missing_dependencies: list[dict[str, Any]] = []

    for path in TARGET_FILES:
        print(f"===== TARGET: {path.name} =====")

        imports = extract_imports(path)
        internal_resolution = []

        print("Imports:")
        for item in imports:
            if item["kind"] == "from":
                rendered = (
                    f"from {item['module']} "
                    f"import {item['name']}"
                )
            else:
                rendered = f"import {item['module']}"

            print(f"  L{item['line']}: {rendered}")

            resolution = resolve_internal_import(item)

            if resolution is not None:
                internal_resolution.append(resolution)

                status = (
                    "RESOLVED"
                    if resolution["resolved"]
                    else "MISSING"
                )

                print(
                    f"      [{status}] "
                    f"{resolution['module']}"
                )

                if not resolution["resolved"]:
                    all_missing_dependencies.append(
                        {
                            "source_file": str(path),
                            **resolution,
                        }
                    )

        hardcoded_paths = extract_string_paths(path)

        print()
        print("Hard-coded paths:")

        if hardcoded_paths:
            for item in hardcoded_paths:
                print(
                    f"  L{item['line']}: "
                    f"{item['value']}"
                )
        else:
            print("  None")

        constructor_calls = extract_constructor_calls(
            path,
            {
                "VisionTransformer",
                "MobileFaceNet",
                "Backbone",
            },
        )

        print()
        print("Relevant constructor calls:")

        for call in constructor_calls:
            print(
                f"  L{call['line']}: "
                f"{call['name']}"
            )
            print(
                "    positional="
                f"{call['positional_arguments']}"
            )
            print(
                "    keywords="
                f"{call['keyword_arguments']}"
            )

        complete_report["target_files"][path.name] = {
            "imports": imports,
            "internal_resolution": internal_resolution,
            "hardcoded_paths": hardcoded_paths,
            "constructor_calls": constructor_calls,
        }

        print()

    original_models = relative_file_names(BASELINE / "models")
    vendored_models = relative_file_names(VENDOR / "models")

    original_not_vendored = sorted(
        original_models - vendored_models
    )
    vendored_not_original = sorted(
        vendored_models - original_models
    )

    complete_report[
        "original_model_files_not_vendored"
    ] = original_not_vendored

    complete_report[
        "vendored_model_files_not_in_original"
    ] = vendored_not_original

    complete_report[
        "missing_internal_dependencies"
    ] = all_missing_dependencies

    print("===== ORIGINAL MODEL FILES NOT VENDORED =====")

    if original_not_vendored:
        for name in original_not_vendored:
            print(f"  {name}")
    else:
        print("  None")

    print()
    print("===== VENDORED MODEL FILES NOT IN ORIGINAL =====")

    if vendored_not_original:
        for name in vendored_not_original:
            print(f"  {name}")
    else:
        print("  None")

    seven_lines = read_text(TARGET_FILES[0]).splitlines()
    eight_lines = read_text(TARGET_FILES[1]).splitlines()

    unified_diff = list(
        difflib.unified_diff(
            seven_lines,
            eight_lines,
            fromfile="PosterV2_7cls.py",
            tofile="PosterV2_8cls.py",
            lineterm="",
        )
    )

    complete_report["seven_vs_eight_diff"] = unified_diff

    print()
    print("===== SEVEN-CLASS VS EIGHT-CLASS DIFF =====")

    if unified_diff:
        for line in unified_diff[:400]:
            print(line)

        if len(unified_diff) > 400:
            print(
                f"... truncated {len(unified_diff) - 400} "
                "additional diff lines ..."
            )
    else:
        print("  Files are identical.")

    JSON_REPORT.write_text(
        json.dumps(complete_report, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"JSON report: {JSON_REPORT}")

    if all_missing_dependencies:
        print()
        print("===== FINAL STATUS =====")
        print("FAIL: missing internal dependencies")

        for item in all_missing_dependencies:
            print(
                f"  {Path(item['source_file']).name}: "
                f"{item['module']}"
            )

        return 2

    print()
    print("===== FINAL STATUS =====")
    print("PASS: vendored imports are dependency-complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
