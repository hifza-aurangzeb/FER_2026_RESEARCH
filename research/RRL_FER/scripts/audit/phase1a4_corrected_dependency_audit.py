#!/usr/bin/env python3
"""Validate the dependency-complete POSTER++ v2 snapshot."""

from __future__ import annotations

import ast
import difflib
import importlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT = Path("/home/hifza/RRL_FER")
SNAPSHOT = PROJECT / "third_party" / "posterv2_locked_v2"
MODELS = SNAPSHOT / "models"
AUDIT_DIR = PROJECT / "audits" / "phase1"
JSON_REPORT = AUDIT_DIR / "phase1a4_corrected_dependency_audit.json"

TARGETS = (
    MODELS / "PosterV2_7cls.py",
    MODELS / "PosterV2_8cls.py",
)


def parse_imports(path: Path) -> list[dict[str, Any]]:
    tree = ast.parse(
        path.read_text(encoding="utf-8"),
        filename=str(path),
    )

    records: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            records.append(
                {
                    "line": node.lineno,
                    "kind": "from",
                    "level": node.level,
                    "module": node.module or "",
                    "names": [alias.name for alias in node.names],
                }
            )

        elif isinstance(node, ast.Import):
            for alias in node.names:
                records.append(
                    {
                        "line": node.lineno,
                        "kind": "import",
                        "level": 0,
                        "module": alias.name,
                        "names": [],
                    }
                )

    return sorted(records, key=lambda record: record["line"])


def resolve_relative_import(
    source: Path,
    record: dict[str, Any],
) -> dict[str, Any] | None:
    if record["kind"] != "from":
        return None

    if int(record["level"]) <= 0:
        return None

    module = str(record["module"])
    base = source.parent

    for _ in range(int(record["level"]) - 1):
        base = base.parent

    relative = Path(*module.split(".")) if module else Path()

    candidates = [
        base / relative.with_suffix(".py"),
        base / relative / "__init__.py",
    ]

    existing = [candidate for candidate in candidates if candidate.is_file()]

    return {
        "source": str(source),
        "line": record["line"],
        "module": "." * int(record["level"]) + module,
        "candidates": [str(candidate) for candidate in candidates],
        "existing": [str(candidate) for candidate in existing],
        "resolved": bool(existing),
    }


def unified_diff(first: Path, second: Path) -> list[str]:
    return list(
        difflib.unified_diff(
            first.read_text(encoding="utf-8").splitlines(),
            second.read_text(encoding="utf-8").splitlines(),
            fromfile=first.name,
            tofile=second.name,
            lineterm="",
        )
    )


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    print("===== RRL-FER PHASE 1A.4 CORRECTED DEPENDENCY AUDIT =====")
    print(f"Snapshot: {SNAPSHOT}")
    print()

    missing_files = [
        path
        for path in (
            *TARGETS,
            MODELS / "vit_model.py",
            MODELS / "vit_model_8.py",
            MODELS / "mobilefacenet.py",
            MODELS / "ir50.py",
            MODELS / "pretrained_loader.py",
        )
        if not path.is_file()
    ]

    if missing_files:
        print("Missing required files:")
        for path in missing_files:
            print(f"  {path}")
        return 1

    report: dict[str, Any] = {
        "targets": {},
        "missing_relative_imports": [],
        "import_smoke": {},
    }

    missing_relative_imports: list[dict[str, Any]] = []

    for target in TARGETS:
        print(f"===== {target.name} =====")

        imports = parse_imports(target)
        resolutions = []

        for record in imports:
            if record["kind"] == "from":
                prefix = "." * int(record["level"])
                rendered = (
                    f"from {prefix}{record['module']} "
                    f"import {', '.join(record['names'])}"
                )
            else:
                rendered = f"import {record['module']}"

            print(f"L{record['line']}: {rendered}")

            resolution = resolve_relative_import(target, record)

            if resolution is not None:
                resolutions.append(resolution)
                status = "RESOLVED" if resolution["resolved"] else "MISSING"
                print(f"    [{status}] {resolution['module']}")

                if not resolution["resolved"]:
                    missing_relative_imports.append(resolution)

        report["targets"][target.name] = {
            "imports": imports,
            "relative_resolutions": resolutions,
        }

        print()

    print("===== MODULE IMPORT SMOKE TEST =====")

    module_names = (
        "third_party.posterv2_locked_v2.models.PosterV2_7cls",
        "third_party.posterv2_locked_v2.models.PosterV2_8cls",
        "third_party.posterv2_locked_v2.models.vit_model",
        "third_party.posterv2_locked_v2.models.vit_model_8",
    )

    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except Exception as error:
            report["import_smoke"][module_name] = {
                "passed": False,
                "error": repr(error),
            }
            print(f"[FAIL] {module_name}: {error!r}")
        else:
            report["import_smoke"][module_name] = {
                "passed": True,
                "file": str(Path(module.__file__).resolve()),
            }
            print(f"[PASS] {module_name}")
            print(f"       {Path(module.__file__).resolve()}")

    print()
    print("===== VIT SEVEN-CLASS VS EIGHT-CLASS DIFF =====")

    vit_diff = unified_diff(
        MODELS / "vit_model.py",
        MODELS / "vit_model_8.py",
    )

    if vit_diff:
        for line in vit_diff:
            print(line)
    else:
        print("No differences.")

    print()
    print("===== POSTER WRAPPER SEVEN-CLASS VS EIGHT-CLASS DIFF =====")

    wrapper_diff = unified_diff(
        MODELS / "PosterV2_7cls.py",
        MODELS / "PosterV2_8cls.py",
    )

    if wrapper_diff:
        for line in wrapper_diff:
            print(line)
    else:
        print("No differences.")

    report["missing_relative_imports"] = missing_relative_imports
    report["vit_model_diff"] = vit_diff
    report["poster_wrapper_diff"] = wrapper_diff

    JSON_REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    import_failures = [
        module
        for module, result in report["import_smoke"].items()
        if not result["passed"]
    ]

    print()
    print(f"JSON report: {JSON_REPORT}")

    if missing_relative_imports or import_failures:
        print()
        print("===== FINAL STATUS =====")
        print("FAIL")

        if missing_relative_imports:
            print("Missing relative imports:")
            for item in missing_relative_imports:
                print(f"  {item['source']}: {item['module']}")

        if import_failures:
            print("Import failures:")
            for module_name in import_failures:
                print(f"  {module_name}")

        return 2

    print()
    print("===== FINAL STATUS =====")
    print("PASS")
    print("Both seven-class and eight-class source dependencies are complete.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))
    raise SystemExit(main())
