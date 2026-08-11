"""Extract exact preprocessing contracts from frozen POSTER++ references."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torchvision
from torchvision import transforms


PROJECT = Path("/home/hifza/RRL_FER")
VENDORED = (
    PROJECT
    / "third_party"
    / "posterv2_locked_v2"
)

TRAINING_ROOT = VENDORED / "training_reference"
DATASET_ROOT = VENDORED / "datasets"

TRAINING_FILES = {
    "affectnet7": (
        TRAINING_ROOT
        / "main_affectnet7_locked_full_eval.py"
    ),
    "affectnet8": (
        TRAINING_ROOT
        / "main_affectnet8_locked_full_eval.py"
    ),
    "rafdb": (
        TRAINING_ROOT
        / "main_rafdb_official_code_full_eval.py"
    ),
    "fer2013": (
        TRAINING_ROOT
        / "main_fer2013_locked_full_eval.py"
    ),
    "expw": (
        TRAINING_ROOT
        / "main_expw_locked_full_eval.py"
    ),
}

DATASET_FILES = {
    "affectnet7": (
        DATASET_ROOT
        / "affectnet_manifest.py"
    ),
    "affectnet8": (
        DATASET_ROOT
        / "affectnet8_manifest.py"
    ),
    "rafdb": (
        DATASET_ROOT
        / "rafdb_manifest.py"
    ),
    "fer2013": (
        DATASET_ROOT
        / "fer2013_manifest.py"
    ),
    "expw": (
        DATASET_ROOT
        / "expw_manifest.py"
    ),
}

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3f2_exact_preprocessing_contract.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase3f2_exact_preprocessing_contract.txt"
)

TRANSFORM_NAMES = {
    "Compose",
    "Resize",
    "RandomResizedCrop",
    "CenterCrop",
    "RandomCrop",
    "RandomHorizontalFlip",
    "ToTensor",
    "PILToTensor",
    "ConvertImageDtype",
    "Normalize",
    "RandomErasing",
}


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


def node_source(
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


def transform_functions(
    path: Path,
) -> List[Dict[str, object]]:
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    tree = ast.parse(
        text,
        filename=str(path),
    )

    outputs: List[Dict[str, object]] = []

    for node in tree.body:
        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue

        calls = []

        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue

            name = call_name(child)

            if name not in TRANSFORM_NAMES:
                continue

            calls.append(
                {
                    "line": int(
                        getattr(child, "lineno", -1)
                    ),
                    "name": name,
                    "source": node_source(
                        text,
                        child,
                    ),
                }
            )

        if calls:
            calls.sort(
                key=lambda item: int(item["line"])
            )

            outputs.append(
                {
                    "name": node.name,
                    "start_line": int(node.lineno),
                    "end_line": int(
                        getattr(
                            node,
                            "end_lineno",
                            node.lineno,
                        )
                    ),
                    "source": node_source(
                        text,
                        node,
                    ),
                    "transform_calls": calls,
                }
            )

    return outputs


def dataset_image_contexts(
    path: Path,
) -> List[Dict[str, object]]:
    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    patterns = (
        "Image.open",
        ".convert(",
        "convert(\"RGB\")",
        "convert('RGB')",
        "transform(",
        "self.transform",
    )

    matched = []

    for index, line in enumerate(lines):
        if not any(
            pattern in line
            for pattern in patterns
        ):
            continue

        start = max(0, index - 4)
        end = min(len(lines), index + 6)

        matched.append(
            {
                "match_line": index + 1,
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

    return matched


def inspect_dataset(
    key: str,
    path: Path,
) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset source for {key}: {path}"
        )

    return {
        "key": key,
        "path": str(path),
        "sha256": sha256_file(path),
        "image_loading_contexts": (
            dataset_image_contexts(path)
        ),
    }


def inspect_training(
    key: str,
    path: Path,
) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing training reference for {key}: {path}"
        )

    functions = transform_functions(path)

    if not functions:
        raise RuntimeError(
            f"No transform-building function found in {path}"
        )

    return {
        "key": key,
        "path": str(path),
        "sha256": sha256_file(path),
        "functions": functions,
    }


def framework_defaults() -> Dict[str, object]:
    resize_signature = str(
        inspect.signature(transforms.Resize)
    )

    flip_signature = str(
        inspect.signature(
            transforms.RandomHorizontalFlip
        )
    )

    erasing_signature = str(
        inspect.signature(
            transforms.RandomErasing
        )
    )

    resize = transforms.Resize(
        (224, 224)
    )

    erasing = transforms.RandomErasing()

    interpolation = resize.interpolation

    interpolation_name = (
        interpolation.name
        if hasattr(interpolation, "name")
        else str(interpolation)
    )

    return {
        "python": (
            f"{__import__('sys').version_info.major}."
            f"{__import__('sys').version_info.minor}."
            f"{__import__('sys').version_info.micro}"
        ),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "resize_signature": resize_signature,
        "resize_default_interpolation": (
            interpolation_name
        ),
        "resize_antialias_attribute": getattr(
            resize,
            "antialias",
            None,
        ),
        "horizontal_flip_signature": flip_signature,
        "random_erasing_signature": erasing_signature,
        "random_erasing_default_probability": (
            float(erasing.p)
        ),
        "random_erasing_default_scale": [
            float(value)
            for value in erasing.scale
        ],
        "random_erasing_default_ratio": [
            float(value)
            for value in erasing.ratio
        ],
        "random_erasing_default_value": (
            erasing.value
        ),
        "random_erasing_default_inplace": (
            bool(erasing.inplace)
        ),
    }


def render_report(
    framework: Dict[str, object],
    training: Dict[str, Dict[str, object]],
    datasets: Dict[str, Dict[str, object]],
) -> str:
    lines = [
        "===== PHASE 3F.2 EXACT POSTER++ PREPROCESSING CONTRACT =====",
        "",
        "===== FRAMEWORK DEFAULTS =====",
    ]

    for key, value in framework.items():
        lines.append(
            f"{key}: {value}"
        )

    lines.append("")

    for key in TRAINING_FILES:
        training_record = training[key]
        dataset_record = datasets[key]

        lines.extend(
            [
                "=" * 88,
                f"DATASET: {key}",
                "=" * 88,
                (
                    "training source: "
                    f"{training_record['path']}"
                ),
                (
                    "training SHA-256: "
                    f"{training_record['sha256']}"
                ),
                (
                    "dataset source: "
                    f"{dataset_record['path']}"
                ),
                (
                    "dataset SHA-256: "
                    f"{dataset_record['sha256']}"
                ),
                "",
                "----- TRANSFORM FUNCTIONS -----",
            ]
        )

        for function in training_record["functions"]:
            lines.extend(
                [
                    (
                        f"[FUNCTION] {function['name']} "
                        f"lines {function['start_line']}-"
                        f"{function['end_line']}"
                    ),
                    str(function["source"]),
                    "",
                    "Ordered transform calls:",
                ]
            )

            for call in function["transform_calls"]:
                lines.append(
                    f"  line {call['line']}: "
                    f"{call['source']}"
                )

            lines.append("")

        lines.append(
            "----- DATASET IMAGE-LOADING CONTEXTS -----"
        )

        contexts = dataset_record[
            "image_loading_contexts"
        ]

        if not contexts:
            lines.append(
                "[WARNING] No image-loading context found."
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
    training = {
        key: inspect_training(key, path)
        for key, path in TRAINING_FILES.items()
    }

    datasets = {
        key: inspect_dataset(key, path)
        for key, path in DATASET_FILES.items()
    }

    framework = framework_defaults()

    report = {
        "status": "PASS",
        "framework_defaults": framework,
        "training_references": training,
        "dataset_sources": datasets,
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

    rendered = render_report(
        framework,
        training,
        datasets,
    )

    OUTPUT_TEXT.write_text(
        rendered,
        encoding="utf-8",
    )

    print(rendered, end="")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
