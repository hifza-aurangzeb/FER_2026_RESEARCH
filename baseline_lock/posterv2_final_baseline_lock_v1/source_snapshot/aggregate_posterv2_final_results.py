#!/usr/bin/env python3

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


DATASET_ORDER = [
    "AffectNet-7",
    "AffectNet-8",
    "RAF-DB",
    "FER2013",
    "ExpW",
]

EXPECTED_SCOPES = {
    "AffectNet-7": "locked validation",
    "AffectNet-8": "locked validation",
    "RAF-DB": "official test",
    "FER2013": "PrivateTest held-out test",
    "ExpW": "leakage-clean held-out test",
}

# Optional paper-reported POSTER++ accuracies.
# FER2013 and ExpW were not reported by the original POSTER++ paper.
PAPER_ACCURACY = {
    "AffectNet-7": 67.49,
    "AffectNet-8": 63.77,
    "RAF-DB": 92.21,
}

# Add entries only when a run directory has an unusual name that cannot
# be discovered automatically.
#
# Example:
# MANUAL_RUNS = {
#     ("AffectNet-7", 42): Path(
#         "/home/hifza/POSTER_V2/results/"
#         "posterv2_affectnet7_locked_ir50fix_seed42"
#     ),
# }
MANUAL_RUNS: Dict[Tuple[str, int], Path] = {}


def normalize_key(value: Any) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")


def compact_name(value: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "",
        value.lower(),
    )


def classify_dataset(run_name: str) -> Optional[str]:
    compact = compact_name(run_name)

    # Avoid novel-model, smoke, or unrelated experimental runs.
    excluded_tokens = (
        "smoke",
        "rrl",
        "crrf",
        "ablation",
        "diagnostic",
        "debug",
    )

    if any(token in compact for token in excluded_tokens):
        return None

    if "affectnet8" in compact:
        return "AffectNet-8"

    if "affectnet7" in compact:
        return "AffectNet-7"

    if "rafdb" in compact:
        return "RAF-DB"

    if "fer2013" in compact:
        return "FER2013"

    if "expw" in compact:
        return "ExpW"

    return None


def extract_seed(run_name: str) -> Optional[int]:
    patterns = [
        r"seed[_-]?(\d+)",
        r"(?:^|[_-])s(\d+)(?:$|[_-])",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            run_name.lower(),
        )

        if match:
            return int(match.group(1))

    return None


def safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def run_rank(run_dir: Path) -> Tuple[int, int, int, float]:
    completed = int(
        (run_dir / "TRAINING_COMPLETED").is_file()
    )

    failed = int(
        (run_dir / "TRAINING_FAILED").is_file()
    )

    has_metrics = int(
        (run_dir / "metrics.json").is_file()
        or (run_dir / "epoch_metrics.csv").is_file()
        or any(run_dir.glob("**/metrics.json"))
    )

    return (
        completed,
        1 - failed,
        has_metrics,
        safe_mtime(run_dir),
    )


def discover_runs(
    results_root: Path,
    seeds: Iterable[int],
) -> Tuple[
    Dict[Tuple[str, int], Path],
    List[str],
]:
    allowed_seeds = set(seeds)
    candidates: Dict[
        Tuple[str, int],
        List[Path],
    ] = defaultdict(list)

    warnings: List[str] = []

    if not results_root.is_dir():
        raise FileNotFoundError(
            f"Results root does not exist: {results_root}"
        )

    for run_dir in sorted(results_root.iterdir()):
        if not run_dir.is_dir():
            continue

        dataset = classify_dataset(run_dir.name)
        seed = extract_seed(run_dir.name)

        if dataset is None or seed is None:
            continue

        if seed not in allowed_seeds:
            continue

        candidates[(dataset, seed)].append(run_dir)

    for key, manual_path in MANUAL_RUNS.items():
        if manual_path.is_dir():
            candidates[key].append(manual_path)
        else:
            warnings.append(
                "Manual run path does not exist: "
                f"{key} -> {manual_path}"
            )

    selected: Dict[Tuple[str, int], Path] = {}

    for key, paths in candidates.items():
        unique_paths = sorted(set(paths))

        ranked = sorted(
            unique_paths,
            key=run_rank,
            reverse=True,
        )

        selected[key] = ranked[0]

        if len(ranked) > 1:
            warnings.append(
                f"Multiple runs found for {key}. "
                f"Selected {ranked[0]}; "
                f"alternatives: "
                + ", ".join(str(path) for path in ranked[1:])
            )

    return selected, warnings


def to_float(value: Any) -> float:
    if value is None:
        return math.nan

    if isinstance(value, bool):
        return math.nan

    if isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return math.nan

    text = str(value).strip()

    if not text:
        return math.nan

    text = text.replace("%", "").replace(",", "")

    try:
        return float(text)
    except ValueError:
        return math.nan


def to_percentage(value: Any) -> float:
    number = to_float(value)

    if math.isnan(number):
        return math.nan

    # Metrics stored as fractions are converted to percentages.
    if abs(number) <= 1.000001:
        return number * 100.0

    return number


def flatten_object(
    obj: Any,
    prefix: str = "",
) -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}

    if isinstance(obj, dict):
        for key, value in obj.items():
            child_key = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            flattened.update(
                flatten_object(value, child_key)
            )

    elif isinstance(obj, list):
        # Lists such as confusion matrices are not used for scalar metrics.
        for index, value in enumerate(obj):
            if isinstance(value, (dict, list)):
                child_key = (
                    f"{prefix}.{index}"
                    if prefix
                    else str(index)
                )

                flattened.update(
                    flatten_object(value, child_key)
                )

    else:
        flattened[prefix] = obj

    return flattened


def unwrap_primary_json(obj: Any) -> Any:
    if not isinstance(obj, dict):
        return obj

    normalized = {
        normalize_key(key): key
        for key in obj
    }

    preferred_blocks = [
        "best_accuracy",
        "primary",
        "primary_checkpoint",
        "heldout_test",
        "private_test",
        "test_metrics",
        "evaluation_metrics",
        "metrics",
    ]

    for preferred in preferred_blocks:
        original_key = normalized.get(preferred)

        if original_key is None:
            continue

        value = obj[original_key]

        if isinstance(value, dict):
            return value

    return obj


def pick_flat_value(
    flattened: Dict[str, Any],
    aliases: Iterable[str],
) -> Any:
    normalized_aliases = [
        normalize_key(alias)
        for alias in aliases
    ]

    for alias in normalized_aliases:
        matches = []

        for key, value in flattened.items():
            leaf = normalize_key(
                key.split(".")[-1]
            )

            full = normalize_key(key)

            if leaf == alias or full == alias:
                matches.append(
                    (
                        len(key),
                        key,
                        value,
                    )
                )

        if matches:
            matches.sort(
                key=lambda item: (
                    item[0],
                    item[1],
                )
            )

            return matches[0][2]

    return None


METRIC_ALIASES = {
    "accuracy_pct": [
        "accuracy",
        "test_accuracy",
        "heldout_accuracy",
        "private_test_accuracy",
        "validation_accuracy",
        "val_accuracy",
        "best_accuracy",
        "top1_accuracy",
        "top1",
        "acc",
    ],
    "macro_f1_pct": [
        "macro_f1",
        "f1_macro",
        "macro_f1_score",
        "validation_macro_f1",
        "val_macro_f1",
        "best_macro_f1",
    ],
    "weighted_f1_pct": [
        "weighted_f1",
        "f1_weighted",
        "weighted_f1_score",
    ],
    "balanced_accuracy_pct": [
        "balanced_accuracy",
        "balanced_acc",
        "bacc",
        "validation_balanced_accuracy",
        "val_balanced_accuracy",
    ],
    "ece": [
        "ece",
        "expected_calibration_error",
        "validation_ece",
        "val_ece",
    ],
    "nll": [
        "nll",
        "negative_log_likelihood",
    ],
    "brier": [
        "brier",
        "brier_score",
    ],
    "selected_epoch": [
        "selected_epoch",
        "best_epoch",
        "epoch",
        "checkpoint_epoch",
    ],
}


def extract_metrics_from_mapping(
    mapping: Dict[str, Any],
) -> Dict[str, Any]:
    primary = unwrap_primary_json(mapping)
    flattened = flatten_object(primary)

    metrics: Dict[str, Any] = {}

    for output_key, aliases in METRIC_ALIASES.items():
        value = pick_flat_value(
            flattened,
            aliases,
        )

        if output_key.endswith("_pct"):
            metrics[output_key] = to_percentage(value)
        else:
            metrics[output_key] = to_float(value)

    return metrics


def parse_json_metrics(path: Path) -> Dict[str, Any]:
    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            data = json.load(handle)
    except Exception:
        return {}

    if not isinstance(data, dict):
        return {}

    return extract_metrics_from_mapping(data)


def find_column(
    dataframe: pd.DataFrame,
    aliases: Iterable[str],
) -> Optional[str]:
    normalized_columns = {
        normalize_key(column): column
        for column in dataframe.columns
    }

    for alias in aliases:
        column = normalized_columns.get(
            normalize_key(alias)
        )

        if column is not None:
            return column

    return None


def parse_csv_metrics(path: Path) -> Dict[str, Any]:
    try:
        dataframe = pd.read_csv(path)
    except Exception:
        return {}

    if dataframe.empty:
        return {}

    metric_column = find_column(
        dataframe,
        ["metric", "name", "key"],
    )

    value_column = find_column(
        dataframe,
        ["value", "score"],
    )

    # Handle a key-value metrics CSV.
    if metric_column and value_column:
        mapping = {
            str(row[metric_column]): row[value_column]
            for _, row in dataframe.iterrows()
        }

        return extract_metrics_from_mapping(mapping)

    accuracy_column = find_column(
        dataframe,
        [
            "val_accuracy",
            "validation_accuracy",
            "test_accuracy",
            "accuracy",
            "best_accuracy",
        ],
    )

    if (
        path.name == "epoch_metrics.csv"
        and accuracy_column is not None
    ):
        accuracy_values = pd.to_numeric(
            dataframe[accuracy_column],
            errors="coerce",
        )

        if accuracy_values.notna().any():
            row_index = accuracy_values.idxmax()
            row = dataframe.loc[row_index]
        else:
            row = dataframe.iloc[-1]
    else:
        row = dataframe.iloc[-1]

    mapping = {
        str(column): row[column]
        for column in dataframe.columns
    }

    return extract_metrics_from_mapping(mapping)


def metric_file_score(
    path: Path,
    run_dir: Path,
) -> int:
    try:
        relative = str(
            path.relative_to(run_dir)
        ).lower()
    except ValueError:
        relative = str(path).lower()

    score = 0

    if "heldout_test" in relative:
        score += 140

    if "private_test" in relative:
        score += 140

    if "best_accuracy" in relative:
        score += 120

    if "official_test" in relative:
        score += 90

    if "/test" in relative or "test_metrics" in relative:
        score += 60

    if "final" in relative:
        score += 40

    if path.name.lower() == "metrics.json":
        score += 35

    if "evaluation" in relative:
        score += 25

    if relative == "metrics.json":
        score += 20

    if "best_macro_f1" in relative:
        score -= 250

    if path.name.lower() == "epoch_metrics.csv":
        score -= 25

    if "confusion" in relative:
        score -= 100

    if "history" in relative:
        score -= 60

    if "smoke" in relative:
        score -= 1000

    return score


def find_metric_files(run_dir: Path) -> List[Path]:
    patterns = [
        "**/metrics.json",
        "**/*metrics*.json",
        "**/evaluation_results.json",
        "**/final_results.json",
        "**/summary.json",
        "**/*metrics*.csv",
        "epoch_metrics.csv",
    ]

    found = set()

    for pattern in patterns:
        for path in run_dir.glob(pattern):
            if path.is_file():
                found.add(path)

    return sorted(
        found,
        key=lambda path: (
            metric_file_score(path, run_dir),
            safe_mtime(path),
        ),
        reverse=True,
    )


def contains_any_metric(
    metrics: Dict[str, Any],
) -> bool:
    keys = [
        "accuracy_pct",
        "macro_f1_pct",
        "balanced_accuracy_pct",
        "ece",
    ]

    for key in keys:
        value = metrics.get(key, math.nan)

        if not math.isnan(to_float(value)):
            return True

    return False


def infer_metric_scope(
    source_path: Path,
    run_dir: Path,
) -> str:
    try:
        relative = str(
            source_path.relative_to(run_dir)
        ).lower()
    except ValueError:
        relative = str(source_path).lower()

    if "private_test" in relative:
        return "PrivateTest held-out test"

    if "heldout_test" in relative:
        return "held-out test"

    if "official_test" in relative:
        return "official test"

    if (
        "test_metrics" in relative
        or "/test/" in relative
    ):
        return "test"

    if source_path.name == "epoch_metrics.csv":
        return "best validation-accuracy epoch"

    return "run metrics"


def parse_log_metrics(
    run_dir: Path,
    logs_root: Path,
) -> Tuple[Dict[str, Any], Optional[Path]]:
    candidates = list(
        run_dir.glob("**/*.log")
    )

    external_log = (
        logs_root
        / f"{run_dir.name}.log"
    )

    if external_log.is_file():
        candidates.append(external_log)

    if not candidates:
        return {}, None

    candidates = sorted(
        set(candidates),
        key=safe_mtime,
        reverse=True,
    )

    regexes = {
        "accuracy_pct": [
            r"(?im)^\s*test accuracy\s*:\s*([0-9.]+)\s*%?",
            r"(?im)^\s*accuracy\s*:\s*([0-9.]+)\s*%?",
            r"(?im)^\s*best-accuracy checkpoint\s*:\s*([0-9.]+)\s*%?",
            r"(?im)^\s*best accuracy\s*:\s*([0-9.]+)\s*%?",
        ],
        "macro_f1_pct": [
            r"(?im)^\s*macro f1\s*:\s*([0-9.]+)\s*%?",
            r"(?im)^\s*macro-f1\s*:\s*([0-9.]+)\s*%?",
            r"(?im)^\s*best-macro-f1 checkpoint\s*:\s*([0-9.]+)\s*%?",
            r"(?im)^\s*best macro f1\s*:\s*([0-9.]+)\s*%?",
        ],
        "balanced_accuracy_pct": [
            r"(?im)^\s*balanced accuracy\s*:\s*([0-9.]+)\s*%?",
        ],
        "ece": [
            r"(?im)^\s*(?:validation\s+)?ece\s*:\s*([0-9.]+)",
        ],
    }

    for path in candidates:
        try:
            text = path.read_text(
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            continue

        metrics: Dict[str, Any] = {}

        for output_key, patterns in regexes.items():
            value = math.nan

            for pattern in patterns:
                matches = re.findall(pattern, text)

                if matches:
                    value = to_float(matches[-1])
                    break

            if output_key.endswith("_pct"):
                value = to_percentage(value)

            metrics[output_key] = value

        if contains_any_metric(metrics):
            return metrics, path

    return {}, None


def extract_training_history(
    run_dir: Path,
) -> Dict[str, Any]:
    path = run_dir / "epoch_metrics.csv"

    result = {
        "epoch_metrics_file": "",
        "best_val_accuracy_pct": math.nan,
        "best_val_macro_f1_pct": math.nan,
        "best_epoch_by_val_accuracy": math.nan,
    }

    if not path.is_file():
        return result

    result["epoch_metrics_file"] = str(path)

    try:
        dataframe = pd.read_csv(path)
    except Exception:
        return result

    if dataframe.empty:
        return result

    accuracy_column = find_column(
        dataframe,
        [
            "val_accuracy",
            "validation_accuracy",
            "accuracy",
            "best_accuracy",
        ],
    )

    macro_column = find_column(
        dataframe,
        [
            "val_macro_f1",
            "validation_macro_f1",
            "macro_f1",
            "best_macro_f1",
        ],
    )

    epoch_column = find_column(
        dataframe,
        ["epoch"],
    )

    if accuracy_column:
        values = pd.to_numeric(
            dataframe[accuracy_column],
            errors="coerce",
        )

        if values.notna().any():
            index = values.idxmax()

            result["best_val_accuracy_pct"] = (
                to_percentage(values.loc[index])
            )

            if epoch_column:
                result[
                    "best_epoch_by_val_accuracy"
                ] = to_float(
                    dataframe.loc[index, epoch_column]
                )

    if macro_column:
        values = pd.to_numeric(
            dataframe[macro_column],
            errors="coerce",
        )

        if values.notna().any():
            result["best_val_macro_f1_pct"] = (
                to_percentage(values.max())
            )

    return result


def read_exit_code(run_dir: Path) -> Any:
    path = run_dir / "train_exit_code.txt"

    if not path.is_file():
        return math.nan

    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return math.nan


def training_status(run_dir: Path) -> str:
    if (run_dir / "TRAINING_COMPLETED").is_file():
        return "completed"

    if (run_dir / "TRAINING_FAILED").is_file():
        return "failed"

    return "marker_missing"


def evaluation_status(run_dir: Path) -> str:
    completed_markers = list(
        run_dir.glob(
            "**/HELDOUT_EVALUATION_COMPLETED"
        )
    )

    failure_markers = list(
        run_dir.glob(
            "**/EVALUATION_FAILED"
        )
    )

    if completed_markers:
        return "completed"

    if failure_markers:
        return "failed"

    return "not_marked"


def extract_run_result(
    dataset: str,
    seed: int,
    run_dir: Path,
    logs_root: Path,
) -> Dict[str, Any]:
    selected_metrics: Dict[str, Any] = {}
    selected_source: Optional[Path] = None

    metric_files = find_metric_files(run_dir)

    for metric_file in metric_files:
        if metric_file.suffix.lower() == ".json":
            metrics = parse_json_metrics(metric_file)
        elif metric_file.suffix.lower() == ".csv":
            metrics = parse_csv_metrics(metric_file)
        else:
            continue

        if contains_any_metric(metrics):
            selected_metrics = metrics
            selected_source = metric_file
            break

    if not selected_metrics:
        selected_metrics, selected_source = (
            parse_log_metrics(
                run_dir,
                logs_root,
            )
        )

    history = extract_training_history(run_dir)

    row = {
        "dataset": dataset,
        "seed": seed,
        "expected_scope": EXPECTED_SCOPES[dataset],
        "run_dir": str(run_dir),
        "training_status": training_status(run_dir),
        "evaluation_status": evaluation_status(run_dir),
        "train_exit_code": read_exit_code(run_dir),
        "metric_source": (
            str(selected_source)
            if selected_source
            else ""
        ),
        "metric_scope": (
            infer_metric_scope(
                selected_source,
                run_dir,
            )
            if selected_source
            else "unresolved"
        ),
        "accuracy_pct": selected_metrics.get(
            "accuracy_pct",
            math.nan,
        ),
        "macro_f1_pct": selected_metrics.get(
            "macro_f1_pct",
            math.nan,
        ),
        "weighted_f1_pct": selected_metrics.get(
            "weighted_f1_pct",
            math.nan,
        ),
        "balanced_accuracy_pct": selected_metrics.get(
            "balanced_accuracy_pct",
            math.nan,
        ),
        "ece": selected_metrics.get(
            "ece",
            math.nan,
        ),
        "nll": selected_metrics.get(
            "nll",
            math.nan,
        ),
        "brier": selected_metrics.get(
            "brier",
            math.nan,
        ),
        "selected_epoch": selected_metrics.get(
            "selected_epoch",
            math.nan,
        ),
        **history,
    }

    return row


def sample_standard_deviation(
    series: pd.Series,
) -> float:
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(numeric) < 2:
        return math.nan

    return float(numeric.std(ddof=1))


def numeric_mean(
    series: pd.Series,
) -> float:
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if numeric.empty:
        return math.nan

    return float(numeric.mean())


def format_mean_sd(
    mean_value: float,
    sd_value: float,
    digits: int = 3,
) -> str:
    if math.isnan(mean_value):
        return "NA"

    if math.isnan(sd_value):
        return f"{mean_value:.{digits}f}"

    return (
        f"{mean_value:.{digits}f} "
        f"± {sd_value:.{digits}f}"
    )


def dataframe_to_markdown(
    dataframe: pd.DataFrame,
) -> str:
    headers = [
        str(column)
        for column in dataframe.columns
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| "
        + " | ".join(["---"] * len(headers))
        + " |",
    ]

    for _, row in dataframe.iterrows():
        values = []

        for column in dataframe.columns:
            value = row[column]

            if pd.isna(value):
                text = "NA"
            else:
                text = str(value)

            text = text.replace("|", r"\|")
            values.append(text)

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines) + "\n"


def build_summary(
    per_seed: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows = []
    display_rows = []

    for dataset in DATASET_ORDER:
        subset = per_seed[
            per_seed["dataset"] == dataset
        ].copy()

        if subset.empty:
            continue

        seeds_with_accuracy = sorted(
            subset.loc[
                pd.to_numeric(
                    subset["accuracy_pct"],
                    errors="coerce",
                ).notna(),
                "seed",
            ]
            .astype(int)
            .tolist()
        )

        row: Dict[str, Any] = {
            "dataset": dataset,
            "evaluation_scope": EXPECTED_SCOPES[dataset],
            "seeds_found": ",".join(
                str(seed)
                for seed in sorted(
                    subset["seed"]
                    .astype(int)
                    .tolist()
                )
            ),
            "seeds_with_accuracy": ",".join(
                str(seed)
                for seed in seeds_with_accuracy
            ),
            "n_accuracy": len(seeds_with_accuracy),
        }

        for metric in [
            "accuracy_pct",
            "macro_f1_pct",
            "weighted_f1_pct",
            "balanced_accuracy_pct",
            "ece",
            "nll",
            "brier",
        ]:
            row[f"{metric}_mean"] = numeric_mean(
                subset[metric]
            )

            row[f"{metric}_sd"] = (
                sample_standard_deviation(
                    subset[metric]
                )
            )

        paper_accuracy = PAPER_ACCURACY.get(
            dataset,
            math.nan,
        )

        row["paper_accuracy_pct"] = paper_accuracy

        if (
            not math.isnan(paper_accuracy)
            and not math.isnan(
                row["accuracy_pct_mean"]
            )
        ):
            row["gap_to_paper_pp"] = (
                row["accuracy_pct_mean"]
                - paper_accuracy
            )
        else:
            row["gap_to_paper_pp"] = math.nan

        raw_rows.append(row)

        display_rows.append(
            {
                "Dataset": dataset,
                "Evaluation": EXPECTED_SCOPES[dataset],
                "Seeds": row["seeds_with_accuracy"] or "NA",
                "Accuracy (%)": format_mean_sd(
                    row["accuracy_pct_mean"],
                    row["accuracy_pct_sd"],
                ),
                "Macro-F1 (%)": format_mean_sd(
                    row["macro_f1_pct_mean"],
                    row["macro_f1_pct_sd"],
                ),
                "Balanced Acc. (%)": format_mean_sd(
                    row["balanced_accuracy_pct_mean"],
                    row["balanced_accuracy_pct_sd"],
                ),
                "ECE": format_mean_sd(
                    row["ece_mean"],
                    row["ece_sd"],
                    digits=4,
                ),
                "Paper Acc. (%)": (
                    f"{paper_accuracy:.2f}"
                    if not math.isnan(paper_accuracy)
                    else "—"
                ),
                "Gap (pp)": (
                    f"{row['gap_to_paper_pp']:+.3f}"
                    if not math.isnan(
                        row["gap_to_paper_pp"]
                    )
                    else "—"
                ),
            }
        )

    return (
        pd.DataFrame(raw_rows),
        pd.DataFrame(display_rows),
    )



def sanitize_for_json(value: Any) -> Any:
    """Convert pandas/NumPy NaN, infinity, scalars, and paths to JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(key): sanitize_for_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [
            sanitize_for_json(item)
            for item in value
        ]

    if isinstance(value, Path):
        return str(value)

    if value is None:
        return None

    # Convert NumPy/pandas scalar objects to native Python values.
    if hasattr(value, "item"):
        try:
            return sanitize_for_json(value.item())
        except (ValueError, TypeError):
            pass

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None

        return value

    try:
        missing = pd.isna(value)

        if isinstance(missing, bool) and missing:
            return None
    except (TypeError, ValueError):
        pass

    return value

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate all POSTER++ baseline "
            "dataset and seed results."
        )
    )

    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(
            "/home/hifza/POSTER_V2/results"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/hifza/POSTER_V2/"
            "baseline_lock/"
            "posterv2_final_results"
        ),
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
    )

    args = parser.parse_args()

    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()
    logs_root = results_root.parent / "logs"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_runs, warnings = discover_runs(
        results_root,
        args.seeds,
    )

    rows = []

    for dataset in DATASET_ORDER:
        for seed in args.seeds:
            run_dir = selected_runs.get(
                (dataset, seed)
            )

            if run_dir is None:
                warnings.append(
                    f"No run directory found for "
                    f"{dataset}, seed {seed}."
                )

                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "expected_scope": EXPECTED_SCOPES[dataset],
                        "run_dir": "",
                        "training_status": "missing",
                        "evaluation_status": "missing",
                        "train_exit_code": math.nan,
                        "metric_source": "",
                        "metric_scope": "unresolved",
                        "accuracy_pct": math.nan,
                        "macro_f1_pct": math.nan,
                        "weighted_f1_pct": math.nan,
                        "balanced_accuracy_pct": math.nan,
                        "ece": math.nan,
                        "nll": math.nan,
                        "brier": math.nan,
                        "selected_epoch": math.nan,
                        "epoch_metrics_file": "",
                        "best_val_accuracy_pct": math.nan,
                        "best_val_macro_f1_pct": math.nan,
                        "best_epoch_by_val_accuracy": math.nan,
                    }
                )

                continue

            rows.append(
                extract_run_result(
                    dataset=dataset,
                    seed=seed,
                    run_dir=run_dir,
                    logs_root=logs_root,
                )
            )

    per_seed = pd.DataFrame(rows)

    dataset_index = {
        name: index
        for index, name in enumerate(DATASET_ORDER)
    }

    per_seed["_dataset_order"] = (
        per_seed["dataset"]
        .map(dataset_index)
    )

    per_seed = (
        per_seed
        .sort_values(
            ["_dataset_order", "seed"]
        )
        .drop(columns=["_dataset_order"])
        .reset_index(drop=True)
    )

    raw_summary, display_summary = (
        build_summary(per_seed)
    )

    per_seed_path = (
        output_dir
        / "posterv2_per_seed_results.csv"
    )

    raw_summary_path = (
        output_dir
        / "posterv2_dataset_summary.csv"
    )

    markdown_path = (
        output_dir
        / "posterv2_final_results_table.md"
    )

    json_path = (
        output_dir
        / "posterv2_final_results.json"
    )

    audit_path = (
        output_dir
        / "aggregation_audit.txt"
    )

    per_seed.to_csv(
        per_seed_path,
        index=False,
    )

    raw_summary.to_csv(
        raw_summary_path,
        index=False,
    )

    markdown_text = dataframe_to_markdown(
        display_summary
    )

    markdown_path.write_text(
        "# Final POSTER++ Baseline Results\n\n"
        + markdown_text,
        encoding="utf-8",
    )

    json_payload = {
        "results_root": str(results_root),
        "seeds": args.seeds,
        "per_seed": (
            per_seed
            .where(pd.notna(per_seed), None)
            .to_dict(orient="records")
        ),
        "summary": (
            raw_summary
            .where(pd.notna(raw_summary), None)
            .to_dict(orient="records")
        ),
        "warnings": warnings,
    }

    json_payload = sanitize_for_json(json_payload)

    json_path.write_text(
        json.dumps(
            json_payload,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    audit_lines = [
        "POSTER++ FINAL RESULTS AGGREGATION AUDIT",
        "=" * 78,
        f"Results root: {results_root}",
        f"Logs root:    {logs_root}",
        f"Seeds:        {args.seeds}",
        "",
        "SELECTED RUNS AND METRIC SOURCES",
        "-" * 78,
    ]

    for _, row in per_seed.iterrows():
        audit_lines.extend(
            [
                (
                    f"{row['dataset']} seed "
                    f"{int(row['seed'])}"
                ),
                f"  Run:       {row['run_dir'] or 'MISSING'}",
                f"  Training:  {row['training_status']}",
                f"  Evaluation:{row['evaluation_status']}",
                f"  Source:    {row['metric_source'] or 'UNRESOLVED'}",
                f"  Scope:     {row['metric_scope']}",
                (
                    "  Accuracy:  "
                    + (
                        f"{row['accuracy_pct']:.6f}%"
                        if pd.notna(row["accuracy_pct"])
                        else "NA"
                    )
                ),
                "",
            ]
        )

    audit_lines.extend(
        [
            "WARNINGS",
            "-" * 78,
        ]
    )

    if warnings:
        audit_lines.extend(
            f"- {warning}"
            for warning in warnings
        )
    else:
        audit_lines.append("- None")

    audit_path.write_text(
        "\n".join(audit_lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 120)
    print("FINAL POSTER++ RESULTS")
    print("=" * 120)

    if display_summary.empty:
        print("No usable results were found.")
    else:
        print(
            display_summary.to_string(
                index=False
            )
        )

    print()
    print("=" * 120)
    print("OUTPUT FILES")
    print("=" * 120)
    print(per_seed_path)
    print(raw_summary_path)
    print(markdown_path)
    print(json_path)
    print(audit_path)

    if warnings:
        print()
        print("=" * 120)
        print("WARNINGS")
        print("=" * 120)

        for warning in warnings:
            print("-", warning)


if __name__ == "__main__":
    main()
