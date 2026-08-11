"""Aggregate RRL-P evaluation JSON files across seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List


METRIC_KEYS = (
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "nll",
    "brier",
    "ece",
    "mean_confidence",
    "normalized_mean_entropy",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
    )

    parser.add_argument(
        "--output-json",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-csv",
        required=True,
        type=Path,
    )

    return parser.parse_args()


def summarize(
    values: List[float],
) -> Dict[str, object]:
    if not values:
        raise ValueError(
            "Cannot summarize an empty metric list."
        )

    return {
        "count": len(values),
        "mean": mean(values),
        "std": (
            stdev(values)
            if len(values) > 1
            else None
        ),
        "minimum": min(values),
        "maximum": max(values),
    }


def main() -> None:
    arguments = parse_arguments()

    records = []

    for path in arguments.inputs:
        report = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        classification = report[
            "metrics"
        ]["classification"]

        record = {
            "path": str(path),
            "dataset": report["dataset"],
            "split": report["split"],
            "seed": int(
                report["seed"]
            ),
        }

        for key in METRIC_KEYS:
            record[key] = float(
                classification[key]
            )

        records.append(record)

    datasets = {
        record["dataset"]
        for record in records
    }

    splits = {
        record["split"]
        for record in records
    }

    if len(datasets) != 1:
        raise RuntimeError(
            "Inputs contain multiple datasets."
        )

    if len(splits) != 1:
        raise RuntimeError(
            "Inputs contain multiple splits."
        )

    summary = {
        key: summarize(
            [
                record[key]
                for record in records
            ]
        )
        for key in METRIC_KEYS
    }

    output = {
        "status": "PASS",
        "architecture": "RRL-P",
        "dataset": next(
            iter(datasets)
        ),
        "split": next(iter(splits)),
        "seeds": sorted(
            record["seed"]
            for record in records
        ),
        "records": records,
        "summary": summary,
    }

    arguments.output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.output_json.write_text(
        json.dumps(
            output,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    arguments.output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with arguments.output_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "seed",
                *METRIC_KEYS,
                "path",
            ],
        )

        writer.writeheader()

        for record in records:
            writer.writerow(
                {
                    key: record[key]
                    for key in writer.fieldnames
                }
            )

    print("FINAL STATUS: PASS")
    print(
        f"Dataset: {output['dataset']}"
    )
    print(f"Seeds: {output['seeds']}")

    for key in METRIC_KEYS:
        metric_summary = summary[key]
        standard_deviation = metric_summary["std"]

        if standard_deviation is None:
            spread = "N/A (n=1)"
        else:
            spread = f"{standard_deviation:.6f}"

        print(
            f"{key}: "
            f"{metric_summary['mean']:.6f} "
            f"± {spread}"
        )


if __name__ == "__main__":
    main()
