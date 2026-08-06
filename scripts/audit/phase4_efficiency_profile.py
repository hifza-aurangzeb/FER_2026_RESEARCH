"""Fair multi-batch inference profiling for POSTER++ and RRL-P."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
)
from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)
from scripts.audit.phase4_unified_mechanistic_smoke import (
    count_parameters,
    load_checkpoint_strict,
    profile_model,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 4, 16, 64],
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=40,
    )

    return parser.parse_args()


def average_profiles(
    first: Dict[str, float],
    second: Dict[str, float],
) -> Dict[str, float]:
    return {
        "batch_latency_ms": (
            first["batch_latency_ms"]
            + second["batch_latency_ms"]
        ) / 2.0,
        "sample_latency_ms": (
            first["sample_latency_ms"]
            + second["sample_latency_ms"]
        ) / 2.0,
        "peak_memory_bytes": float(
            max(
                first["peak_memory_bytes"],
                second["peak_memory_bytes"],
            )
        ),
    }


def safe_metadata(
    metadata: Any,
    name: str,
) -> Any:
    return getattr(
        metadata,
        name,
        None,
    )


def main() -> None:
    args = parse_arguments()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for latency profiling."
        )

    if any(
        value <= 0
        for value in args.batch_sizes
    ):
        raise ValueError(
            "All batch sizes must be positive."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.manual_seed(
        args.seed
    )

    torch.cuda.manual_seed_all(
        args.seed
    )

    device = torch.device(
        args.device
    )

    recipe = get_frozen_training_recipe(
        "rafdb"
    )

    maximum_batch_size = max(
        args.batch_sizes
    )

    loaders = build_locked_dataloaders(
        recipe=recipe,
        seed=args.seed,
        batch_size=maximum_batch_size,
        workers=0,
        pin_memory=True,
    )

    batch = next(
        iter(loaders.evaluation_loader)
    )

    all_images = (
        batch.views.teacher.image
        .to(
            device,
            non_blocking=True,
        )
    )

    all_support = (
        batch.views.teacher.valid_support
        .to(
            device,
            non_blocking=True,
        )
    )

    if (
        all_images.shape[0]
        < maximum_batch_size
    ):
        raise RuntimeError(
            "The evaluation loader returned fewer "
            "samples than the largest requested batch."
        )

    model, metadata = build_locked_rrl_poster(
        num_classes=recipe.num_classes,
        device=device,
        crrf_enabled=True,
    )

    checkpoint_metadata = (
        load_checkpoint_strict(
            model,
            args.checkpoint,
        )
    )

    model.eval()

    rows: List[Dict[str, float]] = []

    for batch_size in args.batch_sizes:
        print(
            f"[PROFILE] batch_size={batch_size}",
            flush=True,
        )

        images = all_images[
            :batch_size
        ]

        support = all_support[
            :batch_size
        ]

        # Symmetric order reduces warm-cache and ordering bias.
        baseline_first = profile_model(
            model,
            images,
            support,
            None,
            enable_crrf=False,
            warmup=args.warmup,
            iterations=args.iterations,
        )

        crrf_first = profile_model(
            model,
            images,
            support,
            None,
            enable_crrf=True,
            warmup=args.warmup,
            iterations=args.iterations,
        )

        crrf_second = profile_model(
            model,
            images,
            support,
            None,
            enable_crrf=True,
            warmup=args.warmup,
            iterations=args.iterations,
        )

        baseline_second = profile_model(
            model,
            images,
            support,
            None,
            enable_crrf=False,
            warmup=args.warmup,
            iterations=args.iterations,
        )

        baseline = average_profiles(
            baseline_first,
            baseline_second,
        )

        crrf = average_profiles(
            crrf_first,
            crrf_second,
        )

        latency_overhead = (
            100.0
            * (
                crrf["batch_latency_ms"]
                / baseline["batch_latency_ms"]
                - 1.0
            )
        )

        memory_overhead = (
            100.0
            * (
                crrf["peak_memory_bytes"]
                / max(
                    baseline[
                        "peak_memory_bytes"
                    ],
                    1.0,
                )
                - 1.0
            )
        )

        rows.append(
            {
                "batch_size": batch_size,
                "baseline_batch_latency_ms": (
                    baseline[
                        "batch_latency_ms"
                    ]
                ),
                "crrf_batch_latency_ms": (
                    crrf[
                        "batch_latency_ms"
                    ]
                ),
                "baseline_sample_latency_ms": (
                    baseline[
                        "sample_latency_ms"
                    ]
                ),
                "crrf_sample_latency_ms": (
                    crrf[
                        "sample_latency_ms"
                    ]
                ),
                "latency_overhead_percent": (
                    latency_overhead
                ),
                "baseline_peak_memory_bytes": (
                    baseline[
                        "peak_memory_bytes"
                    ]
                ),
                "crrf_peak_memory_bytes": (
                    crrf[
                        "peak_memory_bytes"
                    ]
                ),
                "memory_overhead_percent": (
                    memory_overhead
                ),
                "baseline_samples_per_second": (
                    1000.0
                    * batch_size
                    / baseline[
                        "batch_latency_ms"
                    ]
                ),
                "crrf_samples_per_second": (
                    1000.0
                    * batch_size
                    / crrf[
                        "batch_latency_ms"
                    ]
                ),
            }
        )

    total_parameters = count_parameters(
        model
    )

    reasoner_parameters = count_parameters(
        model.reasoner
    )

    fusion_parameters = count_parameters(
        model.fusion
    )

    additional_parameters = (
        reasoner_parameters
        + fusion_parameters
    )

    baseline_parameters = (
        total_parameters
        - additional_parameters
    )

    parameter_overhead = (
        100.0
        * additional_parameters
        / max(
            baseline_parameters,
            1,
        )
    )

    report = {
        "status": "PASS",
        "checkpoint": (
            checkpoint_metadata
        ),
        "model_metadata": {
            "num_classes": safe_metadata(
                metadata,
                "num_classes",
            ),
            "lock_version": safe_metadata(
                metadata,
                "lock_version",
            ),
            "model_module": safe_metadata(
                metadata,
                "model_module",
            ),
        },
        "parameters": {
            "total": total_parameters,
            "estimated_baseline": (
                baseline_parameters
            ),
            "additional_crrf": (
                additional_parameters
            ),
            "overhead_percent": (
                parameter_overhead
            ),
        },
        "profiles": rows,
    }

    json_path = (
        args.output_dir
        / "efficiency_profile.json"
    )

    csv_path = (
        args.output_dir
        / "efficiency_profile.csv"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    columns = list(
        rows[0].keys()
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("===== EFFICIENCY PROFILE =====")
    print(
        "Parameter overhead: "
        f"{parameter_overhead:.3f}%"
    )

    for row in rows:
        print(
            f"batch={int(row['batch_size']):>3d} "
            f"latency_overhead="
            f"{row['latency_overhead_percent']:.3f}% "
            f"memory_overhead="
            f"{row['memory_overhead_percent']:.3f}%"
        )

    print("FINAL STATUS: PASS")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
