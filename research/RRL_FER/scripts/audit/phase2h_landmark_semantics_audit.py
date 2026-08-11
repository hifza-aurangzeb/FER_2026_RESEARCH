"""MobileFaceNet 136-D landmark layout and ordering audit.

The audit compares two possible output layouts:

1. interleaved:
   [x1, y1, x2, y2, ..., x68, y68]

2. split:
   [x1, ..., x68, y1, ..., y68]

Evidence used:

- coordinate range;
- horizontal-flip equivariance under the conventional 68-point mirror map;
- anatomical-chain continuity;
- visual overlays with landmark indices.

This audit does not silently approve the landmark interpretation. It produces
numerical and visual evidence for review.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from rrlfer.models.poster_feature_bridge import PosterFeatureBridge
from third_party.posterv2_locked_v2.models.PosterV2_7cls import (
    pyramid_trans_expr2 as PosterV2Seven,
)


MIRROR_PERMUTATION: Tuple[int, ...] = (
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
    27, 28, 29, 30,
    35, 34, 33, 32, 31,
    45, 44, 43, 42, 47, 46,
    39, 38, 37, 36, 41, 40,
    54, 53, 52, 51, 50, 49, 48,
    59, 58, 57, 56, 55,
    64, 63, 62, 61, 60,
    67, 66, 65,
)

CHAINS: Tuple[Tuple[int, ...], ...] = (
    tuple(range(0, 17)),
    tuple(range(17, 22)),
    tuple(range(22, 27)),
    tuple(range(27, 31)),
    tuple(range(31, 36)),
    (36, 37, 38, 39, 40, 41, 36),
    (42, 43, 44, 45, 46, 47, 42),
    (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 48),
    (60, 61, 62, 63, 64, 65, 66, 67, 60),
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-list",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--normalization",
        choices=("none", "minus_one_one", "imagenet"),
        default="none",
    )

    return parser.parse_args()


def decode_landmarks(
    raw_output: torch.Tensor,
    layout: str,
) -> torch.Tensor:
    if tuple(raw_output.shape) != (136,):
        raise ValueError(
            f"Expected a 136-vector, received {tuple(raw_output.shape)}."
        )

    if layout == "interleaved":
        return raw_output.reshape(68, 2)

    if layout == "split":
        return torch.stack(
            (
                raw_output[:68],
                raw_output[68:],
            ),
            dim=-1,
        )

    raise ValueError(f"Unknown layout: {layout}")


def normalize_image(
    tensor: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == "none":
        return tensor

    if mode == "minus_one_one":
        return (tensor - 0.5) / 0.5

    if mode == "imagenet":
        mean_tensor = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=tensor.dtype,
            device=tensor.device,
        ).view(1, 3, 1, 1)

        std_tensor = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=tensor.dtype,
            device=tensor.device,
        ).view(1, 3, 1, 1)

        return (tensor - mean_tensor) / std_tensor

    raise ValueError(f"Unknown normalization: {mode}")


def align_flipped_prediction(
    flipped_coordinates: torch.Tensor,
) -> torch.Tensor:
    index = torch.tensor(
        MIRROR_PERMUTATION,
        dtype=torch.long,
    )

    aligned = flipped_coordinates.index_select(
        0,
        index,
    ).clone()

    aligned[:, 0] = 1.0 - aligned[:, 0]

    return aligned


def chain_continuity(
    coordinates: torch.Tensor,
) -> float:
    distances: List[torch.Tensor] = []

    for chain in CHAINS:
        index = torch.tensor(
            chain,
            dtype=torch.long,
        )

        points = coordinates.index_select(
            0,
            index,
        )

        distances.append(
            torch.linalg.vector_norm(
                points[1:] - points[:-1],
                dim=-1,
            )
        )

    return float(
        torch.cat(distances).mean().item()
    )


def layout_metrics(
    original: torch.Tensor,
    flipped: torch.Tensor,
) -> Dict[str, float]:
    aligned_flipped = align_flipped_prediction(
        flipped
    )

    difference = original - aligned_flipped

    per_point_distance = torch.linalg.vector_norm(
        difference,
        dim=-1,
    )

    within_range = (
        (original >= 0.0)
        & (original <= 1.0)
    ).float()

    x_span = original[:, 0].max() - original[:, 0].min()
    y_span = original[:, 1].max() - original[:, 1].min()

    jaw_x = original[:17, 0]
    jaw_difference = jaw_x[1:] - jaw_x[:-1]

    increasing_fraction = (
        jaw_difference > 0
    ).float().mean()

    decreasing_fraction = (
        jaw_difference < 0
    ).float().mean()

    return {
        "flip_rmse": float(
            torch.sqrt(
                difference.square().mean()
            ).item()
        ),
        "flip_mean_point_error": float(
            per_point_distance.mean().item()
        ),
        "flip_median_point_error": float(
            per_point_distance.median().item()
        ),
        "coordinate_fraction_in_unit_range": float(
            within_range.mean().item()
        ),
        "x_span": float(x_span.item()),
        "y_span": float(y_span.item()),
        "chain_continuity": chain_continuity(
            original
        ),
        "jaw_monotonic_fraction": float(
            torch.maximum(
                increasing_fraction,
                decreasing_fraction,
            ).item()
        ),
    }


def draw_overlay(
    image: Image.Image,
    coordinates: torch.Tensor,
    title: str,
) -> Image.Image:
    canvas = image.resize(
        (448, 448),
        Image.Resampling.BILINEAR,
    )

    draw = ImageDraw.Draw(canvas)

    width, height = canvas.size

    display_coordinates = coordinates.clamp(
        -0.10,
        1.10,
    )

    points: List[Tuple[float, float]] = []

    for point in display_coordinates:
        points.append(
            (
                float(point[0]) * (width - 1),
                float(point[1]) * (height - 1),
            )
        )

    for chain in CHAINS:
        chain_points = [
            points[index]
            for index in chain
        ]

        draw.line(
            chain_points,
            fill=(50, 220, 255),
            width=2,
        )

    for index, (x_coordinate, y_coordinate) in enumerate(points):
        radius = 3

        draw.ellipse(
            (
                x_coordinate - radius,
                y_coordinate - radius,
                x_coordinate + radius,
                y_coordinate + radius,
            ),
            fill=(255, 70, 70),
            outline=(255, 255, 255),
        )

        draw.text(
            (
                x_coordinate + 4,
                y_coordinate - 5,
            ),
            str(index),
            fill=(255, 255, 0),
        )

    draw.rectangle(
        (0, 0, width, 24),
        fill=(0, 0, 0),
    )

    draw.text(
        (7, 6),
        title,
        fill=(255, 255, 255),
    )

    return canvas


def make_contact_sheet(
    original: Image.Image,
    interleaved: Image.Image,
    split: Image.Image,
) -> Image.Image:
    original_panel = original.resize(
        (448, 448),
        Image.Resampling.BILINEAR,
    )

    sheet = Image.new(
        "RGB",
        (448 * 3, 448),
        color=(0, 0, 0),
    )

    sheet.paste(original_panel, (0, 0))
    sheet.paste(interleaved, (448, 0))
    sheet.paste(split, (896, 0))

    return sheet


def main() -> None:
    arguments = parse_arguments()

    image_paths = [
        Path(line.strip())
        for line in arguments.image_list.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if len(image_paths) < 4:
        raise RuntimeError(
            "At least four real FER images are required."
        )

    missing = [
        path
        for path in image_paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing audit images:\n"
            + "\n".join(str(path) for path in missing)
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this audit."
        )

    device = torch.device("cuda:0")

    torch.cuda.set_device(device)
    torch.cuda.init()

    arguments.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.manual_seed(20260806)
    torch.cuda.manual_seed_all(20260806)

    baseline = PosterV2Seven(
        num_classes=7,
    ).to(device)

    baseline.eval()

    bridge = PosterFeatureBridge(
        baseline=baseline,
        middle_channels=128,
        global_dim=768,
        landmark_dim=136,
    )

    records: List[Dict[str, object]] = []

    print("===== RRL-FER PHASE 2H LANDMARK SEMANTICS AUDIT =====")
    print(
        "CUDA_VISIBLE_DEVICES: "
        f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'UNSET')}"
    )
    print(f"Device: {torch.cuda.get_device_name(device)}")
    print(f"Images: {len(image_paths)}")
    print(f"Normalization: {arguments.normalization}")
    print()

    for image_index, image_path in enumerate(image_paths):
        image = Image.open(image_path).convert("RGB")

        resized = image.resize(
            (224, 224),
            Image.Resampling.BILINEAR,
        )

        tensor = TF.to_tensor(
            resized
        ).unsqueeze(0).to(device)

        tensor = normalize_image(
            tensor,
            arguments.normalization,
        )

        flipped_tensor = torch.flip(
            tensor,
            dims=(-1,),
        )

        with torch.inference_mode():
            original_output = bridge(
                tensor
            ).raw_landmark_output[0].float().cpu()

            flipped_output = bridge(
                flipped_tensor
            ).raw_landmark_output[0].float().cpu()

        image_record: Dict[str, object] = {
            "image": str(image_path),
            "raw_minimum": float(
                original_output.min().item()
            ),
            "raw_maximum": float(
                original_output.max().item()
            ),
            "layouts": {},
        }

        overlays: Dict[str, Image.Image] = {}

        for layout in ("interleaved", "split"):
            original_coordinates = decode_landmarks(
                original_output,
                layout,
            )

            flipped_coordinates = decode_landmarks(
                flipped_output,
                layout,
            )

            metrics = layout_metrics(
                original_coordinates,
                flipped_coordinates,
            )

            image_record["layouts"][layout] = metrics

            overlays[layout] = draw_overlay(
                resized,
                original_coordinates,
                (
                    f"{layout} | flip RMSE "
                    f"{metrics['flip_rmse']:.4f}"
                ),
            )

        contact_sheet = make_contact_sheet(
            resized,
            overlays["interleaved"],
            overlays["split"],
        )

        output_path = (
            arguments.output_dir
            / f"{image_index:02d}_comparison.png"
        )

        contact_sheet.save(output_path)

        image_record["comparison_image"] = str(
            output_path
        )

        records.append(image_record)

        print(
            f"[IMAGE {image_index:02d}] "
            f"{image_path}"
        )

        print(
            "  interleaved flip RMSE: "
            f"{image_record['layouts']['interleaved']['flip_rmse']:.6f}"
        )

        print(
            "  split flip RMSE:       "
            f"{image_record['layouts']['split']['flip_rmse']:.6f}"
        )

        print(
            f"  visualization: {output_path}"
        )

    aggregate: Dict[str, Dict[str, float]] = {}

    for layout in ("interleaved", "split"):
        aggregate[layout] = {}

        metric_names = records[0]["layouts"][layout].keys()

        for metric_name in metric_names:
            aggregate[layout][metric_name] = mean(
                float(
                    record["layouts"][layout][metric_name]
                )
                for record in records
            )

    interleaved_rmse = aggregate[
        "interleaved"
    ]["flip_rmse"]

    split_rmse = aggregate[
        "split"
    ]["flip_rmse"]

    preferred_layout = (
        "interleaved"
        if interleaved_rmse < split_rmse
        else "split"
    )

    larger_rmse = max(
        interleaved_rmse,
        split_rmse,
    )

    smaller_rmse = min(
        interleaved_rmse,
        split_rmse,
    )

    separation_ratio = (
        smaller_rmse / larger_rmse
        if larger_rmse > 0
        else 1.0
    )

    evidence_strength = (
        "STRONG_NUMERICAL_SEPARATION"
        if separation_ratio <= 0.50
        else "AMBIGUOUS_NUMERICAL_SEPARATION"
    )

    report = {
        "status": "NEEDS_VISUAL_CONFIRMATION",
        "normalization": arguments.normalization,
        "image_count": len(records),
        "mirror_permutation": list(
            MIRROR_PERMUTATION
        ),
        "aggregate": aggregate,
        "preferred_layout_by_flip_equivariance": (
            preferred_layout
        ),
        "layout_separation_ratio": (
            separation_ratio
        ),
        "evidence_strength": evidence_strength,
        "records": records,
    }

    report_path = (
        arguments.output_dir
        / "landmark_semantics_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("===== AGGREGATE RESULTS =====")
    print(
        "Interleaved mean flip RMSE: "
        f"{interleaved_rmse:.6f}"
    )
    print(
        "Split mean flip RMSE:       "
        f"{split_rmse:.6f}"
    )
    print(
        "Preferred numerical layout: "
        f"{preferred_layout}"
    )
    print(
        "Separation ratio: "
        f"{separation_ratio:.6f}"
    )
    print(
        f"Evidence strength: {evidence_strength}"
    )
    print()
    print("FINAL STATUS: NEEDS_VISUAL_CONFIRMATION")
    print(f"JSON report: {report_path}")


if __name__ == "__main__":
    main()
