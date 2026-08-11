"""Single-pass feature bridge from POSTER++ to CRRF.

The bridge uses non-mutating forward hooks to capture:

- MobileFaceNet output-layer tensor: [B, 136];
- middle fused POSTER++ feature map: [B, 128, 14, 14];
- post-SE global representation: [B, 768].

The baseline forward computation is not changed and neither backbone is rerun.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle


@dataclass
class PosterFeatureBundle:
    """Captured POSTER++ tensors from one forward pass."""

    baseline_logits: Tensor
    middle_fused_map: Tensor
    global_embedding: Tensor
    raw_landmark_output: Tensor
    classifier_weight: Tensor
    classifier_bias: Optional[Tensor]


def _extract_tensor(
    output: object,
    *,
    capture_name: str,
) -> Tensor:
    """Extract a single tensor from a hook output."""

    if isinstance(output, Tensor):
        return output

    if isinstance(output, (tuple, list)) and len(output) == 1:
        candidate = output[0]

        if isinstance(candidate, Tensor):
            return candidate

    raise RuntimeError(
        f"Capture {capture_name!r} did not produce one tensor. "
        f"Received {type(output).__name__}."
    )


class PosterFeatureBridge(nn.Module):
    """Capture the CRRF integration tensors from a POSTER++ model."""

    def __init__(
        self,
        baseline: nn.Module,
        *,
        middle_channels: int = 128,
        global_dim: int = 768,
        landmark_dim: int = 136,
    ) -> None:
        super().__init__()

        self.baseline = baseline
        self.middle_channels = int(middle_channels)
        self.global_dim = int(global_dim)
        self.landmark_dim = int(landmark_dim)

        self._captures: Dict[str, Tensor] = {}
        self._hook_handles = []

        self._validate_baseline_contract()
        self._register_hooks()

    @property
    def classifier_head(self) -> nn.Module:
        """Return the complete original POSTER++ classification head."""

        return self.baseline.VIT.head

    @property
    def classifier_linear(self) -> nn.Linear:
        """Return the final linear classifier used for class geometry."""

        head = self.classifier_head

        if isinstance(head, nn.Linear):
            linear = head
        else:
            linear = getattr(head, "linear", None)

        if not isinstance(linear, nn.Linear):
            raise RuntimeError(
                "POSTER++ VIT.head does not expose an nn.Linear "
                "classifier through itself or its .linear attribute."
            )

        if linear.in_features != self.global_dim:
            raise RuntimeError(
                "Classifier input dimension differs from the expected "
                f"global dimension: {linear.in_features} versus "
                f"{self.global_dim}."
            )

        return linear

    def _validate_baseline_contract(self) -> None:
        required_paths = (
            ("face_landback",),
            ("face_landback", "output_layer"),
            ("ffn2",),
            ("VIT",),
            ("VIT", "se_block"),
            ("VIT", "head"),
        )

        for path in required_paths:
            current = self.baseline

            for attribute in path:
                if not hasattr(current, attribute):
                    dotted = ".".join(path)
                    raise AttributeError(
                        f"POSTER++ baseline is missing required module "
                        f"{dotted!r}."
                    )

                current = getattr(current, attribute)

        _ = self.classifier_linear

    def _capture_hook(self, name: str):
        def hook(
            module: nn.Module,
            inputs: object,
            output: object,
        ) -> None:
            del module, inputs

            self._captures[name] = _extract_tensor(
                output,
                capture_name=name,
            )

        return hook

    def _register_hooks(self) -> None:
        modules = {
            "raw_landmark_output": (
                self.baseline.face_landback.output_layer
            ),
            "middle_fused_map": self.baseline.ffn2,
            "global_embedding": self.baseline.VIT.se_block,
        }

        for name, module in modules.items():
            handle = module.register_forward_hook(
                self._capture_hook(name)
            )
            self._hook_handles.append(handle)

    def remove_hooks(self) -> None:
        """Remove all bridge hooks."""

        for handle in self._hook_handles:
            if isinstance(handle, RemovableHandle):
                handle.remove()

        self._hook_handles.clear()

    def _validated_middle_map(
        self,
        tensor: Tensor,
    ) -> Tensor:
        """Convert middle fused output to [B, C, H, W]."""

        if tensor.ndim != 4:
            raise RuntimeError(
                "POSTER++ ffn2 output must be four-dimensional, "
                f"but received {tuple(tensor.shape)}."
            )

        if tensor.shape[1] == self.middle_channels:
            middle_map = tensor
        elif tensor.shape[-1] == self.middle_channels:
            middle_map = tensor.permute(
                0,
                3,
                1,
                2,
            ).contiguous()
        else:
            raise RuntimeError(
                "Could not identify the channel dimension of the "
                f"middle fused map {tuple(tensor.shape)}. Expected "
                f"{self.middle_channels} channels."
            )

        return middle_map

    def forward(self, image: Tensor) -> PosterFeatureBundle:
        """Run POSTER++ once and return all CRRF integration tensors."""

        self._captures.clear()

        baseline_logits = self.baseline(image)

        required = {
            "raw_landmark_output",
            "middle_fused_map",
            "global_embedding",
        }

        missing = required.difference(self._captures)

        if missing:
            raise RuntimeError(
                "POSTER++ bridge failed to capture: "
                + ", ".join(sorted(missing))
            )

        if not isinstance(baseline_logits, Tensor):
            raise RuntimeError(
                "POSTER++ baseline output must be a tensor."
            )

        middle_map = self._validated_middle_map(
            self._captures["middle_fused_map"]
        )

        global_embedding = self._captures[
            "global_embedding"
        ]

        raw_landmark_output = self._captures[
            "raw_landmark_output"
        ]

        batch_size = image.shape[0]

        if tuple(global_embedding.shape) != (
            batch_size,
            self.global_dim,
        ):
            raise RuntimeError(
                "Unexpected POSTER++ global embedding shape: "
                f"{tuple(global_embedding.shape)}."
            )

        if tuple(raw_landmark_output.shape) != (
            batch_size,
            self.landmark_dim,
        ):
            raise RuntimeError(
                "Unexpected MobileFaceNet output-layer shape: "
                f"{tuple(raw_landmark_output.shape)}."
            )

        if middle_map.shape[0] != batch_size:
            raise RuntimeError(
                "Middle-map and input batch sizes differ."
            )

        classifier = self.classifier_linear

        return PosterFeatureBundle(
            baseline_logits=baseline_logits,
            middle_fused_map=middle_map,
            global_embedding=global_embedding,
            raw_landmark_output=raw_landmark_output,
            classifier_weight=classifier.weight,
            classifier_bias=classifier.bias,
        )
