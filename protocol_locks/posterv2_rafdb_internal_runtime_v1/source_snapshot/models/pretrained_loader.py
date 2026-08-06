from typing import Any, Dict

import torch
import torch.nn as nn


def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected checkpoint dictionary, received {type(checkpoint)}"
        )

    clean_state = {}

    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[7:]

        clean_state[key] = value

    return clean_state


def _map_ir50_key(key: str):
    """
    Convert the original ArcFace IR50 checkpoint naming:

        body.0 ... body.23

    into the POSTER V2 split backbone naming:

        body1.0 ... body1.2
        body2.0 ... body2.3
        body3.0 ... body3.13

    The final body4 stage is not used by POSTER V2.
    """

    if key.startswith("input_layer."):
        return key

    if not key.startswith("body."):
        return None

    parts = key.split(".")

    if len(parts) < 3:
        return None

    try:
        block_index = int(parts[1])
    except ValueError:
        return None

    suffix = ".".join(parts[2:])

    if 0 <= block_index <= 2:
        return f"body1.{block_index}.{suffix}"

    if 3 <= block_index <= 6:
        return f"body2.{block_index - 3}.{suffix}"

    if 7 <= block_index <= 20:
        return f"body3.{block_index - 7}.{suffix}"

    # body.21 to body.23 belong to the unused fourth IR50 stage.
    return None


def load_ir50_pretrained(
    model: nn.Module,
    checkpoint: Any,
) -> nn.Module:
    checkpoint_state = _extract_state_dict(checkpoint)
    model_state = model.state_dict()

    mapped_state = {}
    skipped_checkpoint_keys = []
    shape_mismatches = []

    for checkpoint_key, value in checkpoint_state.items():
        model_key = _map_ir50_key(checkpoint_key)

        if model_key is None:
            skipped_checkpoint_keys.append(checkpoint_key)
            continue

        if model_key not in model_state:
            skipped_checkpoint_keys.append(checkpoint_key)
            continue

        if tuple(value.shape) != tuple(model_state[model_key].shape):
            shape_mismatches.append(
                (
                    checkpoint_key,
                    model_key,
                    tuple(value.shape),
                    tuple(model_state[model_key].shape),
                )
            )
            continue

        mapped_state[model_key] = value

    incompatible = model.load_state_dict(mapped_state, strict=False)

    # output_layer is registered in the local IR50 implementation but is not
    # called by its forward method. It is intentionally not loaded.
    active_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith("output_layer.")
    ]

    if active_missing:
        preview = "\n".join(active_missing[:20])
        raise RuntimeError(
            "IR50 active backbone tensors remain missing:\n" + preview
        )

    if shape_mismatches:
        preview = "\n".join(str(item) for item in shape_mismatches[:20])
        raise RuntimeError(
            "IR50 checkpoint shape mismatches were found:\n" + preview
        )

    loaded_elements = sum(tensor.numel() for tensor in mapped_state.values())

    active_elements = sum(
        tensor.numel()
        for key, tensor in model_state.items()
        if not key.startswith("output_layer.")
    )

    coverage = 100.0 * loaded_elements / active_elements

    print("IR50 pretrained loading:")
    print(f"  Loaded tensors:             {len(mapped_state)}")
    print(f"  Missing active tensors:     {len(active_missing)}")
    print(f"  Missing unused tensors:     {len(incompatible.missing_keys)}")
    print(f"  Shape mismatches:           {len(shape_mismatches)}")
    print(f"  Active parameter coverage:  {coverage:.2f}%")
    print(f"  Skipped checkpoint tensors: {len(skipped_checkpoint_keys)}")

    return model
