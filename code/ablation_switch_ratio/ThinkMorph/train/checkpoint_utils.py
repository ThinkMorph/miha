"""Small, CPU-safe helpers shared by checkpoint save paths."""

import torch


CHECKPOINT_FLOAT_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def resolve_checkpoint_float_dtype(name: str) -> torch.dtype:
    """Resolve the supported on-disk floating-point dtype name."""
    try:
        return CHECKPOINT_FLOAT_DTYPES[name.lower()]
    except (AttributeError, KeyError) as exc:
        choices = ", ".join(sorted(CHECKPOINT_FLOAT_DTYPES))
        raise ValueError(
            f"Unsupported checkpoint model dtype {name!r}; choose one of: {choices}"
        ) from exc


def cast_floating_state_dict_(state_dict, dtype: torch.dtype):
    """Cast floating tensors in place while preserving integer/bool buffers.

    Updating one value at a time avoids holding a second full model state dict
    in host memory during a large FSDP full-state export.
    """
    if dtype not in CHECKPOINT_FLOAT_DTYPES.values():
        raise ValueError(f"Unsupported checkpoint floating dtype: {dtype}")
    for name in state_dict:
        tensor = state_dict[name]
        if torch.is_tensor(tensor) and torch.is_floating_point(tensor):
            state_dict[name] = tensor.to(dtype=dtype)
    return state_dict
