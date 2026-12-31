"""Tiny Warp kernel compiled only for an explicitly requested execution check."""

import importlib
from typing import Any

wp = importlib.import_module("warp")


@wp.kernel
def _transform(values: wp.array(dtype=wp.int32), output: wp.array(dtype=wp.int32)):  # type: ignore[valid-type]
    index = wp.tid()
    output[index] = values[index] * 2 + 1


def verify(device: Any) -> bool:
    values = wp.array([1, 2, 3, 4], dtype=wp.int32, device=device)
    output = wp.empty(4, dtype=wp.int32, device=device)
    wp.launch(_transform, dim=4, inputs=[values], outputs=[output], device=device)
    wp.synchronize_device(device)
    return bool(output.numpy().tolist() == [3, 5, 7, 9])
