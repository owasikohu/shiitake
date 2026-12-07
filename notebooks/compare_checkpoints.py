"""Compare the training state from uninterrupted vs interrupted/resumed probes."""
import sys

import torch


def compare(left, right, path="state"):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6, msg=lambda message: f"{path}: {message}")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"Keys differ at {path}")
        for key in left:
            compare(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        for index, pair in enumerate(zip(left, right, strict=True)):
            compare(*pair, f"{path}.{index}")
    elif left != right:
        raise ValueError(f"State differs at {path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: compare_checkpoints.py UNINTERRUPTED RESUMED")
    compare(*(torch.load(path, map_location="cpu", weights_only=True) for path in sys.argv[1:]))
    print("Checkpoint state matches")
