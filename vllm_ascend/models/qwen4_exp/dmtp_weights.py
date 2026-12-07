# SPDX-License-Identifier: Apache-2.0
"""Load the native MTP from the same verifier revision used for inference."""

import json
from collections import defaultdict
from collections.abc import Iterator

import torch
from safetensors import safe_open
from transformers.utils import cached_file


def target_mtp_weights(model: str, revision: str | None, cache_dir: str | None) -> Iterator[tuple[str, torch.Tensor]]:
    """Read only the native MTP tensors on CPU, retaining the target checkpoint's HF names."""
    location = dict(revision=revision, cache_dir=cache_dir)
    index = cached_file(model, "model.safetensors.index.json", _raise_exceptions_for_missing_entries=False, **location)
    files: dict[str, list[str]] = defaultdict(list)
    if index is not None:
        with open(index, encoding="utf-8") as handle:
            for name, filename in json.load(handle)["weight_map"].items():
                if name.startswith("mtp."):
                    files[filename].append(name)
    else:
        files["model.safetensors"] = []

    found = False
    for filename, names in files.items():
        path = cached_file(model, filename, **location)
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in names or sorted(k for k in shard.keys() if k.startswith("mtp.")):  # noqa: SIM118
                found = True
                yield name.removeprefix("mtp."), shard.get_tensor(name)
    if not found:
        raise ValueError(f"T1 residual draft requires native mtp.* weights in the target checkpoint {model}")
