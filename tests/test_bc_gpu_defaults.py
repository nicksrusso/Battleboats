"""Defaults that keep BC training from resetting the ROCm GPU."""

from __future__ import annotations

import torch

from scripts.train_tactical_bc import default_batch_size


def test_default_batch_size_is_smaller_on_cuda() -> None:
    assert default_batch_size(torch.device("cpu")) == 256
    assert default_batch_size(torch.device("cuda")) == 64
    assert default_batch_size(torch.device("cuda:0")) == 64
