# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""PyTorch float NNUE model mirroring the C++ quantized engine.

Architecture (SPEC "Net architecture"; see docs/SPEC.md):
    acc = ftBias + sum_rows FT[f]        (STM perspective only in training)
    act = clamp(acc, 0, 1)               (clipped ReLU)
    out = head(act)                      (single scalar)

This float architecture mirrors the C++ quantized engine: the quantized
forward uses QA=256 with actInt = clamp(accInt, 0, QA), i.e. the integer
analogue of the float clamp(acc, 0, 1) used here, so quantization error
stays small and the exported NKNN1 net behaves like this network.

FT weight shape is feature-major [24576][1024] (FT_INPUT x L1): row f is
the L1-vector for feature f. This matches the NKNN1 net file rows, which
store ft[ftInput][l1] row-major in the same feature-major order, so export
is a direct quantization of ft.weight rows with no transpose.

Training note: only the side-to-move (STM) perspective accumulator is
computed here; the other perspective is maintained at inference by the
engine's own accumulator. Multi-GPU training uses MANUAL row-split
replicas in train.py (nn.DataParallel cannot scatter EmbeddingBag
offsets correctly -- audit-proven crash); this module stays a plain
nn.Module and knows nothing about devices/replication.

Initialisation: ft.weight ~ N(0, 0.02^2), ft_bias = 0, head.weight ~
N(0, 0.01^2), head.bias = 0. Random (non-symmetric) init is required:
symmetric zero/equal init would deadlock -- every FT row would receive
identical gradients (and identical updates) and features could never
specialise. Small random init breaks symmetry while keeping initial
activations/out near zero, which quantizes cleanly to NKNN1.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["FT_INPUT", "L1", "NNUEModel", "target_from_labels", "count_parameters"]

FT_INPUT = 24576  # 32 king buckets * 768 (12 piece codes * 64 squares)
L1 = 1024  # accumulator / hidden width


class NNUEModel(nn.Module):
    """HalfKA-style NNUE float model: EmbeddingBag FT + clamped head.

    State-dict keys: ``ft.weight`` [24576][1024], ``ft_bias`` [1024],
    ``head.weight`` [1][1024], ``head.bias`` [1].
    """

    def __init__(self) -> None:
        super().__init__()
        # mode='sum' (not 'mean'): accumulator is a plain sum of rows.
        # sparse=False so replica gradient sync/AdamW see dense grads.
        self.ft = nn.EmbeddingBag(FT_INPUT, L1, mode="sum", sparse=False)
        self.ft_bias = nn.Parameter(torch.zeros(L1))
        self.head = nn.Linear(L1, 1, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        # Random init breaks symmetry (see module docstring); zero init
        # for all rows would deadlock learning.
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.ft_bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(
        self, indices: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        """Forward from flattened feature indices + per-row offsets.

        Args:
            indices: LongTensor [totalFeatures] of feature ids in
                [0, FT_INPUT), concatenated row by row.
            offsets: LongTensor [batch] start offset of each row in
                ``indices`` (EmbeddingBag convention). Empty rows are
                legal: a row with offset[i] == offset[i+1] (or a trailing
                empty row) contributes only ``ft_bias``.

        Returns:
            Tensor [batch] of scalar outputs (last dim squeezed).
        """
        acc = self.ft(indices, offsets) + self.ft_bias
        act = torch.clamp(acc, 0.0, 1.0)
        return self.head(act).squeeze(-1)

    def forward_batched(self, features_list: list[list[int]]) -> torch.Tensor:
        """Convenience forward from a list of per-position feature lists.

        Builds ``indices``/``offsets`` on the model's device and calls
        :meth:`forward`. Used by smoke tests; the training loop should
        pass pre-built tensors to :meth:`forward` directly.
        """
        device = self.ft.weight.device
        if len(features_list) == 0:
            return torch.empty(0, dtype=self.ft.weight.dtype, device=device)
        offsets_list: list[int] = []
        flat: list[int] = []
        for feats in features_list:
            offsets_list.append(len(flat))
            flat.extend(int(f) for f in feats)
        indices = torch.tensor(flat, dtype=torch.long, device=device)
        offsets = torch.tensor(offsets_list, dtype=torch.long, device=device)
        return self.forward(indices, offsets)

    def count_parameters(self) -> int:
        """Total number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())


def count_parameters(model: nn.Module) -> int:
    """Total parameter count of ``model`` (module-level helper)."""
    return sum(p.numel() for p in model.parameters())


def target_from_labels(
    score_cp_stm: torch.Tensor, result_stm: torch.Tensor
) -> torch.Tensor:
    """Trainer target per SPEC: clamp(0.85*tanh(cp/600) + 0.15*result, -1, 1).

    Args:
        score_cp_stm: teacher centipawns from STM perspective (any numeric
            dtype; promoted to float if integral).
        result_stm: game result from STM perspective in {-1, 0, +1}.

    Returns:
        Float tensor of targets in [-1, 1] on the inputs' device.
    """
    cp = score_cp_stm
    if not cp.is_floating_point():
        cp = cp.float()
    result = result_stm.to(dtype=cp.dtype)
    return torch.clamp(0.85 * torch.tanh(cp / 600.0) + 0.15 * result, -1.0, 1.0)
