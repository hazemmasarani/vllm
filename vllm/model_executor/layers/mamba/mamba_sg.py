# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

from vllm.distributed.parallel_state import (
    get_mamba_branch_group,
    get_tensor_model_parallel_gate_rank,
    get_tensor_model_parallel_gate_size,
    get_tensor_model_parallel_ssm_rank,
    get_tensor_model_parallel_ssm_size,
    get_tp_group,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import ParallelConfig


class MambaSGExchange:
    """Exchange matching gate and scan channels between Mamba branches."""

    @classmethod
    def for_mixer(
        cls, parallel_config: "ParallelConfig", intermediate_size: int, mixer_index: int
    ) -> "MambaSGExchange | None":
        if not parallel_config.enable_sg_parallel:
            return None
        return cls(
            intermediate_size,
            rotation=mixer_index if parallel_config.sg_rotate_roles else 0,
        )

    def __init__(self, intermediate_size: int, *, rotation: int = 0):
        gate_size = get_tensor_model_parallel_gate_size()
        ssm_size = get_tensor_model_parallel_ssm_size()
        tp_group = get_tp_group()
        tp_size = tp_group.world_size
        rotation %= tp_size
        self.is_gate = (tp_group.rank_in_group - rotation) % tp_size < gate_size
        self.exchange_group = tp_group.device_group
        self.intermediate_size = intermediate_size
        self.tp_size = gate_size if self.is_gate else ssm_size
        self.tp_rank = (
            get_tensor_model_parallel_gate_rank(rotation)
            if self.is_gate
            else get_tensor_model_parallel_ssm_rank(rotation)
        )
        self.branch_group = (
            get_mamba_branch_group(rotation).device_group if self.tp_size > 1 else None
        )
        self.uneven = gate_size != ssm_size

        width = intermediate_size // self.tp_size
        start = self.tp_rank * width
        end = start + width

        peer_size = ssm_size if self.is_gate else gate_size
        peer_width = intermediate_size // peer_size
        first_peer = rotation + (gate_size if self.is_gate else 0)
        self.split_sizes = [0] * tp_size
        wrapped_channels = 0
        for peer_rank in range(peer_size):
            lo = max(start, peer_rank * peer_width)
            hi = min(end, (peer_rank + 1) * peer_width)
            channels = max(0, hi - lo)
            peer = first_peer + peer_rank
            self.split_sizes[peer % tp_size] = channels
            if peer >= tp_size:
                wrapped_channels += channels
        self.peer_order_shift = wrapped_channels % width

    def reduce(self, value: torch.Tensor) -> None:
        if self.branch_group is not None:
            torch.distributed.all_reduce(value, group=self.branch_group)

    def make_out_proj(
        self, hidden_size: int, *, bias: bool, prefix: str
    ) -> RowParallelLinear:
        return RowParallelLinear(
            self.intermediate_size,
            hidden_size,
            bias=bias,
            skip_bias_add=True,
            input_is_parallel=True,
            reduce_results=False,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            prefix=prefix,
        )

    def project(
        self,
        local: torch.Tensor,
        output: torch.Tensor,
        out_proj: RowParallelLinear,
        num_tokens: int,
    ) -> None:
        if num_tokens < output.shape[0]:
            local = torch.nn.functional.pad(local, (0, output.shape[0] - num_tokens))
        # All-to-all orders shards by physical peer rank. The wrapped peers
        # hold the last logical channels but come first in physical order.
        send = (
            local.roll(self.peer_order_shift, dims=0)
            if self.peer_order_shift
            else local.contiguous()
        )
        recv = torch.empty_like(send)
        torch.distributed.all_to_all_single(
            recv,
            send,
            output_split_sizes=self.split_sizes,
            input_split_sizes=self.split_sizes,
            group=self.exchange_group,
        )
        gated = send * recv
        if self.peer_order_shift:
            gated = gated.roll(-self.peer_order_shift, dims=0)
        gated = gated.transpose(0, 1).contiguous()

        # Different shard boundaries introduce different rounding in the
        # branch-local sums. Accumulate those projections in FP32.
        if self.uneven and gated.dtype in (torch.float16, torch.bfloat16):
            if current_platform.is_cuda():
                projected = torch.mm(gated, out_proj.weight.T, out_dtype=torch.float32)
            else:
                projected = torch.nn.functional.linear(
                    gated.float(), out_proj.weight.float()
                )
            bias = out_proj.bias
        else:
            projected, bias = out_proj(gated)
        self.reduce(projected)
        if bias is not None:
            projected.add_(bias)
        output.copy_(projected)


class MambaSGInputProjection(ColumnParallelLinear):
    """Load one half of the checkpoint's packed [SSM, gate] input projection."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, *, is_gate: bool, **kwargs
    ):
        self.is_gate = is_gate
        super().__init__(hidden_size, intermediate_size, **kwargs)

    def _branch_weight(self, loaded_weight: torch.Tensor) -> torch.Tensor:
        if loaded_weight.shape[0] == 2 * self.output_size:
            offset = self.output_size if self.is_gate else 0
            return loaded_weight.narrow(0, offset, self.output_size)
        return loaded_weight

    def weight_loader(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        super().weight_loader(param, self._branch_weight(loaded_weight))

    def weight_loader_v2(
        self, param: BasevLLMParameter, loaded_weight: torch.Tensor
    ) -> None:
        super().weight_loader_v2(param, self._branch_weight(loaded_weight))
