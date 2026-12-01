# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.mamba_sg import (
    MambaSGExchange,
    MambaSGInputProjection,
)
from vllm.utils.torch_utils import _encode_layer_name


@PluggableLayer.register("mamba_mixer_gate")
class MambaMixerGate(PluggableLayer):
    """Compute and exchange activated gates without allocating SSM state."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        use_bias: bool,
        prefix: str,
        sg_exchange: MambaSGExchange,
    ):
        super().__init__()
        self.prefix = prefix
        self.exchange = sg_exchange
        self.in_proj = MambaSGInputProjection(
            hidden_size,
            intermediate_size,
            is_gate=True,
            bias=use_bias,
            prefix=f"{prefix}.in_proj",
            tp_size=self.exchange.tp_size,
            tp_rank=self.exchange.tp_rank,
        )
        self.out_proj = self.exchange.make_out_proj(
            hidden_size, bias=use_bias, prefix=f"{prefix}.out_proj"
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def forward(self, hidden_states: torch.Tensor, output: torch.Tensor):
        torch.ops.vllm.mamba_mixer(
            hidden_states, output, _encode_layer_name(self.prefix)
        )

    def forward_impl(self, hidden_states: torch.Tensor, output: torch.Tensor):
        gate = torch.nn.functional.silu(self.in_proj(hidden_states)[0])
        self.exchange.project(
            gate.transpose(0, 1), output, self.out_proj, gate.shape[0]
        )
