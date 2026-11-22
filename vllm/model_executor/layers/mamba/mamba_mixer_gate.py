# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import NamedTuple

import torch
import torch.nn.functional as F

from vllm.config import CacheConfig, ModelConfig, get_current_vllm_config
from vllm.distributed.parallel_state import get_mamba_branch_tp_group
from vllm.distributed.utils import divide
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MAMBA_SPLIT_COMMUNICATION_KEY,
    broadcast_mamba_split_output,
    mamba_split_all_reduce_product,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mamba_attn import MambaGateBatchMetadata


# Adapted from transformers.models.mamba.modeling_mamba.MambaMixer
# --8<-- [start:mamba_mixer_gate]
@PluggableLayer.register("mamba_mixer_gate")
class MambaMixerGate(PluggableLayer):
    """Compute the Mamba gate for prefill and decode tokens."""

    # --8<-- [end:mamba_mixer_gate]

    def __init__(
        self,
        hidden_size: int,
        ssm_state_size: int,
        conv_kernel_size: int,
        intermediate_size: int,
        time_step_rank: int,
        use_conv_bias: bool,
        use_bias: bool,
        use_rms_norm: bool,
        rms_norm_has_weight: bool = True,
        rms_norm_eps: float = 1e-5,
        activation="silu",
        is_lora_enabled: bool = False,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        vllm_config = get_current_vllm_config()
        tp_group = get_mamba_branch_tp_group()
        self.channel_offset = tp_group.rank_in_group * divide(
            intermediate_size, tp_group.world_size
        )

        self.in_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size],
            bias=use_bias,
            prefix=f"{prefix}.in_proj",
            tp_group=tp_group,
        )

        self.out_proj = None
        if vllm_config.parallel_config.tensor_parallel_size_ssm == 0:
            self.out_proj = RowParallelLinear(
                intermediate_size,
                hidden_size,
                bias=use_bias,
                input_is_parallel=True,
                prefix=f"{prefix}.out_proj",
                tp_group=tp_group,
            )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.prefix = prefix

    def forward(self, hidden_states: torch.Tensor, output: torch.Tensor):
        torch.ops.vllm.mamba_mixer_gate(
            hidden_states,
            output,
            _encode_layer_name(self.prefix),
        )

    def forward_impl(self, hidden_states: torch.Tensor, output: torch.Tensor):
        """Apply the gate projection and SiLU for prefill and decode."""
        forward_context: ForwardContext = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        workspace = forward_context.additional_kwargs.get(MAMBA_SPLIT_COMMUNICATION_KEY)

        attn_metadata = None
        if attn_metadata_raw is not None:
            assert isinstance(attn_metadata_raw, dict)
            attn_metadata = attn_metadata_raw.get(MambaGateBatchMetadata.KEY)

        # 1. Gate input projection.
        gate = self.in_proj(hidden_states)[0].transpose(-2, -1)

        if attn_metadata is None:
            # V1 profile run.
            assert workspace is None, "Mamba gate exchange requires batch metadata"
            if self.out_proj is None:
                output.zero_()
            else:
                gate_tokens = F.silu(gate).transpose(-2, -1).contiguous()
                output.copy_(self.out_proj(gate_tokens)[0])
            return

        assert isinstance(attn_metadata, MambaGateBatchMetadata)
        num_prefill_tokens = attn_metadata.num_prefill_tokens
        num_decode_tokens = attn_metadata.num_decode_tokens
        has_prefill = num_prefill_tokens > 0
        has_decode = num_decode_tokens > 0
        num_actual_tokens = num_prefill_tokens + num_decode_tokens
        if num_actual_tokens == 0:
            return

        prefill_decode_split = split_batch_to_prefill_and_decode(
            gate,
            num_prefill_tokens,
            num_decode_tokens,
        )
        gate_p = prefill_decode_split.gate_p
        gate_d = prefill_decode_split.gate_d

        # 2. Activate the two parts separately and retain decode-first order.
        gate_outputs = []
        if has_prefill:
            if workspace is not None:
                mamba_split_all_reduce_product(
                    F.silu(gate_p.float()), workspace, self.channel_offset
                )
            else:
                gate_outputs.append(F.silu(gate_p))

        if has_decode:
            if workspace is not None:
                mamba_split_all_reduce_product(
                    F.silu(gate_d.float()), workspace, self.channel_offset
                )
            else:
                gate_outputs.insert(0, F.silu(gate_d))

        if workspace is not None:
            broadcast_mamba_split_output(output[:num_actual_tokens])
            return

        assert self.out_proj is not None, "Mamba gate-only output projection is missing"
        gate_combined = (
            gate_outputs[0]
            if len(gate_outputs) == 1
            else torch.cat(gate_outputs, dim=-1)
        )

        # 3. Final output projection.
        gate_tokens = gate_combined.transpose(-2, -1).contiguous()
        out = self.out_proj(gate_tokens)[0]

        output[:num_actual_tokens] = out


class PrefillDecodeSplit(NamedTuple):
    gate_p: torch.Tensor
    gate_d: torch.Tensor


def split_batch_to_prefill_and_decode(
    gate: torch.Tensor,
    num_prefill_tokens: int,
    num_decode_tokens: int,
) -> PrefillDecodeSplit:
    num_actual_tokens = num_prefill_tokens + num_decode_tokens

    # In v1, decode tokens come first, then prefill tokens.
    gate_d, gate_p = torch.split(
        gate[..., :num_actual_tokens], [num_decode_tokens, num_prefill_tokens], dim=-1
    )

    return PrefillDecodeSplit(
        gate_p=gate_p,
        gate_d=gate_d,
    )


def mamba_mixer_gate(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self.forward_impl(hidden_states=hidden_states, output=output)


def mamba_mixer_gate_fake(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    return


direct_register_custom_op(
    op_name="mamba_mixer_gate",
    op_func=mamba_mixer_gate,
    mutates_args=["output"],
    fake_impl=mamba_mixer_gate_fake,
)
