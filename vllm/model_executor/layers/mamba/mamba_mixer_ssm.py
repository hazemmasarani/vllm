# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.model_executor.layers.mamba.mamba_mixer import MambaMixer
from vllm.model_executor.layers.mamba.mamba_sg import MambaSGExchange


class MambaMixerSSM(MambaMixer):
    """Run the Mamba recurrence and exchange its ungated output."""

    def __init__(self, *, intermediate_size: int, **kwargs):
        super().__init__(
            intermediate_size=intermediate_size,
            sg_exchange=MambaSGExchange(intermediate_size, is_gate=False),
            **kwargs,
        )
