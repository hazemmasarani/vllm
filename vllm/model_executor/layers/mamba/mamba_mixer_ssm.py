# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.model_executor.layers.mamba.mamba_mixer import MambaMixer
from vllm.model_executor.layers.mamba.mamba_sg import MambaSGExchange


class MambaMixerSSM(MambaMixer):
    """Run the Mamba recurrence and exchange its ungated output."""

    def __init__(self, *, sg_exchange: MambaSGExchange, **kwargs):
        super().__init__(sg_exchange=sg_exchange, **kwargs)
