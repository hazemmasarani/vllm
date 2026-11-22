# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import ParallelConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_defaults():
    assert not ParallelConfig().enable_mamba_sg_tp


@pytest.mark.parametrize(
    ("tp", "gate", "ssm"),
    [(3, 1, 2), (4, 2, 2), (6, 4, 2), (6, 2, 4), (5, 3, 2), (2, 1, 1), (1, 1, 0)],
)
def test_valid_split(monkeypatch, tp, gate, ssm):
    monkeypatch.setattr(current_platform, "device_count", lambda: tp)
    config = ParallelConfig(
        tensor_parallel_size=tp,
        enable_mamba_sg_tp=True,
        tensor_parallel_size_gate=gate,
        tensor_parallel_size_ssm=ssm,
    )
    assert (config.tensor_parallel_size_gate, config.tensor_parallel_size_ssm) == (
        gate,
        ssm,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_mamba_sg_tp": True},
        {"enable_mamba_sg_tp": True, "tensor_parallel_size_gate": 1},
        {"tensor_parallel_size_gate": 1},
        {"tensor_parallel_size_ssm": 1},
        *[
            {
                "enable_mamba_sg_tp": True,
                "tensor_parallel_size": 4,
                "tensor_parallel_size_gate": gate,
                "tensor_parallel_size_ssm": ssm,
            }
            for gate, ssm in [(0, 4), (-2, 6), (5, -1), (4, 0), (2, 3), (1, 1)]
        ],
    ],
)
def test_invalid_split(kwargs):
    with pytest.raises(ValueError):
        ParallelConfig(**kwargs)


def test_cli_arguments():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--tensor-parallel-size",
            "4",
            "--enable-mamba-sg-tp",
            "--tensor-parallel-size-gate",
            "2",
            "--tensor-parallel-size-ssm",
            "2",
        ]
    )
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.enable_mamba_sg_tp
    assert (
        engine_args.tensor_parallel_size,
        engine_args.tensor_parallel_size_gate,
        engine_args.tensor_parallel_size_ssm,
    ) == (4, 2, 2)
