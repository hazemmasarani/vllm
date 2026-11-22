# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.config
import vllm.distributed.parallel_state as state
from vllm.config import ParallelConfig
from vllm.model_executor.layers.mamba.mamba_utils import (
    mamba_split_all_reduce_product,
)


@pytest.mark.parametrize(
    ("sizes", "tp_rank", "expected"),
    [
        (None, 0, (False, None, None, None)),
        ((2, 2), 0, (True, "gate", 0, 2)),
        ((2, 2), 1, (True, "gate", 1, 2)),
        ((2, 2), 2, (True, "ssm", 0, 2)),
        ((2, 2), 3, (True, "ssm", 1, 2)),
        ((1, 4), 1, (True, "ssm", 0, 4)),
        ((4, 1), 4, (True, "ssm", 0, 1)),
        ((4, 2), 5, (True, "ssm", 1, 2)),
        ((2, 4), 5, (True, "ssm", 3, 4)),
    ],
)
def test_logical_split(monkeypatch, sizes, tp_rank, expected):
    monkeypatch.setattr(state, "_MAMBA_SG_TP_SIZES", sizes)
    monkeypatch.setattr(
        state, "_TP", SimpleNamespace(rank_in_group=tp_rank, local_rank=99)
    )
    assert state.get_mamba_sg_tp_info() == expected


def test_lifecycle_and_conflicting_config(monkeypatch):
    config = ParallelConfig(
        tensor_parallel_size=4,
        enable_mamba_sg_tp=True,
        tensor_parallel_size_gate=2,
        tensor_parallel_size_ssm=2,
    )
    monkeypatch.setattr(state, "_MAMBA_SG_TP_SIZES", state._mamba_sg_tp_sizes(config))
    group = SimpleNamespace(
        rank_in_group=2, world_size=4, backend="gloo", destroy=Mock()
    )
    monkeypatch.setattr(state, "_TP", group)
    branch = SimpleNamespace(world_size=2, rank_in_group=0, destroy=Mock())
    monkeypatch.setattr(state, "_MAMBA_BRANCH_TP", branch)
    monkeypatch.setattr(state, "get_world_group", lambda: group)
    monkeypatch.setattr(state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(state, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(state, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=config),
    )
    state.ensure_model_parallel_initialized(4, 1)
    assert state.get_mamba_branch_tp_group() is branch
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=ParallelConfig()),
    )
    with pytest.raises(ValueError, match="Mamba"):
        state.ensure_model_parallel_initialized(4, 1)
    state.destroy_model_parallel()
    assert state._MAMBA_SG_TP_SIZES is None
    assert state._MAMBA_BRANCH_TP is None
    branch.destroy.assert_called_once()
    group.destroy.assert_called_once()
    monkeypatch.setattr(state, "_MAMBA_SG_TP_SIZES", state._mamba_sg_tp_sizes(config))
    monkeypatch.setattr(state, "_TP", group)
    assert state.get_mamba_sg_tp_info().rank == 0


@pytest.mark.parametrize(("gate_tp", "ssm_tp"), [(1, 2), (2, 2), (4, 2), (2, 4)])
def test_signed_product_matches_channels_across_uneven_shards(
    monkeypatch, gate_tp, ssm_tp
):
    gate = torch.tensor([0, -0.0, 2, -3, 4, -2, -5, 0]).unsqueeze(1).repeat(1, 3)
    ssm = torch.tensor([-6, -1, -3, -2, 0, 3, -5, 2]).unsqueeze(1).repeat(1, 3)
    expected = (gate * ssm).to(torch.bfloat16)
    workspace = torch.full((5, 2, 8), torch.nan)
    group = SimpleNamespace(device_group=object())
    monkeypatch.setattr(state, "_TP", group)

    packets = []

    def record(packet, *, group):
        packets.append(packet.clone())

    monkeypatch.setattr(torch.distributed, "all_reduce", record)
    for branch, tp in ((gate, gate_tp), (ssm, ssm_tp)):
        width = branch.size(0) // tp
        for rank, shard in enumerate(branch.chunk(tp)):
            mamba_split_all_reduce_product(shard, workspace, rank * width)

    width = ssm.size(0) // ssm_tp
    for rank, shard in enumerate(ssm.chunk(ssm_tp)):
        ssm_index = gate_tp + rank

        def reduce(packet, *, group, ssm_index=ssm_index):
            for i, other in enumerate(packets):
                if i != ssm_index:
                    packet.add_(other)

        monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
        result = mamba_split_all_reduce_product(
            shard, workspace, rank * width, torch.bfloat16
        )
        reference = expected.narrow(0, rank * width, width)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        assert torch.equal(result.signbit(), reference.signbit())
