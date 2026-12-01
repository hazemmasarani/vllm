# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import JambaConfig, JambaForCausalLM, MambaConfig, MambaForCausalLM

from vllm import SamplingParams
from vllm.config import ParallelConfig
from vllm.distributed import parallel_state
from vllm.model_executor.layers.mamba.mamba_sg import MambaSGExchange
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import MambaSpec

from ....utils import multi_gpu_test


@pytest.mark.parametrize(("tp_size", "gate_size"), [(8, 2), (3, 1), (3, 2)])
def test_mamba_sg_rotation_keeps_shards_aligned(monkeypatch, tp_size, gate_size):
    from vllm import config

    parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        enable_sg_parallel=True,
        sg_rotate_roles=True,
        tensor_parallel_gate_size=gate_size,
        tensor_parallel_ssm_size=tp_size - gate_size,
        distributed_executor_backend="mp",
    )
    monkeypatch.setattr(
        config,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=parallel_config),
    )
    tp_group = SimpleNamespace(world_size=tp_size, rank_in_group=0, device_group=None)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(parallel_state, "_MAMBA_BRANCH_GROUPS", [tp_group] * tp_size)

    ssm_counts = [0] * tp_size
    for layer in range(tp_size):
        exchanges = []
        for rank in range(tp_size):
            tp_group.rank_in_group = rank
            exchanges.append(MambaSGExchange.for_mixer(parallel_config, 12, layer))
        for rank, exchange in enumerate(exchanges):
            ssm_counts[rank] += not exchange.is_gate
            width = 12 // exchange.tp_size
            channels = torch.arange(
                exchange.tp_rank * width, (exchange.tp_rank + 1) * width
            )
            packed = channels.roll(exchange.peer_order_shift)
            for peer_rank, chunk in enumerate(packed.split(exchange.split_sizes)):
                peer = exchanges[peer_rank]
                assert chunk.numel() == peer.split_sizes[rank]
                if exchange.is_gate == peer.is_gate:
                    assert chunk.numel() == 0
                else:
                    peer_width = 12 // peer.tp_size
                    lo = max(exchange.tp_rank * width, peer.tp_rank * peer_width)
                    hi = min(
                        (exchange.tp_rank + 1) * width, (peer.tp_rank + 1) * peer_width
                    )
                    assert chunk.tolist() == list(range(lo, hi))
    assert ssm_counts == [tp_size - gate_size] * tp_size
    if tp_size == 8:
        assert "".join("G" if x.is_gate else "S" for x in exchanges) == "GSSSSSSG"


class MambaCacheLayout:
    def ssm_layer_indices(self):
        return [
            int(name.split(".layers.")[1].split(".")[0])
            for name, spec in self.get_kv_cache_spec().items()
            if isinstance(spec, MambaSpec)
        ]


def assert_matching_logits(baseline, split, vocab_size):
    for reference, result in zip(baseline, split, strict=True):
        reference, result = reference.outputs[0], result.outputs[0]
        assert reference.token_ids == result.token_ids
        for expected, actual in zip(reference.logprobs, result.logprobs, strict=True):
            delta = torch.tensor(
                [
                    actual[token].logprob - expected[token].logprob
                    for token in range(vocab_size)
                ]
            )
            assert delta.square().mean().sqrt().item() < 1e-4


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@multi_gpu_test(num_gpus=2)
def test_mamba_ssm_gate_logits_match_tensor_parallel(vllm_runner, tmp_path):
    """Compare full-vocabulary logits through prefill and cached decoding."""
    vocab_size = 128
    config = MambaConfig(
        vocab_size=vocab_size,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=2,
        use_bias=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        MambaForCausalLM(config).save_pretrained(tmp_path)

    prompts = [
        {"prompt_token_ids": [1, 23, 41]},
        {"prompt_token_ids": [1, 37] * 24},
    ]
    sampling_params = SamplingParams(
        temperature=0.0,
        logprobs=-1,
        max_tokens=4,
        ignore_eos=True,
        detokenize=False,
    )

    def generate(**kwargs):
        with vllm_runner(
            str(tmp_path),
            skip_tokenizer_init=True,
            logprobs_mode="raw_logits",
            max_logprobs=-1,
            dtype="float32",
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_model_len=64,
            max_num_batched_tokens=32,
            max_num_seqs=2,
            gpu_memory_utilization=0.2,
            **kwargs,
        ) as runner:
            return runner.llm.generate(prompts, sampling_params, use_tqdm=False)

    baseline = generate()
    split_config = dict(
        enable_sg_parallel=True,
        tensor_parallel_gate_size=1,
        tensor_parallel_ssm_size=1,
    )
    fixed = generate(**split_config)
    rotated = generate(**split_config, sg_rotate_roles=True)
    assert_matching_logits(baseline, fixed, vocab_size)
    assert_matching_logits(baseline, rotated, vocab_size)
    assert_matching_logits(fixed, rotated, vocab_size)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@multi_gpu_test(num_gpus=4)
def test_jamba_ssm_gate_logits_match_tensor_parallel(
    vllm_runner, tmp_path, monkeypatch
):
    """Check the split when gate ranks also run attention and routed experts."""
    from vllm.model_executor.layers.fused_moe.fused_moe import get_config_file_name

    config = JambaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_offset=1,
        attn_layer_period=2,
        num_experts=4,
        num_experts_per_tok=2,
        expert_layer_offset=0,
        expert_layer_period=1,
        mamba_d_state=8,
        mamba_dt_rank=8,
        mamba_proj_bias=True,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        JambaForCausalLM(config).save_pretrained(tmp_path)

    # The default MoE tile can exceed Ampere shared memory in FP32.
    config_name = get_config_file_name(
        config.num_experts, config.intermediate_size // 4, "float32"
    )
    (tmp_path / config_name).write_text(
        json.dumps(
            {
                "1": {
                    "BLOCK_SIZE_M": 16,
                    "BLOCK_SIZE_N": 32,
                    "BLOCK_SIZE_K": 32,
                    "GROUP_SIZE_M": 1,
                    "SPLIT_K": 1,
                    "num_warps": 4,
                    "num_stages": 2,
                },
            }
        )
    )
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))

    # The long request is still prefilling when the short one starts decoding.
    prompts = [
        {"prompt_token_ids": [1, 23, 41]},
        {"prompt_token_ids": [1, 37] * 24},
    ]
    params = SamplingParams(
        temperature=0.0,
        logprobs=-1,
        max_tokens=4,
        ignore_eos=True,
        detokenize=False,
    )

    def generate(**kwargs):
        with vllm_runner(
            str(tmp_path),
            skip_tokenizer_init=True,
            logprobs_mode="raw_logits",
            max_logprobs=-1,
            dtype="float32",
            tensor_parallel_size=4,
            distributed_executor_backend="mp",
            enforce_eager=True,
            async_scheduling=False,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_model_len=64,
            max_num_batched_tokens=32,
            max_num_seqs=2,
            gpu_memory_utilization=0.2,
            worker_extension_cls=f"{__name__}.MambaCacheLayout",
            **kwargs,
        ) as runner:
            if kwargs.get("sg_rotate_roles"):
                assert runner.llm.collective_rpc("ssm_layer_indices") == [
                    [2],
                    [],
                    [0],
                    [0, 2],
                ]
            return runner.llm.generate(prompts, params, use_tqdm=False)

    baseline = generate()
    split_config = dict(
        enable_sg_parallel=True,
        tensor_parallel_gate_size=2,
        tensor_parallel_ssm_size=2,
    )
    fixed = generate(**split_config)
    rotated = generate(**split_config, sg_rotate_roles=True)
    assert_matching_logits(baseline, fixed, config.vocab_size)
    assert_matching_logits(baseline, rotated, config.vocab_size)
    assert_matching_logits(fixed, rotated, config.vocab_size)
