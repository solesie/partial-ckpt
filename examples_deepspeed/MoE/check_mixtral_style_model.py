"""Build a one-rank-per-host GPT MoE model and count unique parameters."""

import argparse
import json
import socket
import sys

import torch
import torch.distributed as dist
from deepspeed.moe.utils import is_moe_param
from megatron.arguments import parse_args, validate_args
from megatron.global_vars import set_global_variables
from megatron.initialize import _initialize_distributed, _set_random_seed
from megatron.training import get_model
from pretrain_gpt import model_provider


def parameter_count(parameter):
    # Same convention as megatron.training.get_model for ZeRO-backed parameters.
    return parameter.ds_numel if hasattr(parameter, "ds_id") else parameter.nelement()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-profile", required=True)
    parser.add_argument("--expected-nodes", type=int, default=2)
    parser.add_argument("--expected-parameters", required=True, type=int)
    parser.add_argument("--parameter-limit", required=True, type=int)
    options, megatron_argv = parser.parse_known_args()
    sys.argv[1:] = megatron_argv
    args = parse_args()
    validate_args(args, {"tokenizer_type": "GPT2BPETokenizer"})
    topology = (
        args.world_size,
        args.tensor_model_parallel_size,
        args.pipeline_model_parallel_size,
        args.moe_expert_parallel_size,
        args.zero_stage,
    )
    nodes = options.expected_nodes
    if topology != (nodes, 1, 1, nodes, 0):
        raise ValueError(f"Expected {nodes} ranks with TP=1, PP=1, EP={nodes}, ZeRO=0, got {topology}")

    args.deepspeed_config_dict = {
        "train_batch_size": args.global_batch_size,
        "train_micro_batch_size_per_gpu": args.micro_batch_size,
        "gradient_accumulation_steps": args.global_batch_size // (args.micro_batch_size * nodes),
        "zero_optimization": {"stage": 0},
        "bf16": {"enabled": True},
    }
    set_global_variables(args)
    _initialize_distributed()
    try:
        _set_random_seed(args.seed, args.data_parallel_random_init)
        (model,) = get_model(model_provider, wrap_with_ddp=False)
        shared = 0
        local_expert = 0
        for parameter in model.parameters():
            if is_moe_param(parameter):
                local_expert += parameter_count(parameter)
            else:
                shared += parameter_count(parameter)

        rank_records = [None] * dist.get_world_size()
        dist.all_gather_object(rank_records, (socket.gethostname(), shared, local_expert))
        if len({record[0] for record in rank_records}) != nodes:
            raise RuntimeError(f"Expected one rank per node: {rank_records}")
        if not local_expert or any(record[1:] != (shared, local_expert) for record in rank_records):
            raise RuntimeError(f"Unexpected replicated or expert shard counts: {rank_records}")
        all_expert = sum(record[2] for record in rank_records)
        total = shared + all_expert
        if total > options.parameter_limit or total != options.expected_parameters:
            raise RuntimeError(
                f"Model has {total:,} parameters, expected {options.expected_parameters:,} "
                f"and must not exceed {options.parameter_limit:,}"
            )
        if dist.get_rank() == 0:
            result = {
                "model_family": "gpt",
                "profile": options.model_profile,
                "total_parameters": total,
                "shared_parameters": shared,
                "expert_parameters": all_expert,
                "active_parameters": shared + all_expert * args.topk // args.num_experts[0],
                "ranks": rank_records,
                "training_steps": 0,
            }
            print("MODEL_AUDIT " + json.dumps(result), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
