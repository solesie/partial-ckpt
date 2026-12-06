#!/usr/bin/env bash
# Shared implementation for the fixed GPT MoE profiles.
set -euo pipefail

dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$dir/../.." && pwd)
profile=${1:?missing model profile}
shift

case "$profile" in
    gpt-moe-22m)
        hidden=256
        ffn=1024
        heads=4
        kv_heads=4
        expected_params=22381056
        ;;
    mixtral-style-32m)
        hidden=256
        ffn=768
        heads=8
        kv_heads=2
        expected_params=32418048
        ;;
    mixtral-style-63m)
        hidden=384
        ffn=1152
        heads=12
        kv_heads=3
        expected_params=63274368
        ;;
    *) printf 'Unknown model profile: %s\n' "$profile" >&2; exit 2 ;;
esac

mode=--print-config
while (($#)); do
    case "$1" in
        --print-config|--build-model|--train-baseline|--train-proposal-smoke) mode=$1; shift ;;
        --model-family)
            if [[ ${2:-} != gpt ]]; then
                echo "This profile requires --model-family gpt." >&2
                exit 2
            fi
            shift 2
            ;;
        -h|--help)
            printf 'Profile: %s (model family: gpt)\n' "$profile"
            cat <<'HELP'
  --print-config     Show the fixed architecture and expected parameter count (default).
  --build-model      Construct the model on two nodes and verify the full parameter count.
                     Does not run forward, backward, or training.
  --train-baseline   Use the existing GPT trainer without SAMoE. TRAIN_ITERS defaults to 10.
  --train-proposal-smoke
                     Use the disk/file checkpoint path. PROPOSAL_SMOKE_FAULT_ITER is
                     the synthetic recovery interval in steps (default: 0/off).
  --model-family gpt Explicitly select this profile's model family.
HELP
            exit 0
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

# The 22M control keeps standard GPT blocks. The other profiles adapt Mixtral
# blocks without using the released weights. All keep tied GPT-2 embeddings.
layers=4
experts=8
seq=128
param_cap=100000000
((expected_params <= param_cap)) || exit 2

arch_args=(--num-key-value-heads "$kv_heads" --ffn-hidden-size "$ffn" --expert-interval 1 --topk 2)
if [[ "$profile" == gpt-moe-22m ]]; then
    experts=4
    blocks='GELU, LayerNorm, learned positions, tied GPT-2 embeddings'
else
    arch_args+=(
        --disable-moe-top2-2nd-expert-sampling
        --normalization rmsnorm --swiglu --disable-bias-linear
        --use-rotary-position-embeddings --rotary-position-embeddings-theta 1000000
    )
    blocks='SwiGLU, RMSNorm, RoPE, bias-free linear layers, tied GPT-2 embeddings'
fi

printf '[model] family=gpt profile=%s parameters=%s cap=%s\n' "$profile" "$expected_params" "$param_cap"
printf '[model] layers=%s hidden=%s ffn=%s attention_q/kv=%s/%s experts=%s topk=2 seq=%s\n' \
    "$layers" "$hidden" "$ffn" "$heads" "$kv_heads" "$experts" "$seq"
printf '[model] %s\n' "$blocks"
printf '[layout] 2 nodes x 1 GPU, TP=1 PP=1 EP=2 ZeRO=0 BF16, microbatch=1 global_batch=2\n'
if [[ "$mode" == --print-config ]]; then
    exit 0
fi

env_file=${SAMOE_MULTINODE_ENV:-/mnt/filesystem-b6/samoe-multinode.env}
if [[ ! -r "$env_file" ]]; then
    printf 'Missing multinode environment: %s\n' "$env_file" >&2
    exit 2
fi
source "$env_file"
cd "$repo"
export NUM_GPUS=2 NUM_GPUS_PERNODE=1 MP_SIZE=1 PP_SIZE=1 MOE_EXPERT_PARALLEL_SIZE=2
export BATCH_SIZE=1 GLOBAL_BATCH_SIZE=2 TRAIN_PRECISION=bf16 ZERO_STAGE=0
export MOE_TRAIN_CAP_FACTOR=1.0 MOE_EVAL_CAP_FACTOR=1.0 MOE_MIN_CAP=4 MOE_DROP_TOKEN=true
export VOCAB_PATH="$repo/examples_deepspeed/rebase/gpt2-vocab.json"
export MERGE_PATH="$repo/examples_deepspeed/rebase/gpt2-merges.txt"

if [[ "$mode" == --build-model ]]; then
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
    read -r -a launch_args <<< "${DEEPSPEED_LAUNCH_ARGS:?missing multi-node launch arguments}"
    exec "$repo/.venv/bin/deepspeed" "${launch_args[@]}" --master_port "${SAMOE_MASTER_PORT:-29619}" \
        "$dir/check_mixtral_style_model.py" --model-profile "$profile" \
        --expected-parameters "$expected_params" --parameter-limit "$param_cap" \
        --deepspeed --no-pipeline-parallel --bf16 --zero-stage "$ZERO_STAGE" \
        --num-layers "$layers" --hidden-size "$hidden" --num-attention-heads "$heads" \
        --num-experts "$experts" --seq-length "$seq" --max-position-embeddings "$seq" \
        --tensor-model-parallel-size "$MP_SIZE" --pipeline-model-parallel-size "$PP_SIZE" \
        --moe-expert-parallel-size "$MOE_EXPERT_PARALLEL_SIZE" \
        --micro-batch-size "$BATCH_SIZE" --global-batch-size "$GLOBAL_BATCH_SIZE" \
        --moe-train-capacity-factor "$MOE_TRAIN_CAP_FACTOR" --moe-min-capacity "$MOE_MIN_CAP" \
        --vocab-file "$VOCAB_PATH" --merge-file "$MERGE_PATH" "${arch_args[@]}"
fi

# Both training modes reuse the existing GPT launcher.
for prefix in "${DATA_PATH:?missing training data path}" "${VALID_DATA_PATH:?missing validation data path}"; do
    if [[ ! -s "$prefix.bin" || ! -s "$prefix.idx" ]]; then
        printf 'Missing Megatron mmap dataset: %s\n' "$prefix" >&2
        exit 2
    fi
done
export MODEL_SIZE
printf -v MODEL_SIZE '0.%09d' "$expected_params"
export NUM_LAYERS="$layers" HIDDEN_SIZE="$hidden" NUM_ATTN_HEADS="$heads" EP_SIZE="$experts" SEQ_LEN="$seq"
# The legacy launcher fills in ZeRO in the DeepSpeed JSON only. Pass it to
# Megatron too, since proposal and optimizer diagnostics read args.zero_stage.
export EXTRA_MEGATRON_FLAGS="${arch_args[*]} --zero-stage $ZERO_STAGE"
unset EXTRA_DEEPSPEED_OPTIONS
export TRAIN_ITERS=${TRAIN_ITERS:-10}
if [[ ! "$TRAIN_ITERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "TRAIN_ITERS must be a positive integer." >&2
    exit 2
fi
export TRAIN_TOKENS=$((TRAIN_ITERS * GLOBAL_BATCH_SIZE * SEQ_LEN))
export LR_DECAY_TOKENS="$TRAIN_TOKENS" WARMUP_TOKENS=0
export ACTIVATION_CHECKPOINT=false CL_ENABLED=false
export NO_MEGATRON_CKPT=1 NO_TENSORBOARD=1 FINAL_BF16_MODEL_PATH=
export LOG_INTERVAL=1 EVAL_INTERVAL=1000000 EVAL_ITERS=1
export OUTPUT_BASEPATH=${OUTPUT_BASEPATH:-"${SAMOE_CHECKPOINT_ROOT:?missing shared output root}/$profile/${mode#--train-}-$(date -u +%Y%m%dT%H%M%SZ)"}
if [[ "$mode" == --train-proposal-smoke ]]; then
    fault_iter=${PROPOSAL_SMOKE_FAULT_ITER:-0}
    if [[ ! "$fault_iter" =~ ^(0|[1-9][0-9]*)$ ]] ||
        ((fault_iter != 0 && (fault_iter <= 2 || fault_iter >= TRAIN_ITERS))); then
        echo "For recovery, set PROPOSAL_SMOKE_FAULT_ITER after bootstrap step 2 and before the last training step." >&2
        exit 2
    fi
    OUTPUT_BASEPATH=$(realpath -m "$OUTPUT_BASEPATH")
    if [[ "$OUTPUT_BASEPATH" != "${SAMOE_SHARED_ROOT:?missing shared mount}/"* ]]; then
        printf 'The proposal checkpoint directory must be on the shared mount: %s\n' "$OUTPUT_BASEPATH" >&2
        exit 2
    fi
    export PROPOSAL_IO_BACKEND=file
    proposal_args=(
        --proposal-enable --proposal-cp-mode proposal
        --proposal-cp-target disk --proposal-cp-dir "$OUTPUT_BASEPATH/proposal_cp"
        --proposal-topk-ratio 0.04 --proposal-selection-mode hessian
        --proposal-e-hat-proxy-off --proposal-lfcl-plan-policy lossy_log_size
        --proposal-nonexpert-fc-W 1 --proposal-checkpoint-warmup-iters 2
        --proposal-hessian-refresh-every 5 --proposal-fault-interval "$fault_iter"
        --proposal-fault-log "$OUTPUT_BASEPATH/faults.jsonl"
    )
    export EXTRA_MEGATRON_FLAGS="$EXTRA_MEGATRON_FLAGS ${proposal_args[*]}"
    printf '[proposal-smoke] disk/file cutoff=4%% hessian bootstrap=2 refresh=5 fault=%s dir=%s\n' \
        "$fault_iter" "$OUTPUT_BASEPATH/proposal_cp"
fi
exec bash "$dir/ds_pretrain_gpt_125M_MoE64.sh"
