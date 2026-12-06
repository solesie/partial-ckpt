#!/usr/bin/env bash
# Four separate H100 hosts, one rank per host. Defaults to a config-only dry run.
set -euo pipefail

dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$dir/../.." && pwd)
phase=smoke
method=proposal
profile=8x125m
microbatch=
global_batch=16
lr_decay_iters=
fault_interval_override=
action=config
while (($#)); do
    case "$1" in
        --phase) phase=${2:?expected smoke, intermediate or final}; shift 2 ;;
        --method) method=${2:?expected baseline, proposal or pec}; shift 2 ;;
        --profile) profile=${2:?expected 8x125m, 191m, 106m, 85m, 63m or 32m}; shift 2 ;;
        --microbatch) microbatch=${2:?expected 1, 2 or 4}; shift 2 ;;
        --global-batch-size) global_batch=${2:?expected the number of sequences per optimizer step}; shift 2 ;;
        --lr-decay-iters) lr_decay_iters=${2:?expected the optimizer step where cosine decay reaches its floor}; shift 2 ;;
        --fault-interval) fault_interval_override=${2:?expected the number of optimizer steps between faults}; shift 2 ;;
        --build-model) action=build; shift ;;
        --run) action=run; shift ;;
        -h|--help)
            echo "Usage: $0 [--profile 8x125m|191m|106m|85m|63m|32m] [--microbatch 1|2|4] [--global-batch-size N] [--lr-decay-iters N] [--fault-interval N] [--phase smoke|intermediate|final] [--method baseline|proposal|pec] [--build-model|--run]"
            echo "Defaults: 8x125m, microbatch=2, global batch=16, cosine endpoint=20000. Live training log: run-logs/mixtral-4x1/current.log"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

layers=4
case "$profile" in
    8x125m) layers=12; hidden=768; ffn=3072; heads=12; kv_heads=12 ;;
    191m) hidden=384; ffn=4608; heads=12; kv_heads=3 ;;
    106m) hidden=384; ffn=2304; heads=12; kv_heads=3 ;;
    85m) hidden=384; ffn=1728; heads=12; kv_heads=3 ;;
    63m) hidden=384; ffn=1152; heads=12; kv_heads=3 ;;
    32m) hidden=256; ffn=768; heads=8; kv_heads=2 ;;
    *) echo "Unknown profile: $profile" >&2; exit 2 ;;
esac
experts=8
topk=2
seq=2048
# Unique tied embedding + all shared blocks + all experts (not their rank replicas).
vocab=50304
attention=$((2 * hidden * hidden + 2 * hidden * (hidden / heads) * kv_heads))
if [[ "$profile" == 8x125m ]]; then
    # Legacy 8x125M script: learned positions, biased linears, LayerNorm and GELU.
    shared_params=$((vocab * hidden + seq * hidden + layers * (attention + 8 * hidden + hidden * experts) + 2 * hidden))
    expert_params=$((layers * experts * (2 * hidden * ffn + ffn + hidden)))
else
    shared_params=$((vocab * hidden + layers * (attention + 2 * hidden + hidden * experts) + hidden))
    expert_params=$((layers * experts * 3 * hidden * ffn))
fi
params=$((shared_params + expert_params))
active_params=$((shared_params + expert_params * topk / experts))
export NUM_GPUS=4 NUM_GPUS_PERNODE=1 MP_SIZE=1 PP_SIZE=1 MOE_EXPERT_PARALLEL_SIZE=4
default_microbatch=2
if [[ "$profile" == 8x125m && "$global_batch" == 32 ]]; then
    default_microbatch=4
fi
microbatch=${microbatch:-$default_microbatch}
case "$microbatch" in
    1|2|4) ;;
    *) echo "Expected a microbatch of 1, 2 or 4." >&2; exit 2 ;;
esac
if [[ ! "$global_batch" =~ ^[1-9][0-9]{0,8}$ ]] || \
    ((global_batch % (microbatch * NUM_GPUS) != 0 || global_batch < 2 * microbatch * NUM_GPUS)); then
    echo "Global batch must be a positive multiple of microbatch times four GPUs, with at least two microbatches per step." >&2
    exit 2
fi
export BATCH_SIZE="$microbatch" GLOBAL_BATCH_SIZE="$global_batch" TRAIN_PRECISION=bf16 ZERO_STAGE=0
accumulation=$((GLOBAL_BATCH_SIZE / (BATCH_SIZE * NUM_GPUS)))
export TRAIN_ITERS=10000 LR=4.5e-4 MIN_LR=4.5e-6
tokens_per_iter=$((GLOBAL_BATCH_SIZE * seq))
export TRAIN_TOKENS=$((TRAIN_ITERS * tokens_per_iter))
default_lr_decay_iters=$TRAIN_ITERS
case "$profile:$GLOBAL_BATCH_SIZE" in
    8x125m:16) default_lr_decay_iters=20000 ;;
    8x125m:32) default_lr_decay_iters=12000 ;; # Preserve the measured batch-32 variant.
esac
lr_decay_iters=${lr_decay_iters:-$default_lr_decay_iters}

# The production fault gate waits for LR warmup. Only the plumbing smoke shortens
# LR warmup to exercise real checkpoint/recovery within ten optimizer steps.
case "$phase" in
    smoke) warmup=2; stop=10; fault=7; refresh=5; eval_every=1000000; eval_iters=1 ;;
    intermediate) warmup=80; stop=100; fault=81; refresh=100; eval_every=100; eval_iters=10 ;;
    final) warmup=80; stop=0; fault=500; refresh=100; eval_every=100; eval_iters=10 ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac
case "$method" in
    baseline) fault=0; refresh=0 ;;
    pec) refresh=0 ;;
    proposal) ;;
    *) echo "Unknown method: $method" >&2; exit 2 ;;
esac
if [[ -n "$fault_interval_override" ]]; then
    if [[ ! "$fault_interval_override" =~ ^[1-9][0-9]{0,8}$ || "$method" == baseline ]]; then
        echo "Use a positive fault interval with proposal or PEC only." >&2
        exit 2
    fi
    last_step=$((stop == 0 ? TRAIN_ITERS : stop))
    first_fault=$(((warmup / fault_interval_override + 1) * fault_interval_override))
    if ((first_fault >= last_step)); then
        echo "The interval must allow a fault after warmup and a subsequent recovery step before exit." >&2
        exit 2
    fi
    fault="$fault_interval_override"
fi
if [[ ! "$lr_decay_iters" =~ ^[1-9][0-9]{0,8}$ ]] || ((lr_decay_iters <= warmup)); then
    echo "The cosine endpoint must be a positive step after warmup ($warmup)." >&2
    exit 2
fi
export LR_DECAY_TOKENS=$((lr_decay_iters * tokens_per_iter))
export WARMUP_TOKENS=$((warmup * tokens_per_iter))
arch_args=(
    --num-key-value-heads "$kv_heads" --ffn-hidden-size "$ffn" --expert-interval 1 --topk "$topk" --zero-stage "$ZERO_STAGE"
)
if [[ "$profile" != 8x125m ]]; then
    arch_args+=(
        --disable-moe-top2-2nd-expert-sampling --normalization rmsnorm --swiglu --disable-bias-linear
        --use-rotary-position-embeddings --rotary-position-embeddings-theta 1000000
        --attention-dropout 0 --hidden-dropout 0
    )
fi

printf '[model] Mixtral-style %s parameters=%s layers=%s hidden=%s ffn=%s q/kv=%s/%s experts=%s topk=%s seq=%s\n' \
    "$profile" "$params" "$layers" "$hidden" "$ffn" "$heads" "$kv_heads" "$experts" "$topk" "$seq"
printf '[parameters] shared=%s experts=%s active_per_token=%s\n' "$shared_params" "$expert_params" "$active_params"
printf '[layout] 4x1 H100 TP=1 PP=1 EP=4 BF16 ZeRO=0 microbatch=%s global_batch=%s accumulation=%s\n' \
    "$BATCH_SIZE" "$GLOBAL_BATCH_SIZE" "$accumulation"
printf '[run] phase=%s method=%s train_iters=%s exit_interval=%s train_tokens=%s warmup_iters=%s lr=%s min_lr=%s fault_interval=%s refresh_interval=%s\n' \
    "$phase" "$method" "$TRAIN_ITERS" "$stop" "$TRAIN_TOKENS" "$warmup" "$LR" "$MIN_LR" "$fault" "$refresh"
printf '[schedule] cosine_endpoint_iter=%s decay_tokens=%s warmup_tokens=%s\n' "$lr_decay_iters" "$LR_DECAY_TOKENS" "$WARMUP_TOKENS"
if [[ "$method" == pec ]]; then
    printf '[pec] policy=expert_rr_pp_back_locked budget_pct=4.0 nonexpert_interval=1 checkpoint=disk/file hessian_refresh=off\n'
fi
[[ "$action" != config ]] || exit 0

shared=/mnt/filesystem-b6
hostfile=${SAMOE_HOSTFILE:-"$shared/hostfile"}
port=${SAMOE_MASTER_PORT:-29642}
master=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$hostfile")
if ! awk 'NF && $1 !~ /^#/ {if ($2!="slots=1" || seen[$1]++) exit 1; n++} END {if(n!=4) exit 1}' "$hostfile"; then
    echo "Expected four distinct hosts with slots=1 in $hostfile" >&2
    exit 2
fi
# DeepSpeed checks only the first host before launching all four workers.
declare -A seen_hosts=()
while read -r host; do
    if ! remote_name=$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ConnectionAttempts=1 -- "$host" hostname); then
        echo "Cannot start a 4x1 run: $host is not reachable over non-interactive SSH." >&2
        exit 2
    fi
    if [[ -z "$remote_name" || -v 'seen_hosts[$remote_name]' ]]; then
        echo "Expected a distinct hostname for each slot, got '$remote_name' at $host." >&2
        exit 2
    fi
    seen_hosts["$remote_name"]=1
done < <(awk 'NF && $1 !~ /^#/ {print $1}' "$hostfile")

python="$repo/.venv/bin/python"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export PATH="$repo/.venv/bin:$CUDA_HOME/bin:$PATH"
export VOCAB_PATH="$repo/examples_deepspeed/rebase/gpt2-vocab.json"
export MERGE_PATH="$repo/examples_deepspeed/rebase/gpt2-merges.txt"
data_root="$shared/data/slimpajama_6b"
export DATA_PATH="${DATA_PATH:-$data_root/slimpajama_6b_train_text_document}"
export VALID_DATA_PATH="${VALID_DATA_PATH:-$data_root/slimpajama_6b_valid_text_document}"
if [[ "$action" == run ]]; then
    if ! command -v python3-config >/dev/null; then
        echo "python3-config is required by the dataset index builder (Ubuntu: python3-dev)" >&2
        exit 2
    fi
    for prefix in "$DATA_PATH" "$VALID_DATA_PATH"; do
        if [[ ! -s "$prefix.bin" || ! -s "$prefix.idx" ]]; then
            echo "Missing Megatron mmap dataset: $prefix" >&2
            exit 2
        fi
    done
fi

cd "$repo"
run_root="$shared/checkpoints/mixtral-4x1"
mkdir -p "$run_root"
run_tag=${phase}-${method}
[[ -z "$fault_interval_override" ]] || run_tag="$run_tag-fi$fault"
[[ "$action" != build ]] || run_tag=build
run_dir=$(mktemp -d "$run_root/${profile}-mb${BATCH_SIZE}-gb${GLOBAL_BATCH_SIZE}-${run_tag}.$(date -u +%Y%m%dT%H%M%SZ).XXXXXXXX")
printf '[output] %s\n' "$run_dir"
launch_args=(--hostfile "$hostfile" --num_nodes 4 --num_gpus 1 --master_addr "$master" --master_port "$port")
export DS_ENV_FILE="$run_dir/deepspeed.env"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=eth0 NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4 GLOO_SOCKET_IFNAME=eth0
export PROPOSAL_IO_BACKEND=file PROPOSAL_FDP_SQPOLL=0 PROPOSAL_FDP_PERF_DIAG=0
export PROPOSAL_IO_BACKLOG_TRACE_DIR= PROPOSAL_APPROX_PROBE_TELEMETRY_LOG=
export MEGATRON_FUSED_KERNEL_ARCH_LIST=sm_90
export TORCH_EXTENSIONS_DIR="/tmp/samoe-4x1-$(id -u)-cu128-sm90"
export PDSH_RCMD_TYPE=ssh
for name in PATH CUDA_HOME OMP_NUM_THREADS MKL_NUM_THREADS MAX_JOBS NCCL_IB_DISABLE \
    NCCL_SOCKET_IFNAME NCCL_SOCKET_NTHREADS NCCL_NSOCKS_PERTHREAD GLOO_SOCKET_IFNAME \
    MEGATRON_FUSED_KERNEL_ARCH_LIST TORCH_EXTENSIONS_DIR PROPOSAL_IO_BACKEND \
    PROPOSAL_FDP_SQPOLL PROPOSAL_FDP_PERF_DIAG PROPOSAL_IO_BACKLOG_TRACE_DIR \
    PROPOSAL_APPROX_PROBE_TELEMETRY_LOG; do
    printf '%s=%s\n' "$name" "${!name}"
done > "$DS_ENV_FILE"

if [[ "$action" == build ]]; then
    deepspeed "${launch_args[@]}" "$dir/check_mixtral_style_model.py" \
        --model-profile "mixtral-style-$profile" --expected-nodes "$NUM_GPUS" \
        --expected-parameters "$params" --parameter-limit "$params" \
        --deepspeed --no-pipeline-parallel --bf16 \
        --num-layers "$layers" --hidden-size "$hidden" --num-attention-heads "$heads" \
        --num-experts "$experts" --seq-length "$seq" --max-position-embeddings "$seq" \
        --tensor-model-parallel-size "$MP_SIZE" --pipeline-model-parallel-size "$PP_SIZE" \
        --moe-expert-parallel-size "$MOE_EXPERT_PARALLEL_SIZE" \
        --micro-batch-size "$BATCH_SIZE" --global-batch-size "$GLOBAL_BATCH_SIZE" \
        --vocab-file "$VOCAB_PATH" --merge-file "$MERGE_PATH" "${arch_args[@]}" \
        > "$run_dir/model-audit.log" 2>&1
    awk '/MODEL_AUDIT /{print; found=1} END{exit !found}' "$run_dir/model-audit.log"
    exit 0
fi

printf -v MODEL_SIZE '0.%09d' "$params"
export MODEL_SIZE NUM_LAYERS="$layers" HIDDEN_SIZE="$hidden" NUM_ATTN_HEADS="$heads" EP_SIZE="$experts" SEQ_LEN="$seq"
export MOE_TRAIN_CAP_FACTOR=1.0 MOE_EVAL_CAP_FACTOR=1.0 MOE_MIN_CAP=4 MOE_DROP_TOKEN=true
export ACTIVATION_CHECKPOINT=false CL_ENABLED=false MLC=0.01 INIT_STD=0.014 PRESCALE_GRAD=true
export NO_MEGATRON_CKPT=1 NO_TENSORBOARD=1 FINAL_BF16_MODEL_PATH=
export OUTPUT_BASEPATH="$run_dir" DATA_CACHE_PATH="$run_root/data-cache"
export LOG_INTERVAL=1 EVAL_INTERVAL="$eval_every" EVAL_ITERS="$eval_iters"
export DEEPSPEED_LAUNCH_ARGS="${launch_args[*]}"
unset EXTRA_DEEPSPEED_OPTIONS

flags=("${arch_args[@]}" --lr-decay-iters "$lr_decay_iters")
((stop == 0)) || flags+=(--exit-interval "$stop")
if [[ "$method" == proposal ]]; then
    flags+=(
        --proposal-enable --proposal-cp-mode proposal
        --proposal-cp-target disk --proposal-cp-dir "$run_dir/proposal_cp"
        --proposal-topk-ratio 0.04 --proposal-selection-mode hessian --proposal-e-hat-proxy-off
        --proposal-lfcl-plan-policy lossy_log_size --proposal-lfcl-fraction-pct 1
        --proposal-age-force-period 128 --proposal-nonexpert-fc-W 1
        --proposal-hessian-refresh-every "$refresh"
        --proposal-fault-interval "$fault" --proposal-fault-log "$run_dir/faults.jsonl"
    )
elif [[ "$method" == pec ]]; then
    # Match the existing 8x125M PEC comparator's cumulative whole-expert quota,
    # but use the same 4x1 filesystem path and failure cadence as SAMoE.
    flags+=(
        --proposal-enable --proposal-cp-mode sequential
        --proposal-cp-target disk --proposal-cp-dir "$run_dir/proposal_cp"
        --proposal-moc-sequential-policy expert_rr_pp_back_locked
        --proposal-lfcl-plan-policy round_robin --proposal-lfcl-interval-iters 1
        --proposal-lfcl-fraction-pct 4.0 --proposal-nonexpert-fc-W 1
        --proposal-hessian-refresh-every 0
        --proposal-fault-interval "$fault" --proposal-fault-log "$run_dir/faults.jsonl"
    )
fi
export EXTRA_MEGATRON_FLAGS="${flags[*]}"
export SAMOE_TRAIN_LOG_FILE="$run_dir/log/gpt-training.log"
watch_dir="$repo/run-logs/mixtral-4x1"
mkdir -p "$run_dir/log" "$watch_dir"
touch "$SAMOE_TRAIN_LOG_FILE"
if [[ -e "$watch_dir/current.log" && ! -L "$watch_dir/current.log" ]]; then
    echo "Expected a symlink at $watch_dir/current.log; not overwriting the existing file." >&2
    exit 2
fi
ln -sT "$SAMOE_TRAIN_LOG_FILE" "$watch_dir/${run_dir##*/}.log"
ln -sfnT "$SAMOE_TRAIN_LOG_FILE" "$watch_dir/current.log"
printf '[watch] tail -n 40 -F %q\n' "$watch_dir/current.log"
finished=0
cleanup() {
    if ((finished == 0)) || [[ "$phase" != final ]]; then
        "$python" -c 'from pathlib import Path; import shutil, sys; p = Path(sys.argv[1]) / "proposal_cp"; p.exists() and shutil.rmtree(p)' "$run_dir"
    fi
}
trap cleanup EXIT
bash -e "$dir/ds_pretrain_gpt_125M_MoE64.sh" > "$run_dir/launch.log" 2>&1
expected_end=$((stop == 0 ? TRAIN_ITERS : stop))
"$python" "$dir/summarize_mixtral_4x1.py" "$run_dir" --expected-end "$expected_end" \
    --warmup "$warmup" --refresh "$refresh" --fault "$fault" \
    --microbatch "$BATCH_SIZE" --global-batch-size "$GLOBAL_BATCH_SIZE" \
    --lr-decay-iters "$lr_decay_iters" | tee "$run_dir/summary.json"
finished=1
