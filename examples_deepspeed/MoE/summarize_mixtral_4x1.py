"""Verify a 10K-configured Mixtral run and separate training, refresh and recovery timing."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path


ITERATION = re.compile(
    r"\biteration\s+(\d+)/\s*(\d+)\s+\| consumed samples:\s+(\d+)"
    r"\s+\| consumed tokens:\s+(\d+)\s+\| elapsed time per iteration \(ms\): ([\d.]+)"
)
LOSS = re.compile(r"\| lm loss: ([\d.Ee+\-]+)")
VALIDATION = re.compile(r"validation loss at iteration (\d+).*?\| lm loss value: ([\d.Ee+\-]+)")
MICROBATCH = re.compile(r"\bmicro_batch_size\s+\.+\s+(\d+)")
ACCUMULATION = re.compile(r"setting number of micro-batches to constant (\d+)")
DECAY_TOKENS = re.compile(r"\blr_decay_tokens\s+\.+\s+(\d+)")
WARMUP_TOKENS = re.compile(r"\blr_warmup_tokens\s+\.+\s+(\d+)")


def describe(steps, timings, tokens_per_iteration):
    values = sorted(timings[step] for step in steps)
    if not values:
        return None
    median_ms = statistics.median(values)
    return {
        "count": len(values),
        "median_ms": median_ms,
        "median_at_most_1s": median_ms <= 1000,
        "tokens_per_sec_at_median": round(1000 * tokens_per_iteration / median_ms, 1),
        "p95_ms": values[math.ceil(0.95 * len(values)) - 1],
        "max_ms": values[-1],
        "steps_over_1s": {step: timings[step] for step in steps if timings[step] > 1000},
        "steps_at_or_above_2s": [step for step in steps if timings[step] >= 2000],
    }


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def summarize(
    run, expected_end, warmup, refresh, fault_interval, microbatch=None, global_batch_size=16, lr_decay_iters=None
):
    (log,) = sorted((run / "log").glob("gpt-*.log"))
    tokens_per_iteration = global_batch_size * 2048
    timings, losses, validation = {}, {}, {}
    seen_microbatches, seen_accumulations = set(), set()
    seen_decay_tokens, seen_warmup_tokens = set(), set()
    with log.open() as stream:
        for line in stream:
            if match := MICROBATCH.search(line):
                seen_microbatches.add(int(match[1]))
            if match := ACCUMULATION.search(line):
                seen_accumulations.add(int(match[1]))
            if match := DECAY_TOKENS.search(line):
                seen_decay_tokens.add(int(match[1]))
            if match := WARMUP_TOKENS.search(line):
                seen_warmup_tokens.add(int(match[1]))
            if match := ITERATION.search(line):
                step, plan, samples, tokens = map(int, match.groups()[:4])
                if (
                    plan != 10000
                    or samples != step * global_batch_size
                    or tokens != step * tokens_per_iteration
                    or step in timings
                ):
                    raise ValueError(f"Unexpected run configuration at step {step}: {line}")
                timings[step] = float(match[5])
                if loss := LOSS.search(line):
                    losses[step] = float(loss[1])
            if match := VALIDATION.search(line):
                validation[int(match[1])] = float(match[2])
    if list(timings) != list(range(1, expected_end + 1)) or timings.keys() != losses.keys():
        raise ValueError(f"Expected {expected_end} contiguous optimizer steps with finite LM loss")
    if not all(map(math.isfinite, losses.values())):
        raise ValueError("Non-finite LM loss")
    if lr_decay_iters is not None and (
        seen_decay_tokens != {lr_decay_iters * tokens_per_iteration}
        or seen_warmup_tokens != {warmup * tokens_per_iteration}
    ):
        raise ValueError(f"Unexpected LR schedule tokens: decay={seen_decay_tokens} warmup={seen_warmup_tokens}")
    if microbatch is not None:
        accumulation, remainder = divmod(global_batch_size, 4 * microbatch)
        if remainder or accumulation < 2:
            raise ValueError(f"Global batch {global_batch_size} does not give at least two whole microbatches")
        if seen_microbatches != {microbatch} or seen_accumulations != {accumulation}:
            raise ValueError(
                f"Expected microbatch {microbatch} and accumulation {accumulation}, "
                f"got {seen_microbatches} and {seen_accumulations}"
            )

    fault_steps = [i for i in timings if fault_interval and warmup < i < 10000 and i % fault_interval == 0]
    faults = read_jsonl(run / "faults.jsonl")
    if [row["step"] for row in faults] != fault_steps:
        raise ValueError(f"Expected recovery records at steps {fault_steps}, got {faults}")
    for row in faults:
        if (
            row["expert_missing_count"] != 0
            or row["nonexpert_fc_iter"] != row["step"]
            or not math.isfinite(row["post_fault_loss"])
        ):
            raise ValueError(f"Incomplete recovery at step {row['step']}: {row}")

    refresh_steps = sorted({row["iter"] for row in read_jsonl(run / "h_diag_records.jsonl")})
    expected_refresh = [i for i in timings if refresh and (i == warmup or i > warmup and i % refresh == 0)]
    if refresh_steps != expected_refresh:
        raise ValueError(f"Expected refresh steps {expected_refresh}, got {refresh_steps}")
    bootstrap = [warmup] if refresh and warmup in timings else []
    refresh_only = [i for i in refresh_steps if i not in bootstrap and i not in fault_steps]
    eval_carryover = [i + 1 for i in validation if i + 1 in timings]
    special = {1, *bootstrap, *refresh_only, *fault_steps, *eval_carryover}
    regular = [i for i in timings if i > warmup and i not in special]
    post_warmup = [i for i in timings if i > warmup and i not in eval_carryover]
    return {
        "configured_steps": 10000,
        "completed_steps": expected_end,
        "fault_interval": fault_interval,
        "global_batch_size": global_batch_size,
        "tokens_per_iteration": tokens_per_iteration,
        "lr_decay_tokens": next(iter(seen_decay_tokens)) if len(seen_decay_tokens) == 1 else None,
        "lr_warmup_tokens": next(iter(seen_warmup_tokens)) if len(seen_warmup_tokens) == 1 else None,
        "microbatch": next(iter(seen_microbatches)) if len(seen_microbatches) == 1 else None,
        "gradient_accumulation": next(iter(seen_accumulations)) if len(seen_accumulations) == 1 else None,
        "first_step_ms": timings[1],
        "checkpoint_bootstrap_ms": {step: timings[step] for step in bootstrap},
        "regular_steps": describe(regular, timings, tokens_per_iteration),
        "post_warmup_excluding_injected_faults": describe(
            [i for i in post_warmup if i not in fault_steps], timings, tokens_per_iteration
        ),
        "all_post_warmup_steps_including_refresh_and_fault": describe(post_warmup, timings, tokens_per_iteration),
        "refresh_step_ms": {step: timings[step] for step in refresh_only},
        "fault_step_ms": {step: timings[step] for step in fault_steps},
        "faults": faults,
        "validation_lm_loss": validation,
        "last_train_lm_loss": losses[expected_end],
        "log": str(log),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--expected-end", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--refresh", type=int, required=True)
    parser.add_argument("--fault", type=int, required=True)
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4))
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--lr-decay-iters", type=int)
    args = parser.parse_args()
    result = summarize(
        args.run, args.expected_end, args.warmup, args.refresh, args.fault, args.microbatch, args.global_batch_size,
        args.lr_decay_iters,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
