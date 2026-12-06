#!/usr/bin/env python3
"""Export plot data from a running or completed SAMoE / No Fault / PEC sequence."""

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path


START = re.compile(r"^\S+ START (proposal|baseline|pec)$")
OUTPUT = re.compile(r"^\[output\] (.+)$")
ITER = re.compile(
    r"\biteration\s+(\d+)/\s*(\d+)\s+\| consumed samples:\s+(\d+)"
    r"\s+\| consumed tokens:\s+(\d+)\s+\| elapsed time per iteration \(ms\): ([\d.]+)"
)
NUMBER = r"([-+\d.Ee]+)"
LOSS = re.compile(r"\| lm loss: " + NUMBER)
LR = re.compile(r"\| learning rate: " + NUMBER)
VALIDATION = re.compile(r"validation loss at iteration (\d+).*?\| lm loss value: " + NUMBER)
RECOVERY_RANK = re.compile(
    r"^(\S+): \[recovery\] total=([\d.]+)ms\s+scan=([\d.]+) ne_fc=([\d.]+)"
    r" expert_load=([\d.]+)\(read=([\d.]+)\+apply=([\d.]+)\)"
    r"\s+lp_sync=([\d.]+) experts=(\d+)/(\d+) missing=(\d+)"
)


def parse_paths(sequence_log):
    paths = {}
    stage = None
    for line in sequence_log.read_text(errors="replace").splitlines():
        if match := START.match(line):
            stage = match[1]
        elif stage and (match := OUTPUT.match(line)):
            paths[stage] = Path(match[1])
    return paths


def parse_faults(path):
    records = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # The writer may still be appending the last line.
    return records


def read_run(method, run):
    steps, validation, recovery = {}, {}, []
    log = run / "log" / "gpt-training.log"
    if not log.exists():
        return [], [], [], []
    faults = parse_faults(run / "faults.jsonl")
    fault_steps = [record["step"] for record in faults]
    with log.open(errors="replace") as stream:
        for line in stream:
            if match := ITER.search(line):
                step, plan, samples, tokens = map(int, match.groups()[:4])
                loss, lr = LOSS.search(line), LR.search(line)
                steps[step] = {
                    "method": method, "step": step, "configured_steps": plan,
                    "consumed_samples": samples, "consumed_tokens": tokens, "elapsed_ms": float(match[5]),
                    "train_lm_loss": float(loss[1]) if loss else None, "lr": float(lr[1]) if lr else None,
                }
            if match := VALIDATION.search(line):
                validation[int(match[1])] = float(match[2])
            if match := RECOVERY_RANK.search(line):
                recovery.append(match.groups())

    elapsed_ms = 0.0
    all_steps = []
    for step, row in sorted(steps.items()):
        elapsed_ms += row["elapsed_ms"]
        row["elapsed_to_step_s"] = round(elapsed_ms / 1000, 4)
        row["injected_fault"] = step in fault_steps
        all_steps.append(row)

    val_rows = []
    points = sorted(validation.items())
    for i, (step, loss) in enumerate(points):
        # Paper Figure 6 uses a five-point moving average. Edge-pad like the
        # original plot helper and retain the unsmoothed series separately.
        window = [points[max(0, min(len(points) - 1, i + off))][1] for off in range(-2, 3)]
        if step in steps:
            val_rows.append({
                "method": method, "step": step, "consumed_tokens": steps[step]["consumed_tokens"],
                "validation_lm_loss": loss, "validation_lm_loss_ma5": sum(window) / 5,
                "elapsed_to_step_s": steps[step]["elapsed_to_step_s"],
            })

    seen = Counter()
    rank_rows = []
    for host, total, scan, ne_fc, load, read, apply, lp_sync, experts, expected, missing in recovery:
        event = seen[host]
        seen[host] += 1
        rank_rows.append({
            "method": method, "host": host, "event_index": event + 1,
            "step": fault_steps[event] if event < len(fault_steps) else None,
            "total_ms": float(total), "scan_ms": float(scan), "nonexpert_restore_ms": float(ne_fc),
            "expert_load_ms": float(load), "expert_read_ms": float(read), "expert_apply_ms": float(apply),
            "lp_sync_ms": float(lp_sync), "experts": int(experts), "expected": int(expected), "missing": int(missing),
        })
    return all_steps, val_rows, [{"method": method, **record} for record in faults], rank_rows


def first_at_target(rows, target):
    return next((row for row in rows if row["validation_lm_loss"] <= target), None)


def compare_at_target(method, rows, reference, target, timing, faults):
    if not rows:
        return {"status": "no_validation_yet"}
    reached = first_at_target(rows, target)
    if reached is None:
        return {"status": "target_not_reached_in_observed_run", "last_validation": rows[-1]}
    base_time, method_time = reference["elapsed_to_step_s"], reached["elapsed_to_step_s"]
    overlap = min(reference["step"], reached["step"])
    method_faults = [row for row in faults if row["method"] == method]
    recovery = sum(row["recover_time_s"] for row in method_faults if row["step"] <= reached["step"])
    prefix_recovery = sum(row["recover_time_s"] for row in method_faults if row["step"] <= overlap)
    baseline_prefix, method_prefix = timing["baseline", overlap], timing[method, overlap]
    return {
        "status": "target_reached",
        "first_at_target": reached,
        "wasted_time_s": round(method_time - base_time, 4),
        "empirical_ettr": round(base_time / method_time, 6),
        "recomputation_steps": 0,  # Both fault paths restore state without replaying optimizer steps.
        "extra_training_steps_at_target": reached["step"] - reference["step"],
        "recovery_call_s": round(recovery, 4),
        "matched_steps_nonrecovery_overhead_s": round(method_prefix - baseline_prefix - prefix_recovery, 4),
        "net_extra_step_nonrecovery_s": round(
            (method_time - method_prefix) - (base_time - baseline_prefix) - (recovery - prefix_recovery), 4
        ),
    }


def comparison(iterations, validation, faults):
    out = {
        "target_definition": "No Fault raw validation LM loss at 10000 optimizer steps",
        "elapsed_definition": "sum of logged Megatron iteration timers through the validated step",
        "resolution": "first logged validation sample at or below target; no extrapolation",
        "write_stall": "not isolated by this run; matched-step overhead residual also contains refresh and timing differences",
    }
    val = {method: [] for method in ("baseline", "proposal", "pec")}
    for row in validation:
        val[row["method"]].append(row)
    target_row = next((row for row in val["baseline"] if row["step"] == 10000), None)
    if target_row is None:
        return out | {"status": "awaiting_no_fault_step_10000"}
    target = target_row["validation_lm_loss"]
    reference = first_at_target(val["baseline"], target)
    timing = {(row["method"], row["step"]): row["elapsed_to_step_s"] for row in iterations}

    def methods_at(reference, target):
        return {
            method: compare_at_target(method, val[method], reference, target, timing, faults)
            for method in ("proposal", "pec")
        }

    methods = methods_at(reference, target)
    samoe = methods["proposal"]
    out.update(
        target_validation_lm_loss=target, no_fault_step_10000=target_row,
        no_fault_first_at_target=reference, method_comparisons=methods,
    )
    # Keep the original SAMoE fields usable by existing readers.
    out.update(samoe)
    if "first_at_target" in samoe:
        out["samoe_first_at_target"] = samoe["first_at_target"]
    elif "last_validation" in samoe:
        out["last_samoe_validation"] = samoe["last_validation"]

    if val["pec"]:
        minimum = min(val["pec"], key=lambda row: row["validation_lm_loss"])
        pec_target = minimum["validation_lm_loss"]
        pec_ref = first_at_target(val["baseline"], pec_target)
        out["pec_minimum_target"] = {
            "target_definition": "lowest observed raw PEC validation LM loss",
            "status": "compared" if pec_ref else "no_fault_did_not_reach_target",
            "preliminary": val["pec"][-1]["step"] < 10000,
            "target": minimum,
            "no_fault_first_at_target": pec_ref,
            "method_comparisons": methods_at(pec_ref, pec_target) if pec_ref else {},
        }
    return out


def write_atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as stream:
        write(stream)
    tmp.replace(path)


def write_csv(path, rows, empty_columns):
    columns = list(dict.fromkeys(key for row in rows for key in row)) or empty_columns

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    write_atomic(path, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_log", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    while True:
        # Read termination before the export so a just-completed baseline
        # cannot cause the follower to stop on a pre-completion snapshot.
        terminated = bool((args.sequence_log.parent / "exit.tsv").exists())
        paths = parse_paths(args.sequence_log)
        steps, losses, faults, rank_recovery = [], [], [], []
        for method, path in paths.items():
            series = read_run(method, path)
            for dest, rows in zip((steps, losses, faults, rank_recovery), series):
                dest.extend(rows)
        for name, rows, empty in (
            ("iterations", steps, ["method", "step", "elapsed_ms", "train_lm_loss"]),
            ("validation_loss", losses, ["method", "step", "validation_lm_loss", "validation_lm_loss_ma5"]),
            ("faults", faults, ["method", "step", "recover_time_s"]),
            ("recovery_by_rank", rank_recovery, ["method", "host", "step", "total_ms"]),
        ):
            write_csv(args.output_dir / (name + ".csv"), rows, empty)
        metrics = comparison(steps, losses, faults)
        write_atomic(args.output_dir / "wasted_time.json", lambda stream: json.dump(metrics, stream, indent=2))
        if terminated or not args.follow:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
