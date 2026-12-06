#!/usr/bin/env python3
"""Render validation curves for a completed fault-interval experiment."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, FuncFormatter, MaxNLocator

from export_mixtral_4x1_metrics import parse_paths, read_run


METHODS = {
    "baseline": ("No Fault", "#24262A", (0, (5, 2.4))),
    "proposal": ("SAMoE", "#2B58B8", "-"),
    "pec": ("PEC", "#B96015", (0, (1.3, 1.5))),
}
FAULT_COLOR = "#8B5263"
EXPECTED_VALIDATIONS = list(range(100, 10001, 100))


def load_curves(sequence_log, fault_interval):
    runs = parse_paths(sequence_log)
    if set(runs) != set(METHODS):
        raise ValueError(f"Expected No Fault, SAMoE and PEC logs, got {list(runs)}")

    expected_faults = list(range(fault_interval, EXPECTED_VALIDATIONS[-1], fault_interval))
    curves = {}
    for method, run in runs.items():
        _, val, faults, _ = read_run(method, run)
        if [row["step"] for row in val] != EXPECTED_VALIDATIONS:
            raise ValueError(f"{method} is missing observed validation steps")
        expected = [] if method == "baseline" else expected_faults
        if [row["step"] for row in faults] != expected:
            raise ValueError(f"{method} does not match the {fault_interval}-step fault experiment")
        curves[method] = val
    return curves, expected_faults


def draw_panel(ax, curves, faults, x_min, ticks, title, *, zoom=False):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(x_min, 10175)
    ax.set_xlabel("Optimizer steps", labelpad=7)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}K" if x else "0"))
    ax.grid(axis="y", color="#DDDDE3", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8A8B92")
    ax.tick_params(length=3, color="#8A8B92")
    ax.axvline(10000, color="#8A8B92", linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)

    values = []
    for method, (_, color, line_style) in METHODS.items():
        rows = [row for row in curves[method] if row["step"] >= x_min]
        steps = [row["step"] for row in rows]
        loss = [row["validation_lm_loss_ma5"] for row in rows]
        values.extend(loss)
        order = {"proposal": 3, "baseline": 3.1, "pec": 3.2}[method]
        width = 1.8 if method == "proposal" else 1.35
        ax.plot(steps, loss, color=color, linestyle=line_style, linewidth=width, zorder=order)
        ax.plot(steps[-1], loss[-1], marker="o", markersize=3.0, color=color, zorder=order)
    lo, hi = min(values), max(values)
    span = hi - lo
    ax.set_ylim(lo - 0.11 * span, hi + 0.08 * span)
    events = [step for step in faults if step >= x_min]
    ax.vlines(events, 0.01, 0.05, transform=ax.get_xaxis_transform(), color=FAULT_COLOR, linewidth=1.0)
    if zoom:
        ax.text(0.98, 0.97, "Vertical dashed line: 10K", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#5A5C65")


def draw_detail(curves, faults, fault_interval, output_dir, start_step=None):
    values = {
        method: {row["step"]: row["validation_lm_loss_ma5"] for row in rows}
        for method, rows in curves.items()
    }
    markers = {"baseline": "o", "proposal": "s", "pec": "D"}
    absolute_steps = EXPECTED_VALIDATIONS[-3:]
    delta_steps = [step for step in EXPECTED_VALIDATIONS if step >= 9000]
    absolute_ticks, delta_ticks = absolute_steps, delta_steps[::2]
    absolute_limits, delta_limits = (9775, 10110), (8940, 10060)
    absolute_title = "(a) Last three validations"
    if start_step is not None:
        absolute_steps = delta_steps = [step for step in EXPECTED_VALIDATIONS if step >= start_step]
        start, end = delta_steps[0], delta_steps[-1]
        pad = (end - start) * 0.025
        absolute_limits = delta_limits = (start - pad, end + pad)
        absolute_ticks = delta_ticks = delta_steps[::max(1, (len(delta_steps) - 1) // 6)]
        absolute_title = "(a) Validation loss"
    fig, (absolute, delta) = plt.subplots(1, 2, figsize=(10.5, 4.65))
    fig.subplots_adjust(left=0.105, right=0.97, top=0.76, bottom=0.24, wspace=0.34)
    fig.text(0.105, 0.94, "Validation loss differences near 10K", fontsize=17, weight="bold")
    fig.text(0.105, 0.875, f"Mixtral-style 8×125M  ·  4×1 H100  ·  Fault interval {fault_interval} steps",
             fontsize=10, color="#51545E")
    for ax, title in zip((absolute, delta), (absolute_title, "(b) Difference from No Fault")):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Optimizer steps", labelpad=7)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}K"))
        ax.grid(axis="y", color="#DDDDE3", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8A8B92")
        ax.tick_params(length=3, color="#8A8B92")

    absolute.set(xlim=absolute_limits, ylabel="Validation LM loss")
    absolute.set_xticks(absolute_ticks)
    absolute.yaxis.set_major_locator(MaxNLocator(nbins=5))
    absolute.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    delta.set(xlim=delta_limits, ylabel="Validation loss difference (×10⁻³)")
    delta.set_xticks(delta_ticks)
    delta.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    _, baseline_color, baseline_style = METHODS["baseline"]
    delta.axhline(0, color=baseline_color, linestyle=baseline_style, linewidth=1.1)
    events = [step for step in faults if delta_steps[0] <= step <= delta_steps[-1]]
    delta.vlines(events, 0.0, 0.04, transform=delta.get_xaxis_transform(),
                 color=FAULT_COLOR, linewidth=1.0, alpha=0.65)

    handles = []
    for method, (label, color, line_style) in METHODS.items():
        style = dict(color=color, linestyle=line_style, marker=markers[method],
                     markersize=4 if start_step is None else 2.8, linewidth=1.5)
        absolute.plot(absolute_steps, [values[method][step] for step in absolute_steps], **style)
        if start_step is None:
            last_step = absolute_steps[-1]
            last_loss = values[method][last_step]
            absolute.annotate(f"{last_loss:.5f}", (last_step, last_loss), xytext=(8, 0),
                              textcoords="offset points", color=color, va="center", fontsize=8)
        if method != "baseline":
            delta.plot(delta_steps, [(values[method][step] - values["baseline"][step]) * 1000
                                    for step in delta_steps], **style)
        handles.append(Line2D([0], [0], label=label, **style))
    handles.append(Line2D([0], [0], label="Injected fault", color=FAULT_COLOR,
                          marker="|", markersize=8, linestyle="none"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.088),
               ncol=4, frameon=False, handlelength=2.2, columnspacing=2)
    fig.text(0.105, 0.042, "Centered five-point moving averages. Positive difference means higher loss than No Fault.",
             fontsize=8, color="#555861")
    suffix = f"_from{start_step}" if start_step is not None else ""
    stem = output_dir / f"fault{fault_interval}_validation_loss_detail{suffix}"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_log", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--fault-interval", type=int, choices=(100, 500), default=500)
    parser.add_argument("--detail", action="store_true", help="Render a late-training loss difference figure")
    parser.add_argument("--detail-start", type=int, help="Use the same starting validation step in both detail panels")
    args = parser.parse_args()
    if args.detail_start is not None and (not args.detail or args.detail_start not in EXPECTED_VALIDATIONS[:-2]):
        parser.error("--detail-start requires --detail and a validation step from 100 to 9800 in increments of 100")
    curves, faults = load_curves(args.sequence_log, args.fault_interval)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "text.color": "#23252D", "axes.labelcolor": "#23252D",
        "xtick.color": "#51545E", "ytick.color": "#51545E",
        "pdf.fonttype": 42,
    })
    if args.detail:
        draw_detail(curves, faults, args.fault_interval, args.output_dir, args.detail_start)
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.25), gridspec_kw={"width_ratios": [1.03, 1]})
    fig.subplots_adjust(left=0.105, right=0.97, top=0.76, bottom=0.275, wspace=0.27)
    fig.text(0.105, 0.94, "Validation loss under repeated failures", fontsize=17, weight="bold")
    fig.text(0.105, 0.875, f"Mixtral-style 8×125M  ·  4×1 H100  ·  Fault interval {args.fault_interval} steps",
             fontsize=10, color="#51545E")
    fig.supylabel("Validation LM loss", x=0.035, fontsize=10)
    draw_panel(axes[0], curves, faults, 0, [0, 2000, 4000, 6000, 8000, 10000], "(a) Full run")
    draw_panel(axes[1], curves, faults, 6000, [6000, 7000, 8000, 9000, 10000], "(b) Late training", zoom=True)
    handles = [
        Line2D([0], [0], color=color, linestyle=style, linewidth=1.8, label=label)
        for label, color, style in METHODS.values()
    ]
    handles.append(Line2D([0], [0], color=FAULT_COLOR, marker="|", markersize=9,
                          linestyle="none", label="Injected fault (SAMoE and PEC)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.075),
               ncol=4, frameon=False, handlelength=2.2, columnspacing=1.65)
    fig.text(0.105, 0.042, "Lines show a centered five-point moving average of observed validation losses. No extrapolation.",
             fontsize=8, color="#555861")
    stem = args.output_dir / f"fault{args.fault_interval}_validation_loss"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
