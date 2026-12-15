"""Reproduce all summary tables and comparison plots from saved JSON/JSONL logs.

Reads:
    - `runs/*/results.json` (validation metrics across seeds 0..4)
    - `runs/*/test-results.json` (held-out test metrics across seeds 0..4)
    - `pools/*/manifest.jsonl` (generation status, GPU time, peak VRAM)

Writes:
    - `evidence/m1_comparison.png`
    - `evidence/m2_comparison.png`
    - `evidence/m3_comparison.png`
    - `evidence/m4_comparison.png`
    - `evidence/final_comparison.png`

Run:
    uv run python scripts/make_evidence.py
    uv run python scripts/make_evidence.py --tables-only
    uv run python scripts/make_evidence.py --plots-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from synthdata.config import EVIDENCE_DIR, POOLS_DIR, RUNS_DIR


def load_run(name: str, split: str = "val") -> dict:
    filename = "results.json" if split == "val" else "test-results.json"
    path = RUNS_DIR / name / filename
    return json.loads(path.read_text(encoding="utf-8"))


def run_exists(name: str, split: str = "val") -> bool:
    filename = "results.json" if split == "val" else "test-results.json"
    return (RUNS_DIR / name / filename).exists()


def metric_values(run_data: dict, metric: str) -> list[float]:
    seeds = sorted(run_data["seeds"], key=lambda s: s["seed"])
    return [float(entry[metric]) for entry in seeds]


def mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1))


def read_pool_manifest(pool_name: str) -> list[dict]:
    """Read manifest.jsonl keeping the latest attempt per sample_id."""
    path = POOLS_DIR / pool_name / "manifest.jsonl"
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        latest[record["sample_id"]] = record
    return list(latest.values())


def format_run_rows(runs: list[tuple[str, str]], split: str) -> list[str]:
    lines = [
        "| Run | Label | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run_name, label in runs:
        if not run_exists(run_name, split):
            continue
        data = load_run(run_name, split)
        for metric, m_label in [
            ("egyptian_mau_recall", "Egyptian Mau Recall"),
            ("macro_f1", "Macro-F1"),
        ]:
            vals = metric_values(data, metric)
            m, sd = mean_sd(vals)
            cells = " | ".join(f"{v:.3f}" for v in vals)
            lines.append(
                f"| `{run_name}` | {label} | {m_label} | {cells} | **{m:.3f} ± {sd:.3f}** |"
            )
    return lines


def print_tables() -> None:
    sections: list[tuple[str, str, list[tuple[str, str]]]] = [
        (
            "Meeting 1 — Validation",
            "val",
            [
                ("m1-real", "`real` (imbalanced)"),
                ("m1-oversample", "`oversample` (+55 copies)"),
                ("m1-augment", "`augment` (v1: stronger)"),
                ("m1-augment-v2", "`augment` (v2: milder)"),
            ],
        ),
        (
            "Meeting 1 — Test",
            "test",
            [
                ("m1-real", "`real` (imbalanced)"),
                ("m1-oversample", "`oversample` (+55 copies)"),
                ("m1-augment", "`augment` (v1: stronger)"),
                ("m1-augment-v2", "`augment` (v2: milder)"),
            ],
        ),
        (
            "Meeting 2 — Validation",
            "val",
            [
                ("m2-base", "`sd15` g=7.5 s=30 (2 prompts)"),
                ("m2-guidance15", "`sd15` g=15.0 s=30 (2 prompts)"),
                ("m2-steps10", "`sd15` g=7.5 s=10 (2 prompts)"),
                ("m2-sdxl-turbo", "`sdxl-turbo` g=0.0 s=4 (1 close-up prompt)"),
                ("m2-sdxl-turbo-same-prompt", "`sdxl-turbo` g=0.0 s=4 (same 2 prompts)"),
            ],
        ),
        (
            "Meeting 3 — Validation",
            "val",
            [
                ("m3-img2img-str0.3", "`img2img` strength=0.3"),
                ("m3-img2img-str0.5", "`img2img` strength=0.5"),
                ("m3-img2img-str0.7", "`img2img` strength=0.7"),
                ("m3-img2img-str0.9", "`img2img` strength=0.9"),
                ("m3-ip-scale0.3", "`ip-adapter` scale=0.3"),
                ("m3-ip-scale0.5", "`ip-adapter` scale=0.5"),
                ("m3-ip-scale0.7", "`ip-adapter` scale=0.7"),
                ("m3-ip-scale1.0", "`ip-adapter` scale=1.0"),
            ],
        ),
        (
            "Meeting 4 — Validation",
            "val",
            [
                ("m4-background-one", "`inpaint` 1 prompt"),
                ("m4-backgrounds", "`inpaint` 4 prompts"),
                ("m4-outpaint-1.25", "`outpaint` scale=1.25"),
                ("m4-outpaint-1.5", "`outpaint` scale=1.5"),
                ("m4-outpaint-2.0", "`outpaint` scale=2.0"),
            ],
        ),
        (
            "Final Comparison — Held-Out Test (Chosen Runs)",
            "test",
            [
                ("m1-real", "M1: `real`"),
                ("m1-oversample", "M1: `oversample`"),
                ("m1-augment-v2", "M1: `augment` v2"),
                ("m2-base", "M2: `t2i` (`sd15`)"),
                ("m3-img2img-str0.9", "M3: `img2img` (str=0.9)"),
                ("m3-ip-scale0.3", "M3: `ip-adapter` (scale=0.3)"),
                ("m4-backgrounds", "M4: `inpaint` (4 prompts)"),
                ("m4-outpaint-1.25", "M4: `outpaint` (scale=1.25)"),
            ],
        ),
    ]

    for title, split, runs in sections:
        print(f"\n### {title}\n")
        for line in format_run_rows(runs, split):
            print(line)

    print("\n### Paired Seed-by-Seed Test Differences vs. Baselines\n")
    print(
        "| Synthetic Run | Metric | vs. `m1-oversample` Mean Δ (Range) [W/T/L] "
        "| vs. `m1-augment-v2` Mean Δ (Range) [W/T/L] |"
    )
    print("| --- | --- | --- | --- |")
    over = load_run("m1-oversample", "test")
    aug = load_run("m1-augment-v2", "test")
    for run_name in [
        "m2-base",
        "m3-img2img-str0.9",
        "m3-ip-scale0.3",
        "m4-backgrounds",
        "m4-outpaint-1.25",
    ]:
        syn = load_run(run_name, "test")
        for metric, m_label in [
            ("egyptian_mau_recall", "Egyptian Mau Recall"),
            ("macro_f1", "Macro-F1"),
        ]:
            s_vals = np.array(metric_values(syn, metric))
            o_vals = np.array(metric_values(over, metric))
            a_vals = np.array(metric_values(aug, metric))
            d_o = s_vals - o_vals
            d_a = s_vals - a_vals
            wtl_o = f"{int(np.sum(d_o > 1e-9))}/{int(np.sum(np.abs(d_o) <= 1e-9))}/{int(np.sum(d_o < -1e-9))}"
            wtl_a = f"{int(np.sum(d_a > 1e-9))}/{int(np.sum(np.abs(d_a) <= 1e-9))}/{int(np.sum(d_a < -1e-9))}"
            print(
                f"| `{run_name}` | {m_label} "
                f"| {d_o.mean():+.3f} ({d_o.min():+.3f} to {d_o.max():+.3f}) [{wtl_o}] "
                f"| {d_a.mean():+.3f} ({d_a.min():+.3f} to {d_a.max():+.3f}) [{wtl_a}] |"
            )

    print("\n### Pool Manifest Summary\n")
    print("| Pool | Mode | Usable / Total | `safety_blocked` | Total GPU Min | Peak VRAM (MB) | GPU |")
    print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for pool_dir in sorted(POOLS_DIR.iterdir()):
        if not pool_dir.is_dir() or not (pool_dir / "manifest.jsonl").exists():
            continue
        recs = read_pool_manifest(pool_dir.name)
        total = len(recs)
        ok = sum(1 for r in recs if r.get("status") == "ok")
        blocked = sum(1 for r in recs if r.get("status") == "safety_blocked")
        secs = sum(float(r.get("seconds", 0.0)) for r in recs)
        vram = max(int(r.get("peak_vram_mb", 0)) for r in recs)
        gpu = recs[0].get("gpu", "unknown") if recs else "unknown"
        mode = recs[0].get("mode", "unknown") if recs else "unknown"
        print(
            f"| `{pool_dir.name}` | `{mode}` | {ok} / {total} | {blocked} "
            f"| {secs / 60.0:.2f} | {vram} | {gpu} |"
        )


def _scatter_seeds(ax: plt.Axes, x: float, values: list[float], color: str = "black") -> None:
    offsets = np.linspace(-0.12, 0.12, len(values))
    ax.scatter(
        [x + dx for dx in offsets],
        values,
        s=34,
        facecolors="white",
        edgecolors=color,
        linewidths=1.2,
        zorder=5,
    )


def plot_bars(
    specs: list[tuple[str, str, str]],
    title: str,
    out_path: Path,
    split: str = "val",
    divider_after: int | None = None,
    ylim_recall: tuple[float, float] = (0.3, 0.96),
    ylim_f1: tuple[float, float] = (0.80, 0.96),
    figsize: tuple[float, float] = (14.5, 5.4),
    rotate_xticks: float = 0.0,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=180)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    metrics = [
        ("egyptian_mau_recall", "Egyptian Mau Recall (Validation)", ylim_recall),
        ("macro_f1", "Macro-F1 across 8 Breeds (Validation)", ylim_f1),
    ]
    xs = np.arange(len(specs))

    for ax, (metric, panel_title, ylim) in zip(axes, metrics):
        means, sds, all_vals = [], [], []
        for run_name, _, _ in specs:
            vals = metric_values(load_run(run_name, split), metric)
            m, sd = mean_sd(vals)
            means.append(m)
            sds.append(sd)
            all_vals.append(vals)

        colors = [c for _, _, c in specs]
        ax.bar(
            xs,
            means,
            width=0.58,
            color=colors,
            edgecolor="#222222",
            linewidth=0.9,
            alpha=0.88,
            zorder=2,
        )
        ax.errorbar(
            xs,
            means,
            yerr=sds,
            fmt="none",
            ecolor="#111111",
            elinewidth=1.3,
            capsize=4.5,
            zorder=4,
        )
        for idx, vals in enumerate(all_vals):
            _scatter_seeds(ax, float(xs[idx]), vals, color="#111111")
            label_y = max(means[idx] + sds[idx], max(vals)) + (ylim[1] - ylim[0]) * 0.025
            ax.text(
                xs[idx],
                label_y,
                f"{means[idx]:.3f}\n±{sds[idx]:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

        if divider_after is not None:
            ax.axvline(divider_after + 0.5, color="#666666", linestyle=":", linewidth=1.2, zorder=1)

        ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_xticks(xs)
        ha = "right" if rotate_xticks else "center"
        ax.set_xticklabels([lbl for _, lbl, _ in specs], fontsize=8.5, rotation=rotate_xticks, ha=ha)
        ax.set_ylim(ylim)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
        ax.set_axisbelow(True)

        ax.scatter([], [], s=34, facecolors="white", edgecolors="#111111", linewidths=1.2, label="Individual seeds (0–4)")
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_m1() -> None:
    specs = [
        ("m1-real", "m1-real\n(imbalanced)", "#8E969D"),
        ("m1-oversample", "m1-oversample\n(+55 copies)", "#52A1CE"),
        ("m1-augment", "m1-augment\n(v1: stronger)", "#EE9E38"),
        ("m1-augment-v2", "m1-augment-v2\n(v2: milder)", "#54B57E"),
    ]
    plot_bars(
        specs,
        "Meeting 1: Validation Performance of Real-Data Baselines (5 Seeds, Mean ± SD)",
        EVIDENCE_DIR / "m1_comparison.png",
        ylim_recall=(0.30, 0.90),
        ylim_f1=(0.80, 0.95),
        figsize=(13.2, 5.2),
    )


def plot_m2() -> None:
    specs = [
        ("m1-real", "m1-real\n(imbalanced)", "#8E969D"),
        ("m1-oversample", "m1-oversample\n(+55 copies)", "#52A1CE"),
        ("m1-augment-v2", "m1-augment-v2\n(real aug)", "#54B57E"),
        ("m2-base", "m2-base\n(SD1.5, g=7.5, s=30)", "#EA743B"),
        ("m2-guidance15", "m2-guidance15\n(SD1.5, g=15)", "#F5AE65"),
        ("m2-steps10", "m2-steps10\n(SD1.5, s=10)", "#F8C388"),
        ("m2-sdxl-turbo", "m2-sdxl-turbo\n(1 close-up prompt)", "#8D7EC2"),
    ]
    if run_exists("m2-sdxl-turbo-same-prompt", "val"):
        specs.append(
            ("m2-sdxl-turbo-same-prompt", "m2-sdxl-turbo\n(same 2 prompts)", "#6B5BA8")
        )
    plot_bars(
        specs,
        "Meeting 2: Validation Performance of Text-to-Image Pools vs. Real-Data Baselines (5 Seeds, Mean ± SD)",
        EVIDENCE_DIR / "m2_comparison.png",
        divider_after=2,
        ylim_recall=(0.30, 1.00),
        ylim_f1=(0.80, 0.96),
        figsize=(15.5, 5.5),
        rotate_xticks=18,
    )


def _plot_sweep_panel(
    ax: plt.Axes,
    xs: list[float],
    run_names: list[str],
    metric: str,
    color: str,
    refs: list[tuple[float, str, str, str]],
    ylim: tuple[float, float],
    ylabel: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    xticklabels: list[str] | None = None,
    legend_loc: str = "lower right",
) -> None:
    means, sds, all_vals = [], [], []
    for name in run_names:
        vals = metric_values(load_run(name, "val"), metric)
        m, sd = mean_sd(vals)
        means.append(m)
        sds.append(sd)
        all_vals.append(vals)

    for ref_val, ref_label, ref_color, ref_ls in refs:
        ax.axhline(ref_val, color=ref_color, linestyle=ref_ls, linewidth=1.6, label=ref_label, zorder=1)

    if len(xs) > 1:
        ax.plot(xs, means, color=color, linewidth=2.0, zorder=3)
    ax.errorbar(
        xs,
        means,
        yerr=sds,
        fmt="o",
        color=color,
        ecolor=color,
        markersize=6.5,
        elinewidth=1.5,
        capsize=4.5,
        label="Mean ± SD (5 seeds)",
        zorder=4,
    )

    span = max(xs) - min(xs) if len(xs) > 1 else 1.0
    jitter = np.linspace(-0.04 * span, 0.04 * span, 5)
    for x, vals, m, sd in zip(xs, all_vals, means, sds):
        ax.scatter(
            [x + dx for dx in jitter],
            vals,
            s=32,
            facecolors="white",
            edgecolors=color,
            linewidths=1.2,
            zorder=5,
        )
        label_y = max(m + sd, max(vals)) + (ylim[1] - ylim[0]) * 0.025
        ax.text(x, label_y, f"{m:.3f}\n±{sd:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax.scatter([], [], s=32, facecolors="white", edgecolors=color, linewidths=1.2, label="Individual seeds (0–4)")
    ax.set_ylim(ylim)
    ax.set_xlim(min(xs) - 0.16 * span, max(xs) + 0.16 * span)
    ax.set_xticks(xs)
    if xticklabels:
        ax.set_xticklabels(xticklabels, fontsize=9)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc=legend_loc, fontsize=8, framealpha=0.92, ncol=1)


def plot_m3() -> None:
    m2_rec, _ = mean_sd(metric_values(load_run("m2-base", "val"), "egyptian_mau_recall"))
    m1o_rec, _ = mean_sd(metric_values(load_run("m1-oversample", "val"), "egyptian_mau_recall"))
    m1r_rec, _ = mean_sd(metric_values(load_run("m1-real", "val"), "egyptian_mau_recall"))
    m2_f1, _ = mean_sd(metric_values(load_run("m2-base", "val"), "macro_f1"))
    m1o_f1, _ = mean_sd(metric_values(load_run("m1-oversample", "val"), "macro_f1"))
    m1r_f1, _ = mean_sd(metric_values(load_run("m1-real", "val"), "macro_f1"))

    refs_rec = [
        (m2_rec, f"m2-base (T2I) ({m2_rec:.3f})", "#EA743B", "--"),
        (m1o_rec, f"m1-oversample ({m1o_rec:.3f})", "#2C9B68", "-."),
        (m1r_rec, f"m1-real (imbalanced) ({m1r_rec:.3f})", "#777777", ":"),
    ]
    refs_f1 = [
        (m2_f1, f"m2-base (T2I) ({m2_f1:.3f})", "#EA743B", "--"),
        (m1o_f1, f"m1-oversample ({m1o_f1:.3f})", "#2C9B68", "-."),
        (m1r_f1, f"m1-real (imbalanced) ({m1r_f1:.3f})", "#777777", ":"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=180, sharey="row")
    fig.suptitle(
        "Meeting 3: Validation Performance of Photo-Conditioned Sweeps vs. Reference Baselines (5 Seeds, Mean ± SD)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    img_runs = ["m3-img2img-str0.3", "m3-img2img-str0.5", "m3-img2img-str0.7", "m3-img2img-str0.9"]
    ip_runs = ["m3-ip-scale0.3", "m3-ip-scale0.5", "m3-ip-scale0.7", "m3-ip-scale1.0"]

    _plot_sweep_panel(
        axes[0, 0], [0.3, 0.5, 0.7, 0.9], img_runs, "egyptian_mau_recall", "#2C75B6",
        refs_rec, (0.45, 1.00), ylabel="Egyptian Mau Recall\n(Validation)",
        title="img2img Sweep (moving further from training photos →)",
        xticklabels=["0.3", "0.5", "0.7", "0.9"],
    )
    _plot_sweep_panel(
        axes[0, 1], [0.3, 0.5, 0.7, 1.0], ip_runs, "egyptian_mau_recall", "#7D44A5",
        refs_rec, (0.45, 1.00),
        title="IP-Adapter Sweep (pulling closer to training photos →)",
        xticklabels=["0.3", "0.5", "0.7", "1.0"],
    )
    _plot_sweep_panel(
        axes[1, 0], [0.3, 0.5, 0.7, 0.9], img_runs, "macro_f1", "#2C75B6",
        refs_f1, (0.84, 0.955), ylabel="Macro-F1 across 8 Breeds\n(Validation)",
        xlabel="img2img strength (effective steps: 9, 15, 21, 27 / 30)",
        xticklabels=["0.3", "0.5", "0.7", "0.9"],
    )
    _plot_sweep_panel(
        axes[1, 1], [0.3, 0.5, 0.7, 1.0], ip_runs, "macro_f1", "#7D44A5",
        refs_f1, (0.84, 0.955),
        xlabel="IP-Adapter scale (effective steps: 30 / 30 for all scales)",
        xticklabels=["0.3", "0.5", "0.7", "1.0"],
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(EVIDENCE_DIR / "m3_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_m4() -> None:
    m2_rec, _ = mean_sd(metric_values(load_run("m2-base", "val"), "egyptian_mau_recall"))
    m1o_rec, _ = mean_sd(metric_values(load_run("m1-oversample", "val"), "egyptian_mau_recall"))
    m1r_rec, _ = mean_sd(metric_values(load_run("m1-real", "val"), "egyptian_mau_recall"))
    m2_f1, _ = mean_sd(metric_values(load_run("m2-base", "val"), "macro_f1"))
    m3_f1, _ = mean_sd(metric_values(load_run("m3-img2img-str0.9", "val"), "macro_f1"))
    m1o_f1, _ = mean_sd(metric_values(load_run("m1-oversample", "val"), "macro_f1"))
    m1r_f1, _ = mean_sd(metric_values(load_run("m1-real", "val"), "macro_f1"))

    refs_rec = [
        (m2_rec, f"m2-base & m3-img2img-str0.9 ({m2_rec:.3f})", "#EA743B", "--"),
        (m1o_rec, f"m1-oversample ({m1o_rec:.3f})", "#2C9B68", "-."),
        (m1r_rec, f"m1-real (imbalanced) ({m1r_rec:.3f})", "#777777", ":"),
    ]
    refs_f1 = [
        (m3_f1, f"m3-img2img-str0.9 ({m3_f1:.3f})", "#C44545", ":"),
        (m2_f1, f"m2-base (T2I) ({m2_f1:.3f})", "#EA743B", "--"),
        (m1o_f1, f"m1-oversample ({m1o_f1:.3f})", "#2C9B68", "-."),
        (m1r_f1, f"m1-real (imbalanced) ({m1r_f1:.3f})", "#777777", ":"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=180, sharey="row")
    fig.suptitle(
        "Meeting 4: Validation Performance of Inpainting & Outpainting vs. Reference Baselines (5 Seeds, Mean ± SD)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    inpaint_runs = ["m4-background-one", "m4-backgrounds"]
    outpaint_runs = ["m4-outpaint-1.25", "m4-outpaint-1.5", "m4-outpaint-2.0"]

    _plot_sweep_panel(
        axes[0, 0], [0.0, 1.0], inpaint_runs, "egyptian_mau_recall", "#2C75B6",
        refs_rec, (0.45, 0.96), ylabel="Egyptian Mau Recall\n(Validation)",
        title="Inpaint Mode (background replacement, 14 sources)",
        xticklabels=["", ""], legend_loc="lower left",
    )
    _plot_sweep_panel(
        axes[0, 1], [1.25, 1.5, 2.0], outpaint_runs, "egyptian_mau_recall", "#7D44A5",
        refs_rec, (0.45, 0.96),
        title="Outpaint Sweep (canvas expansion, 15 sources →)",
        xticklabels=["", "", ""], legend_loc="lower left",
    )
    _plot_sweep_panel(
        axes[1, 0], [0.0, 1.0], inpaint_runs, "macro_f1", "#2C75B6",
        refs_f1, (0.85, 0.955), ylabel="Macro-F1 across 8 Breeds\n(Validation)",
        xlabel="Inpaint background prompt diversity",
        xticklabels=["1 prompt\n(m4-background-one)", "4 prompts\n(m4-backgrounds)"],
        legend_loc="upper center",
    )
    _plot_sweep_panel(
        axes[1, 1], [1.25, 1.5, 2.0], outpaint_runs, "macro_f1", "#7D44A5",
        refs_f1, (0.85, 0.955),
        xlabel="Outpaint canvas scale (smaller cat, larger synthetic border →)",
        xticklabels=["1.25", "1.5", "2.0"],
        legend_loc="upper center",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(EVIDENCE_DIR / "m4_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_final() -> None:
    specs = [
        ("m1-real", "m1-real\n(imbalanced)", "#778087"),
        ("m1-oversample", "m1-oversample\n(+55 copies)", "#1A9988"),
        ("m1-augment-v2", "m1-augment-v2\n(milder aug)", "#355365"),
        ("m2-base", "m2-base\n(T2I, SD 1.5)", "#EA6B1F"),
        ("m3-img2img-str0.9", "m3-img2img\n(str=0.9)", "#1D78B4"),
        ("m3-ip-scale0.3", "m3-ip-adapter\n(scale=0.3)", "#6DAAD1"),
        ("m4-backgrounds", "m4-backgrounds\n(inpaint, 4p)", "#774299"),
        ("m4-outpaint-1.25", "m4-outpaint\n(scale=1.25)", "#B597C8"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)
    fig.suptitle(
        "Final Comparison (Meetings 1–4): Held-Out Test Performance vs. Validation Means across All 8 Chosen Runs",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    over_rec_test, _ = mean_sd(metric_values(load_run("m1-oversample", "test"), "egyptian_mau_recall"))
    aug_rec_test, _ = mean_sd(metric_values(load_run("m1-augment-v2", "test"), "egyptian_mau_recall"))
    over_f1_test, _ = mean_sd(metric_values(load_run("m1-oversample", "test"), "macro_f1"))
    aug_f1_test, _ = mean_sd(metric_values(load_run("m1-augment-v2", "test"), "macro_f1"))

    panels = [
        (
            axes[0],
            "egyptian_mau_recall",
            "Test Egyptian Mau Recall (30 test photos, 5 seeds)",
            "Egyptian Mau Recall",
            (0.40, 0.95),
            over_rec_test,
            aug_rec_test,
        ),
        (
            axes[1],
            "macro_f1",
            "Test Macro-F1 across 8 Breeds (240 test photos, 5 seeds)",
            "Macro-F1 (8 breeds)",
            (0.825, 0.942),
            over_f1_test,
            aug_f1_test,
        ),
    ]

    xs = np.arange(len(specs))
    group_labels = [
        (1.0, "M1: Baselines"),
        (3.0, "M2: T2I"),
        (4.5, "M3: Photo-cond."),
        (6.5, "M4: Edits"),
    ]

    for ax, metric, panel_title, ylabel, ylim, ref_over, ref_aug in panels:
        ax.axhline(ref_over, color="#1A9988", linestyle="--", linewidth=1.4, label=f"m1-oversample test mean ({ref_over:.3f})", zorder=1)
        ax.axhline(ref_aug, color="#355365", linestyle=":", linewidth=1.4, label=f"m1-augment-v2 test mean ({ref_aug:.3f})", zorder=1)
        for div in [2.5, 3.5, 5.5]:
            ax.axvline(div, color="#CCCCCC", linestyle="--", linewidth=0.9, zorder=0)

        for idx, (run_name, _, color) in enumerate(specs):
            test_vals = metric_values(load_run(run_name, "test"), metric)
            val_vals = metric_values(load_run(run_name, "val"), metric)
            tm, tsd = mean_sd(test_vals)
            vm, _ = mean_sd(val_vals)

            ax.plot([idx - 0.18, idx], [vm, tm], color="#888888", linestyle=":", linewidth=1.0, zorder=2)
            ax.scatter([idx - 0.18], [vm], marker="D", s=44, facecolors="#E5E5E5", edgecolors="#222222", linewidths=1.0, zorder=4)
            ax.errorbar(
                [idx], [tm], yerr=[tsd], fmt="o", color=color, ecolor=color,
                markersize=7, elinewidth=1.8, capsize=4.5, zorder=5,
            )
            offsets = np.linspace(-0.14, 0.14, len(test_vals))
            ax.scatter(
                [idx + dx for dx in offsets], test_vals, s=28,
                facecolors="white", edgecolors=color, linewidths=1.1, zorder=6,
            )
            top = max(tm + tsd, vm, max(test_vals)) + (ylim[1] - ylim[0]) * 0.03
            ax.text(idx, top, f"{tm:.3f}\n±{tsd:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

        y_box = ylim[1] - (ylim[1] - ylim[0]) * 0.045
        for gx, glabel in group_labels:
            ax.text(
                gx, y_box, glabel, ha="center", va="top", fontsize=8.2, fontweight="bold",
                color="#444444", bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F4F4F4", "edgecolor": "#DDDDDD"},
            )

        ax.errorbar([], [], yerr=[], fmt="o", color="#222222", label="Test Mean ± SD (5 seeds)")
        ax.scatter([], [], s=28, facecolors="white", edgecolors="#222222", linewidths=1.1, label="Individual test seeds (0–4)")
        ax.scatter([], [], marker="D", s=44, facecolors="#E5E5E5", edgecolors="#222222", label="Validation mean (20 val photos)")

        ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl, _ in specs], fontsize=8.4, rotation=24, ha="right")
        ax.set_ylim(ylim)
        ax.set_xlim(-0.6, len(specs) - 0.4)
        ax.yaxis.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.93)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(EVIDENCE_DIR / "final_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_all_plots() -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    plot_m1()
    plot_m2()
    plot_m3()
    plot_m4()
    plot_final()
    print(f"Regenerated comparison plots in {EVIDENCE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="Print markdown tables only")
    parser.add_argument("--plots-only", action="store_true", help="Generate PNG plots only")
    args = parser.parse_args()

    if not args.plots_only:
        print_tables()
    if not args.tables_only:
        make_all_plots()


if __name__ == "__main__":
    main()
