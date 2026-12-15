"""Meeting 1 verification script for `oversample()` and `augment()`.

Checks:
1. `oversample()` produces 55 evenly repeated photo names (3 or 4 repeats each)
   and matches the saved `runs/m1-oversample/seed-*/run.json` logs.
2. `augment_v1()` and `augment()` (v2) produce recognisable augmented copies
   of Egyptian Mau training photos and saves `evidence/m1_augment_grid.png`.

Run:
    uv run python scripts/check_meeting1.py
"""

from __future__ import annotations

import json
import random
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import ImageOps

from synthdata.balance import augment, augment_v1, oversample
from synthdata.config import BUDGET, EVIDENCE_DIR, RUNS_DIR, SEEDS
from synthdata.data import image_path, minority_training_photos, open_rgb


def check_oversample() -> None:
    """Verify oversample() invariants and saved m1-oversample run.json counts."""
    photos = minority_training_photos()
    assert len(photos) == 15, f"Expected 15 minority photos, got {len(photos)}"

    print("=== Checking balance.oversample() across seeds 0..4 ===")
    for seed in SEEDS:
        chosen_a = oversample(photos, BUDGET, random.Random(seed))
        chosen_b = oversample(photos, BUDGET, random.Random(seed))
        assert chosen_a == chosen_b, f"oversample() not deterministic for seed {seed}"
        assert len(chosen_a) == BUDGET, f"Expected {BUDGET}, got {len(chosen_a)}"
        assert set(chosen_a).issubset(set(photos)), "Unknown photo returned"

        counts = Counter(chosen_a)
        assert set(counts.keys()) == set(photos), "Every photo must be included"
        assert min(counts.values()) == 3 and max(counts.values()) == 4
        assert max(counts.values()) - min(counts.values()) <= 1
        freq_summary = Counter(counts.values())
        print(
            f"  seed {seed}: total={len(chosen_a)}, "
            f"4x={freq_summary[4]} photos, 3x={freq_summary[3]} photos"
        )

    print("\n=== Checking saved runs/m1-oversample/seed-*/run.json ===")
    seed0_counts: Counter[str] | None = None
    for seed in SEEDS:
        run_path = RUNS_DIR / "m1-oversample" / f"seed-{seed}" / "run.json"
        data = json.loads(run_path.read_text(encoding="utf-8"))
        added = data["added"]
        assert len(added) == BUDGET, f"{run_path}: expected {BUDGET}, got {len(added)}"
        assert set(added).issubset(set(photos)), f"{run_path}: unexpected photo"
        counts = Counter(added)
        assert min(counts.values()) == 3 and max(counts.values()) == 4
        freq_summary = Counter(counts.values())
        assert freq_summary[4] == 10 and freq_summary[3] == 5
        print(
            f"  {run_path.relative_to(RUNS_DIR.parent)}: "
            f"added={len(added)} (total={len(photos) + len(added)}), "
            f"4x={freq_summary[4]}, 3x={freq_summary[3]}"
        )
        if seed == 0:
            seed0_counts = counts

    assert seed0_counts is not None
    print("\nPer-photo repeat counts in runs/m1-oversample/seed-0/run.json:")
    print(f"{'Photo':<20} {'Added':>6} {'Total in Train':>15}")
    print("-" * 43)
    for name in sorted(photos):
        added_n = seed0_counts[name]
        print(f"{name:<20} {added_n:>6} {1 + added_n:>15}")


def save_augment_grid() -> None:
    """Save a 4x5 visual grid comparing original, augment_v1, and augment (v2)."""
    photos = sorted(minority_training_photos())
    selected = [photos[0], photos[4], photos[9], photos[13]]

    torch.manual_seed(0)
    random.seed(0)

    col_titles = [
        "Original",
        "Augment v1 #1\n(Affine ±15°, Hue ±0.05)",
        "Augment v1 #2\n(Affine ±15°, Hue ±0.05)",
        "Augment v2 #1\n(Rot ±8°, Mild Color)",
        "Augment v2 #2\n(Rot ±8°, Mild Color)",
    ]

    fig, axes = plt.subplots(
        nrows=len(selected),
        ncols=5,
        figsize=(13.5, 10.5),
        dpi=180,
    )
    fig.suptitle(
        "Meeting 1 Visual Check: Original vs. Augment v1 (m1-augment) & v2 (m1-augment-v2)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for row_idx, photo_name in enumerate(selected):
        orig = open_rgb(image_path(photo_name))
        samples = [
            orig,
            augment_v1(orig.copy()),
            augment_v1(orig.copy()),
            augment(orig.copy()),
            augment(orig.copy()),
        ]
        for col_idx, img in enumerate(samples):
            ax = axes[row_idx, col_idx]
            padded = ImageOps.pad(img, (256, 256), color=(244, 244, 244))
            ax.imshow(padded)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.8)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.5, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel(photo_name, fontsize=9, fontweight="bold", labelpad=6)

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVIDENCE_DIR / "m1_augment_grid.png"
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved augmentation grid to {out_path}")


def main() -> None:
    check_oversample()
    save_augment_grid()


if __name__ == "__main__":
    main()
