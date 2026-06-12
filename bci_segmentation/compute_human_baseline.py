"""
Compute human baseline (inter-annotator) Dice agreement.

For each annotator, compares their segmentation mask against the gold standard
for each frame, excluding self-gold frames where the annotator's own mask was
chosen as the gold.

File naming convention expected:
    <sop>_<frame:06d>_<initials>.npz

Usage:
    cd <project_root>
    python3 analysis/compute_human_baseline.py

To use different folders, edit GOLD_DIR and ANNOTATOR_DIRS below.
"""

from pathlib import Path

import cv2
import numpy as np
from scipy import stats


# ============================================================
# Config — edit if your folder structure differs
# ============================================================

EVAL_SIZE = 224  # Match model evaluation resolution

GOLD_DIR = Path("bci_segmentation/test_gold")
ANNOTATOR_DIRS = {
    "NS": Path("bci_segmentation/test_NS"),
    "AK": Path("bci_segmentation/test_AK"),
    "LD": Path("bci_segmentation/test_LD"),
}


# ============================================================
# Helpers
# ============================================================

def dice_score(pred, gold, smooth=1e-7):
    """Binary Dice coefficient."""
    pred = pred.astype(bool)
    gold = gold.astype(bool)
    inter = np.logical_and(pred, gold).sum()
    return (2.0 * inter + smooth) / (pred.sum() + gold.sum() + smooth)


def load_and_resize_mask(path, target_size):
    """Load a uint8 mask from npz and resize with nearest-neighbor."""
    mask = np.load(path)["label"]
    if mask.shape[:2] != (target_size, target_size):
        mask = cv2.resize(
            mask, (target_size, target_size),
            interpolation=cv2.INTER_NEAREST,
        )
    return mask.astype(np.uint8)


def frame_stem(p):
    """<sop>_<frame:06d>_<initials>.npz → <sop>_<frame:06d>"""
    return p.stem.rsplit("_", 1)[0]


def initials_of(p):
    """<sop>_<frame:06d>_<initials>.npz → <initials>"""
    return p.stem.rsplit("_", 1)[1]


# ============================================================
# Load gold masks
# ============================================================

if not GOLD_DIR.exists():
    raise FileNotFoundError(f"Gold directory not found: {GOLD_DIR}")

gold_masks = {
    frame_stem(p): load_and_resize_mask(p, EVAL_SIZE)
    for p in GOLD_DIR.glob("*.npz")
}
print(f"Loaded {len(gold_masks)} gold masks at {EVAL_SIZE}x{EVAL_SIZE}")


# ============================================================
# Compute per-annotator Dice
# ============================================================

results = {}  # initials → [(stem, dice, is_self)]

for ini, dir_path in ANNOTATOR_DIRS.items():
    if not dir_path.exists():
        print(f"Skipping {ini}: folder {dir_path} not found")
        continue

    scores = []
    for p in dir_path.glob("*.npz"):
        stem = frame_stem(p)
        if stem not in gold_masks:
            continue

        ann_mask = load_and_resize_mask(p, EVAL_SIZE)
        gold = gold_masks[stem]

        # Check if this annotator was chosen as gold for this frame
        gold_path = next(GOLD_DIR.glob(f"{stem}_*.npz"), None)
        is_self = gold_path is not None and initials_of(gold_path) == ini

        scores.append((stem, dice_score(ann_mask, gold), is_self))

    results[ini] = scores


# ============================================================
# Per-annotator report (excluding self-gold)
# ============================================================

print(f"\n{'='*60}")
print("PER-ANNOTATOR DICE (excluding self-gold frames)")
print(f"{'='*60}")
print(f"{'Annotator':<10} {'Frames':>6} {'Mean':>8} {'SD':>8} {'Median':>8}")
print('-' * 50)

all_dice = []
for ini, scores in results.items():
    dices = [d for _, d, is_self in scores if not is_self]
    if not dices:
        continue
    
    dices = np.array(dices)
    all_dice.extend(dices.tolist())
    
    print(f"{ini:<10} {len(dices):>6} "
          f"{dices.mean():>8.4f} {dices.std(ddof=1):>8.4f} "
          f"{np.median(dices):>8.4f}")


# ============================================================
# Combined statistics
# ============================================================

if all_dice:
    all_dice = np.array(all_dice)
    mean = all_dice.mean()
    std = all_dice.std(ddof=1)
    median = np.median(all_dice)
    q1, q3 = np.percentile(all_dice, [25, 75])
    ci_low, ci_high = stats.t.interval(
        0.95, len(all_dice) - 1,
        loc=mean, scale=stats.sem(all_dice),
    )
    
    print(f"\n{'='*60}")
    print("COMBINED INTER-ANNOTATOR AGREEMENT (excluding self-gold)")
    print(f"{'='*60}")
    print(f"  n = {len(all_dice)}")
    print(f"  Mean ± SD:     {mean:.4f} ± {std:.4f}")
    print(f"  Mean (95% CI): {mean:.4f} ({ci_low:.4f}, {ci_high:.4f})")
    print(f"  Median (IQR):  {median:.4f} ({q1:.4f}, {q3:.4f})")