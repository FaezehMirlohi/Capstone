"""
Analyze test Dice scores stratified by view (Transverse vs Sagittal).

Reads per-frame Dice scores from `per_frame_dice.json` (saved during testing)
and computes per-view statistics with confidence intervals and Mann-Whitney U.

Usage:
    cd <project_root>
    python3 analysis/compute_dice_by_view.py
    
To analyze a different run, edit the RESULTS_DIR variable below.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# Config — edit these paths if needed (relative to project root)
# ============================================================

RESULTS_DIR = Path("bci_segmentation/results_no_view_full_aug_run2")
VIEW_CSV = Path("bci_segmentation/view_annotations.csv")


# ============================================================
# Load data
# ============================================================

with open(RESULTS_DIR / "per_frame_dice.json") as f:
    per_frame_results = json.load(f)

view_df = pd.read_csv(VIEW_CSV)
view_lookup = dict(zip(view_df['img_sop'], view_df['view']))


# ============================================================
# Group by view
# ============================================================

transverse_dice = []
sagittal_dice = []

for result in per_frame_results:
    case_name = result['case']
    dice = result['dice']
    
    # Extract image SOP from case name (remove "_NNNNNN" frame suffix)
    img_name = "_".join(case_name.split("_")[:-2])
    view = view_lookup.get(img_name, "Unknown")
    
    if view == "Transverse View":
        transverse_dice.append(dice)
    elif view == "Sagittal View":
        sagittal_dice.append(dice)


# ============================================================
# Stats helper
# ============================================================

def report_stats(scores, name):
    """Print mean ± SD, 95% CI, and median (IQR) for a group of Dice scores."""
    scores = np.array(scores)
    mean = scores.mean()
    std = scores.std(ddof=1)
    median = np.median(scores)
    q1, q3 = np.percentile(scores, [25, 75])
    ci_low, ci_high = stats.t.interval(
        0.95, len(scores) - 1,
        loc=mean, scale=stats.sem(scores),
    )
    
    print(f"\n{name} (n={len(scores)}):")
    print(f"  Mean ± SD:     {mean:.4f} ± {std:.4f}")
    print(f"  Mean (95% CI): {mean:.4f} ({ci_low:.4f}, {ci_high:.4f})")
    print(f"  Median (IQR):  {median:.4f} ({q1:.4f}, {q3:.4f})")


# ============================================================
# Run analysis
# ============================================================

print(f"Analyzing: {RESULTS_DIR}\n")
print("=" * 60)
print("DICE BY VIEW")
print("=" * 60)

report_stats(transverse_dice, "Transverse View")
report_stats(sagittal_dice, "Sagittal View")

print("\n" + "=" * 60)
print("STATISTICAL COMPARISON")
print("=" * 60)

u_stat, p_value = stats.mannwhitneyu(transverse_dice, sagittal_dice, alternative='two-sided')
significant = "Yes" if p_value < 0.05 else "No"
print(f"\nMann-Whitney U test:")
print(f"  U-statistic: {u_stat:.2f}")
print(f"  p-value:     {p_value:.4f}")
print(f"  Significant at α=0.05: {significant}")