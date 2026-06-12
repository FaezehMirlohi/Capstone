"""
Generate view_annotations.csv from MDAI annotation JSON files.

Extracts view labels (Transverse vs Sagittal) from MD.ai JSON annotation exports
and saves them as a simple CSV with columns: img_sop, view.

Usage:
    cd <project_root>
    python3 analysis/make_view_annotations.py

Edit the ANNOTATION_PATHS list below to add/remove JSON files.
"""

import json
from pathlib import Path

import pandas as pd


# ============================================================
# Config — edit these paths if needed (relative to project root)
# ============================================================

ANNOTATION_PATHS = [
    Path("bci_segmentation/data/mdai_ucsf_project_x9N2LJBZ_annotations_dataset_D_JrYYMV_2026-05-08-204023.json"),
    Path("bci_segmentation/data/mdai_ucsf_project_x9N2LJBZ_annotations_dataset_D_QbklWz_2026-05-08-203448.json"),
]

OUTPUT_CSV = Path("bci_segmentation/view_annotations.csv")

VIEW_LABEL_GROUP = "Pelvic Landmarks"
VIEW_NAMES = ["Transverse View", "Sagittal View"]


# ============================================================
# Helpers
# ============================================================

def get_view_label_ids(annotations, view_names):
    """Find label IDs for each view name in the annotation JSON."""
    view_ids = {name: None for name in view_names}
    
    for group in annotations["labelGroups"]:
        for lbl in group["labels"]:
            if lbl["name"] in view_ids:
                view_ids[lbl["name"]] = lbl["id"]
    
    return view_ids


def extract_view_annotations(annotations, view_ids):
    """Extract (SOPInstanceUID, view_name) pairs from annotations."""
    # Build reverse lookup: label_id → view_name
    id_to_view = {v: k for k, v in view_ids.items() if v is not None}
    
    rows = []
    for ds in annotations["datasets"]:
        for ann in ds["annotations"]:
            label_id = ann.get("labelId")
            if label_id in id_to_view:
                rows.append({
                    "img_sop": ann.get("SOPInstanceUID"),
                    "view": id_to_view[label_id],
                })
    
    return rows


# ============================================================
# Main
# ============================================================

def main():
    all_rows = []
    
    for json_path in ANNOTATION_PATHS:
        if not json_path.exists():
            print(f"Warning: {json_path} not found, skipping")
            continue
        
        print(f"Processing: {json_path.name}")
        
        with open(json_path) as f:
            annotations = json.load(f)
        
        # Get view label IDs from this JSON
        view_ids = get_view_label_ids(annotations, VIEW_NAMES)
        print(f"  Found view labels: {view_ids}")
        
        # Extract view annotations
        rows = extract_view_annotations(annotations, view_ids)
        print(f"  Extracted {len(rows)} view annotations")
        
        all_rows.extend(rows)
    
    # Save to CSV
    df = pd.DataFrame(all_rows)
    
    # Optional: drop duplicates (in case same SOP appears in both JSONs)
    df = df.drop_duplicates(subset='img_sop').reset_index(drop=True)
    
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    
    print(f"\n{'='*60}")
    print(f"Saved {len(df)} unique view annotations to {OUTPUT_CSV}")
    print(f"{'='*60}")
    print(f"View distribution:")
    print(df['view'].value_counts())


if __name__ == "__main__":
    main()