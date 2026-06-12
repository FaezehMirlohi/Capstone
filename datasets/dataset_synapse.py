"""
Dataset and augmentation for EViT-UNet on BCI segmentation.

Loads NPZ files containing image/label pairs. Supports optional FiLM view
conditioning by loading view annotations from CSV.

Augmentation pipelines:
- RandomGenerator: rot90 + flip (50% probability)
  Add random_rotate (±20°) call for "partial augmentation"
"""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import Dataset


# ============================================================
# Augmentation primitives
# ============================================================

def random_rot_flip(image, label):
    """Random 90-degree rotation + axis flip."""
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    """Small-angle rotation between -20 and +20 degrees."""
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


# ============================================================
# Transform classes
# ============================================================

class RandomGenerator(object):
    """
    Training augmentation generator.
    
    Augmentation pipeline (modify to switch between full / partial / no aug):
    - Full augmentation:    random_rot_flip (50%) + random_rotate (25%)
    - Partial augmentation: random_rot_flip (50%) only
    - No augmentation:      neither
    
    Always resizes output to `output_size` and converts to torch tensors.
    """
    
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        # ============================================================
        # AUGMENTATIONS — comment out lines to disable
        # ============================================================
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        # ============================================================

        # Resize to target size
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        
        # To tensor
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        
        return {'image': image, 'label': label.long()}


# ============================================================
# Dataset
# ============================================================

class Synapse_dataset(Dataset):
    """
    Dataset for BCI segmentation.
    
    Loads NPZ files (each containing 'image' and 'label' arrays).
    Optionally loads view labels (Transverse=1, Sagittal=0) from CSV for FiLM.
    
    Args:
        base_dir: Directory containing .npz files.
        list_dir: Directory containing train.txt / test_vol.txt with filenames.
        split: 'train' or 'test_vol'.
        transform: torchvision Compose object (e.g., RandomGenerator).
        organ: Organ label (kept for backward compatibility, not used).
        use_view: If True, loads view info from ./bci_segmentation/view_annotations.csv.
    """
    
    def __init__(self, base_dir, list_dir, split,
                 transform=None, organ=None, use_view=False,
                 **kwargs):
        self.transform = transform
        self.split = split
        self.data_dir = base_dir
        
        # ============================================================
        # Load view annotations if FiLM conditioning is enabled
        # ============================================================
        self.use_view = use_view
        self.view_lookup = None
        
        if use_view:
            view_csv_path = "./bci_segmentation/view_annotations.csv"
            try:
                view_df = pd.read_csv(view_csv_path)
                self.view_lookup = {
                    row['img_sop']: (1 if row['view'] == 'Transverse View' else 0)
                    for _, row in view_df.iterrows()
                }
                print(f"Loaded view annotations for {len(self.view_lookup)} images")
            except FileNotFoundError:
                print(f"Warning: {view_csv_path} not found — disabling view conditioning")
                self.use_view = False
        
        # ============================================================
        # Load sample list
        # ============================================================
        list_file_path = os.path.join(list_dir, f'{split}.txt')
        
        if os.path.exists(list_file_path):
            with open(list_file_path) as f:
                names = [line.strip() for line in f.readlines() if line.strip()]
            self.sample_list = [
                os.path.join(base_dir, name if name.endswith('.npz') else f'{name}.npz')
                for name in names
            ]
        else:
            # Fallback: glob all NPZ files in base_dir
            self.sample_list = sorted(Path(base_dir).glob("*.npz"))
        
        print(f"Loaded {len(self.sample_list)} samples for split '{split}'")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        # Load NPZ file
        data_path = self.sample_list[idx]
        data = np.load(data_path)
        image, label = data["image"], data["label"]
        
        # Add channel dim for test/validation
        if self.split != "train":
            image = image[np.newaxis, ...]
            label = label[np.newaxis, ...]
        
        sample = {'image': image, 'label': label}
        
        # Apply augmentation/preprocessing
        if self.transform:
            sample = self.transform(sample)
        
        # Add view label if enabled
        if self.use_view and self.view_lookup is not None:
            # Extract image name from filename: <sop>_<frame:06d>.npz → <sop>
            image_name = Path(data_path).stem[:-11]  # Remove "_{NNNNNN}" suffix
            view = self.view_lookup.get(image_name, 0)
            sample['view'] = torch.tensor(view, dtype=torch.long)
        
        sample['case_name'] = Path(str(self.sample_list[idx])).stem
        return sample