# EViT-UNet for Bladder-Colon Interface (BCI) Segmentation

Automated segmentation of the bladder-colon interface (BCI) in pediatric pelvic FAST ultrasound using an EfficientFormerV2-based U-Net architecture with optional FiLM view conditioning.

## Overview

This project trains and evaluates the **EViT-UNet** model on pediatric pelvic FAST ultrasound images to segment the bladder-colon interface — a key landmark for free fluid detection in pediatric trauma assessment.

**Key features:**
- Hybrid CNN-Transformer encoder (EfficientFormerV2-L)
- U-Net decoder with CCA (Channel-wise Cross Attention) skip connections
- Optional FiLM view conditioning (transverse vs sagittal)
- ImageNet pretrained encoder weights
- Apple Silicon (MPS) and CUDA support

## Requirements

### Python environment

```bash
python3 -m venv myenv
source myenv/bin/activate
pip install torch torchvision torchaudio
pip install timm tensorboardX tqdm scipy scikit-image pandas
pip install medpy SimpleITK opencv-python matplotlib
pip install statsmodels  # for kappa calculations
```

### Pretrained weights

Download `eformer_l_450.pth` (EfficientFormerV2-L, 450 epochs ImageNet pretraining) and place it in the project root.

## Project structure

```
EVIT/
├── train_unetKD.py              # Training entry point
├── trainer_unet.py              # Training loop
├── test_unet.py                 # Testing/inference script
├── unet/
│   ├── __init__.py
│   └── eff_unet.py              # EViT-UNet model + FiLM ViewConditioner
├── datasets/
│   └── dataset_synapse.py       # Dataset and augmentation
├── utils/
│   └── utils.py                 # DiceLoss, metrics, inference helpers
├── bci_segmentation/
│   ├── train_npz/               # Training NPZ files (image + label)
│   ├── test_vol/                # Test NPZ files
│   ├── lists/
│   │   ├── train.txt            # Training file names (one per line)
│   │   └── test_vol.txt         # Test file names
│   ├── view_annotations.csv     # SOP ID → view label mapping
│   └── results_*/               # Output directories (checkpoints, logs, predictions)
└── eformer_l_450.pth            # Pretrained weights (download separately)
```

### Data format

Each NPZ file contains:
- `image`: numpy array, ultrasound frame
- `label`: numpy array, binary segmentation mask

File naming: `{SOPInstanceUID}_{frame_number:06d}.npz`

The `view_annotations.csv` has columns:
- `img_sop`: SOP InstanceUID
- `view`: "Transverse View" or "Sagittal View"

## Training pipelines

The project supports 8 training pipelines combining:
- **View conditioning:** with or without FiLM
- **Augmentation level:** no, partial, or full

### Pipeline configuration

Augmentation is controlled by editing `RandomGenerator` in `datasets/dataset_synapse.py`:

| Pipeline | What to do in `RandomGenerator.__call__` |
|----------|------------------------------------------|
| **Full augmentation** | Keep both `random_rot_flip` and `random_rotate` active (default) |
| **Partial augmentation** | Comment out `random_rotate` (keep `random_rot_flip`) |
| **No augmentation** | Comment out both `random_rot_flip` and `random_rotate` |

```python
def __call__(self, sample):
    # ============= AUGMENTATIONS =============
    if random.random() > 0.5:
        image, label = random_rot_flip(image, label)
    elif random.random() > 0.5:
        image, label = random_rotate(image, label)
    # =========================================
```

### Training commands

#### Baseline: No view conditioning, full augmentation

```bash
python3 train_unetKD.py \
  --root_path ./bci_segmentation \
  --list_dir ./bci_segmentation/lists \
  --output_dir ./bci_segmentation/results_no_view_full_aug_run1 \
  --organ dummy \
  --max_epochs 300 \
  --batch_size 32 \
  --img_size 224 \
  --seed 1234
```

#### With view conditioning, full augmentation

Add `--use_view`:

```bash
python3 train_unetKD.py \
  --root_path ./bci_segmentation \
  --list_dir ./bci_segmentation/lists \
  --output_dir ./bci_segmentation/results_view_full_aug_run1 \
  --organ dummy \
  --max_epochs 300 \
  --batch_size 32 \
  --img_size 224 \
  --seed 1234 \
  --use_view
```

#### Partial augmentation

First edit `dataset_synapse.py` to disable small-angle rotations:

```python
if random.random() > 0.5:
    image, label = random_rot_flip(image, label)
# elif random.random() > 0.5:
#     image, label = random_rotate(image, label)
```

Then train:

```bash
python3 train_unetKD.py \
  --root_path ./bci_segmentation \
  --list_dir ./bci_segmentation/lists \
  --output_dir ./bci_segmentation/results_no_view_partial_aug_run1 \
  --organ dummy \
  --max_epochs 300 \
  --batch_size 32 \
  --img_size 224 \
  --seed 1234
```

#### No augmentation

Comment out both augmentation calls in `dataset_synapse.py`:

```python
# if random.random() > 0.5:
#     image, label = random_rot_flip(image, label)
# elif random.random() > 0.5:
#     image, label = random_rotate(image, label)
```

Then train with appropriate output directory name.

### Running multiple seeds

For reproducibility analysis, train each pipeline with multiple seeds:

```bash
for SEED in 1234 5678 9012 3456 7890; do
  python3 train_unetKD.py \
    --root_path ./bci_segmentation \
    --list_dir ./bci_segmentation/lists \
    --output_dir ./bci_segmentation/results_no_view_full_aug_run${SEED} \
    --organ dummy \
    --max_epochs 300 \
    --batch_size 32 \
    --img_size 224 \
    --seed ${SEED}
done
```

### Running unattended on Mac (recommended)

Use `tmux` and `caffeinate` to prevent sleep:

```bash
tmux new -s training

caffeinate -d python3 train_unetKD.py \
  --root_path ./bci_segmentation \
  --list_dir ./bci_segmentation/lists \
  --output_dir ./bci_segmentation/results_no_view_full_aug_run1 \
  --organ dummy \
  --max_epochs 300 \
  --batch_size 32 \
  --img_size 224 \
  --seed 1234

# Detach: Ctrl+B, then D
# Reattach: tmux attach -t training
```

## Testing

Test a trained model on the test set. Outputs include:
- `per_frame_dice.json` — per-frame Dice scores (used for statistical analysis)
- `predictions/` — NIfTI predictions and overlay visualizations

### Test commands

#### Without view conditioning

```bash
python3 test_unet.py \
  --volume_path ./bci_segmentation \
  --list_dir ./bci_segmentation/lists \
  --output_dir ./bci_segmentation/results_no_view_full_aug_run1 \
  --organ dummy \
  --epoch 300 \
  --img_size 224
```

#### With view conditioning

```bash
python3 test_unet.py \
  --volume_path ./bci_segmentation \
  --list_dir ./bci_segmentation/lists \
  --output_dir ./bci_segmentation/results_view_full_aug_run1 \
  --organ dummy \
  --epoch 300 \
  --img_size 224 \
  --use_view
```

The `--epoch` flag specifies which checkpoint to load. The script loads `epoch_{N-1}.pth`, so `--epoch 300` loads `epoch_299.pth` (the final checkpoint).

## Statistical analysis

### Frame-based Dice statistics

After testing, analyze per-frame results:

```python
import json
import numpy as np
from scipy import stats

with open('./bci_segmentation/results_no_view_full_aug_run1/per_frame_dice.json') as f:
    per_frame = json.load(f)

dice_scores = np.array([r['dice'] for r in per_frame])

mean = np.mean(dice_scores)
std = np.std(dice_scores)
median = np.median(dice_scores)
ci_low, ci_high = stats.t.interval(
    0.95, len(dice_scores) - 1,
    loc=mean, scale=stats.sem(dice_scores)
)

print(f"n = {len(dice_scores)} frames")
print(f"Mean ± SD:     {mean:.3f} ± {std:.3f}")
print(f"Mean (95% CI): {mean:.3f} ({ci_low:.3f}, {ci_high:.3f})")
print(f"Median (IQR):  {median:.3f}")
```

### View-stratified analysis

```python
transverse = [r['dice'] for r in per_frame if r['view'] == 1]
sagittal = [r['dice'] for r in per_frame if r['view'] == 0]

u_stat, p_value = stats.mannwhitneyu(transverse, sagittal, alternative='two-sided')
print(f"Transverse (n={len(transverse)}): mean = {np.mean(transverse):.3f}")
print(f"Sagittal (n={len(sagittal)}): mean = {np.mean(sagittal):.3f}")
print(f"Mann-Whitney U: p = {p_value:.4f}")
```

## Model architecture

### EViT-UNet specs

| Parameter | Value |
|-----------|-------|
| Encoder | EfficientFormerV2-L |
| Layers per stage | [5, 5, 15, 10] |
| Embedding dims | [40, 80, 192, 384] |
| Attention blocks (per deep stage) | 6 |
| Decoder | U-Net with CCA skip connections |
| Input | 1 × 224 × 224 (grayscale) |
| Output | 1 × 224 × 224 (binary mask) |
| Total parameters | ~55.2M |
| FiLM view conditioner | 160 parameters |

### Training hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 2e-3 |
| Weight decay | 0.001 |
| LR schedule | Polynomial decay (power 0.9) |
| Batch size | 32 |
| Epochs | 300 |
| Loss | 0.4 × BCE + 0.6 × Dice |
| Pretrained | ImageNet (eformer_l_450.pth) |

### Checkpoint saving

Checkpoints are saved at epochs: 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, and at the final epoch.

## Tips

### Running multiple sessions

Open two tmux sessions for parallel work:

```bash
tmux new -s training1
# Run training, detach with Ctrl+B D

tmux new -s testing
# Run other tasks, detach

tmux ls  # List all sessions
tmux attach -t training1  # Reattach
```

⚠️ Don't run two training jobs simultaneously on the same MPS device — they'll compete for memory.

### Verifying the model

After installing, verify the model loads correctly:

```python
from unet import Eff_Unet
import torch

net = Eff_Unet(
    layers=[5, 5, 15, 10],
    embed_dims=[40, 80, 192, 384],
    downsamples=[True, True, True, True],
    vit_num=6,
    drop_path_rate=0.1,
    num_classes=1,
)

x = torch.randn(1, 1, 224, 224)
view = torch.tensor([0])
out = net(x, view)
print(f"Output: {out.shape}")  # Expected: (1, 1, 224, 224)
print(f"Params: {sum(p.numel() for p in net.parameters()):,}")  # Expected: ~55M
```

## Note on `num_classes`

There are **two different** `num_classes` values that mean different things:

| Where | Value | Meaning |
|-------|-------|---------|
| Model (`Eff_Unet`) | 1 | Number of output channels (binary segmentation uses sigmoid) |
| Test script | 2 | Total classes including background (for the Dice loop `range(1, classes)`) |

Both are correct for binary BCI segmentation. The model outputs 1 channel (foreground probability); the Dice loop iterates over class 1 (foreground) only.

## Citation

If you use this code, please cite our work:

```
Mirlohi F, et al. Automated Bladder-Colon Interface Segmentation in
Pediatric FAST Ultrasound Using EViT-UNet. AMIA 2026 Annual Symposium.
```

## Related work

- EfficientFormerV2: Li et al., "Rethinking Vision Transformers for MobileNet Size and Speed", 2022
- EViT-UNet: based on the EfficientFormerV2 backbone with U-Net decoder
- FiLM: Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer", 2018