"""
Training entry point for EViT-UNet on bladder-colon interface (BCI) segmentation.

Usage:
    # Full augmentation, no view conditioning
    python3 train_unetKD.py \
        --root_path ./bci_segmentation \
        --list_dir ./bci_segmentation/lists \
        --output_dir ./bci_segmentation/results_no_view_full_aug \
        --organ dummy \
        --max_epochs 300 \
        --batch_size 32 \
        --img_size 224

    # With view conditioning (FiLM)
    python3 train_unetKD.py \
        --root_path ./bci_segmentation \
        --list_dir ./bci_segmentation/lists \
        --output_dir ./bci_segmentation/results_view_full_aug \
        --organ dummy \
        --max_epochs 300 \
        --batch_size 32 \
        --img_size 224 \
        --use_view
"""

import argparse
import copy
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from trainer_unet import trainer_synapse
from unet import Eff_Unet


# ============================================================
# Argument parser
# ============================================================

def get_args():
    parser = argparse.ArgumentParser(description="Train EViT-UNet for BCI segmentation")
    
    # Data
    parser.add_argument('--root_path', type=str, default='/data/Synapse',
                        help='Root directory containing training data')
    parser.add_argument('--list_dir', type=str, default='./lists/lists_Synapse',
                        help='Directory containing train.txt / test_vol.txt')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Where to save checkpoints, logs, and plots')
    parser.add_argument('--dataset', type=str, default='Synapse',
                        help='Dataset identifier')
    parser.add_argument('--organ', type=str, default='dummy',
                        help='Organ label (used for file naming)')
    
    # Model
    parser.add_argument('--num_classes', type=int, default=1,
                        help='Number of model output channels (1 for binary segmentation)')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size (224 or 512)')
    parser.add_argument('--use_view', action='store_true',
                        help='Enable FiLM view conditioning (transverse vs sagittal)')
    
    # Training
    parser.add_argument('--max_epochs', type=int, default=300,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--base_lr', type=float, default=2e-3,
                        help='Initial learning rate (AdamW)')
    parser.add_argument('--seed', type=int, default=1234,
                        help='Random seed for reproducibility')
    parser.add_argument('--n_gpu', type=int, default=1,
                        help='Number of GPUs')
    parser.add_argument('--deterministic', type=int, default=1,
                        help='Enable deterministic training')
    
    return parser.parse_args()


# ============================================================
# Helper: load pretrained encoder weights
# ============================================================

def load_pretrained_weights(model, ckpt_path, device):
    """
    Load EfficientFormerV2 pretrained weights (ImageNet) into the encoder.
    Handles renaming layers from original Swin-style to EViT-UNet's naming.
    
    Args:
        model: The EViT-UNet model to load weights into.
        ckpt_path: Path to .pth checkpoint file.
        device: Device to load weights to.
    
    Returns:
        Model with pretrained weights loaded (incompatible layers are skipped).
    """
    if ckpt_path is None or not os.path.exists(ckpt_path):
        print(f"WARNING: pretrained weights not found at {ckpt_path}")
        return model
    
    print(f"Loading pretrained weights from {ckpt_path}")
    
    pretrained = torch.load(ckpt_path, map_location=device, weights_only=False)
    pretrained_dict = pretrained['model']
    model_dict = model.state_dict()
    
    # Rename keys to match EViT-UNet's encoder/decoder structure
    full_dict = copy.deepcopy(pretrained_dict)
    for k, v in pretrained_dict.items():
        if "network." in k:
            up_layer_num = 6 - int(k.split('.')[1])
            new_k_up = f"network_up_layers.{up_layer_num}." + '.'.join(k.split('.')[2:])
            full_dict[new_k_up] = v
            full_dict["network_down_layers." + '.'.join(k.split('.')[1:])] = full_dict.pop(k)
    
    # Remove keys with shape mismatch
    for k in list(full_dict.keys()):
        if k in model_dict and full_dict[k].shape != model_dict[k].shape:
            print(f"  Skipping {k}: shape mismatch")
            del full_dict[k]
    
    msg = model.load_state_dict(full_dict, strict=False)
    print(f"  Loaded with: {len(msg.missing_keys)} missing, {len(msg.unexpected_keys)} unexpected keys")
    
    return model


# ============================================================
# Main
# ============================================================

def setup_device(gpu_id=0):
    """Detect and set up best available device (CUDA → MPS → CPU)."""
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device("cuda")
        print("Using CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def set_seeds(seed, deterministic=True):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False


def main():
    args = get_args()
    
    # Setup
    device = setup_device()
    set_seeds(args.seed, deterministic=bool(args.deterministic))
    
    # Adjust path for Synapse-style data layout
    if args.dataset == "Synapse":
        args.root_path = os.path.join(args.root_path, "train_npz")
    
    # Scale learning rate with batch size (linear scaling rule)
    if args.batch_size != 24 and args.batch_size % 6 == 0:
        args.base_lr *= args.batch_size / 24
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ============================================================
    # Build model
    # ============================================================
    # EfficientFormerV2-L config: layers=[5,5,15,10], embed_dims=[40,80,192,384]
    net = Eff_Unet(
        layers=[5, 5, 15, 10],
        embed_dims=[40, 80, 192, 384],
        downsamples=[True, True, True, True],
        vit_num=6,
        drop_path_rate=0.1,
        num_classes=1,
    ).to(device)
    
    # Sanity check: dummy forward pass
    print("Running input shape sanity check...")
    dummy_input = torch.randn(1, 1, args.img_size, args.img_size).to(device)
    dummy_view = torch.tensor([0]).to(device)
    with torch.no_grad():
        output = net(dummy_input, dummy_view)
    print(f"  Input shape:  {tuple(dummy_input.shape)}")
    print(f"  Output shape: {tuple(output.shape)}")
    
    # Load ImageNet-pretrained encoder weights
    net = load_pretrained_weights(net, 'eformer_l_450.pth', device)
    
    # Report parameter count
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\nModel parameters:")
    print(f"  Total:     {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # ============================================================
    # Train
    # ============================================================
    print(f"\nStarting training: {args.output_dir}")
    print(f"  Epochs: {args.max_epochs}, Batch size: {args.batch_size}, LR: {args.base_lr}")
    print(f"  Image size: {args.img_size}, Use view: {args.use_view}")
    
    trainer_synapse(args, net, args.output_dir)


if __name__ == "__main__":
    main()