"""
Test/inference script for EViT-UNet on BCI segmentation.

Runs the trained model on the test set, computes Dice scores per frame,
and saves per-frame results to JSON.

Usage:
    # Test without view conditioning
    python3 test_unet.py \
        --volume_path ./bci_segmentation \
        --list_dir ./bci_segmentation/lists \
        --output_dir ./bci_segmentation/results_no_view_full_aug \
        --organ dummy \
        --epoch 300 \
        --img_size 224

    # Test with view conditioning
    python3 test_unet.py \
        --volume_path ./bci_segmentation \
        --list_dir ./bci_segmentation/lists \
        --output_dir ./bci_segmentation/results_view_full_aug \
        --organ dummy \
        --epoch 300 \
        --img_size 224 \
        --use_view
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.dataset_synapse import Synapse_dataset
from unet import Eff_Unet
from utils.utils import test_single_volume


# ============================================================
# Device setup
# ============================================================

def get_device():
    """Return best available device: CUDA → MPS → CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = get_device()


# ============================================================
# Argument parser
# ============================================================

def get_args():
    parser = argparse.ArgumentParser(description="Test EViT-UNet for BCI segmentation")
    
    # Data
    parser.add_argument('--volume_path', type=str, default='data/Synapse',
                        help='Root directory containing test_vol/')
    parser.add_argument('--list_dir', type=str, default='./lists/lists_Synapse',
                        help='Directory containing test_vol.txt')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory containing trained model checkpoints')
    parser.add_argument('--dataset', type=str, default='Synapse')
    parser.add_argument('--organ', type=str, default='dummy')
    
    # Model
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=2,
                        help='Total classes including background (always 2 for binary segmentation). '
                            'Different from model num_classes which is output channels (1).')
    parser.add_argument('--use_view', action='store_true',
                        help='Use FiLM view conditioning')
    
    # Testing
    parser.add_argument('--epoch', type=str, required=True,
                        help='Epoch number to load (loads epoch_{epoch-1}.pth)')
    parser.add_argument('--is_savenii', action='store_true',
                        help='Save predictions as NIfTI')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--deterministic', type=int, default=1)
    
    return parser.parse_args()


# ============================================================
# Inference
# ============================================================

def inference(args, model, test_save_path=None):
    """
    Run inference on the test set.
    
    Returns:
        performance: Mean Dice score across test frames.
        avg_inference_time: Average inference time in ms.
    """
    db_test = Synapse_dataset(
        base_dir=args.volume_path,
        split="test_vol",
        list_dir=args.list_dir,
        organ=args.organ,
        use_view=args.use_view,
    )
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info(f"{len(testloader)} test cases")
    
    model.eval()
    
    per_frame_results = []
    metric_list = 0.0
    timings = []
    
    for sampled_batch in tqdm(testloader, desc="Testing"):
        image = sampled_batch["image"]
        label = sampled_batch["label"]
        case_name = sampled_batch['case_name'][0]
        view = sampled_batch["view"] if 'view' in sampled_batch else None
        
        # Run inference
        metric_i, inference_time = test_single_volume(
            image, label, model,
            classes=args.num_classes,
            patch_size=[args.img_size, args.img_size],
            test_save_path=test_save_path,
            case=case_name,
            z_spacing=args.z_spacing,
            organ=args.organ,
            view=view,
        )
        
        # Store per-frame results
        per_frame_results.append({
            'case': case_name,
            'dice': metric_i[0][0],
            'view': sampled_batch['view'].item() if 'view' in sampled_batch else None,
        })
        
        metric_list += np.array(metric_i)
        timings.append(inference_time)
        
        logging.info(f'case {case_name}: dice = {metric_i[0][0]:.4f}')
    
    # Save per-frame Dice scores
    json_path = os.path.join(args.output_dir, 'per_frame_dice.json')
    with open(json_path, 'w') as f:
        json.dump(per_frame_results, f, indent=2)
    print(f"Per-frame results saved to {json_path}")
    
    # Average across test cases
    metric_list = metric_list / len(db_test)
    for i in range(1, args.num_classes):
        logging.info(f'Mean class {i} dice: {metric_list[i-1][0]:.4f}')
        print(f'Mean class {i} dice: {metric_list[i-1][0]:.4f}')
    
    performance = np.mean(metric_list, axis=0)[0]
    avg_inference_time = np.asarray(timings).mean()
    
    logging.info(f'Testing performance: mean_dice = {performance:.4f}')
    print(f"Mean inference time: {avg_inference_time:.2f} ms")
    
    return metric_list[0][0], avg_inference_time


# ============================================================
# Main
# ============================================================

def setup_logging(log_folder, snapshot_name):
    """Set up logging to file and stdout."""
    os.makedirs(log_folder, exist_ok=True)
    log_path = os.path.join(log_folder, f"{snapshot_name}.txt")
    
    # Reset any existing handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))


def main():
    args = get_args()
    
    # Setup
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Set test_vol path
    if args.dataset == "Synapse":
        args.volume_path = os.path.join(args.volume_path, "test_vol")
    args.z_spacing = 1
    
    # ============================================================
    # Build model
    # ============================================================
    net = Eff_Unet(
        layers=[5, 5, 15, 10],
        embed_dims=[40, 80, 192, 384],
        downsamples=[True, True, True, True],
        vit_num=6,
        drop_path_rate=0.1,
        num_classes=1,
    ).to(device)
    
    # ============================================================
    # Load checkpoint
    # ============================================================
    snapshot = os.path.join(args.output_dir, f'epoch_{int(args.epoch) - 1}.pth')
    
    if not os.path.exists(snapshot):
        print(f"Checkpoint not found: {snapshot}")
        sys.exit(1)
    
    print(f"Loading checkpoint: {snapshot}")
    net.load_state_dict(torch.load(snapshot, map_location=device), strict=True)
    
    snapshot_name = os.path.basename(snapshot)
    case_name = os.path.basename(args.output_dir)
    log_folder = f'test_result/best_epoch_{case_name}'
    
    setup_logging(log_folder, snapshot_name)
    logging.info(str(args))
    logging.info(snapshot_name)
    
    # ============================================================
    # Run inference
    # ============================================================
    test_save_path = os.path.join(args.output_dir, "predictions")
    os.makedirs(test_save_path, exist_ok=True)
    
    performance, timings = inference(args, net, test_save_path)
    
    # ============================================================
    # Final results
    # ============================================================
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Organ:      {args.organ}")
    print(f"Model:      {snapshot_name}")
    print(f"Dice:       {performance:.4f}")
    print(f"Inference:  {timings:.2f} ms/case")


if __name__ == "__main__":
    main()