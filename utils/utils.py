"""
Utility functions for EViT-UNet on BCI segmentation.

Contains:
- DiceLoss: Combined Dice loss for training
- calculate_metric_percase_dice: Per-case Dice computation for evaluation
- test_single_volume: Run inference on a single test volume/frame
"""

import time
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use('agg')

import cv2
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
from medpy import metric
from scipy.ndimage import zoom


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
# Dice loss for training
# ============================================================

class DiceLoss(nn.Module):
    """
    Multi-class Dice loss.
    
    For binary segmentation (n_classes=1 model output), this is used with
    softmax=True and computes per-class Dice averaged across classes.
    """
    
    def __init__(self, n_classes):
        super().__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        """Convert (B, H, W) class indices to (B, n_classes, H, W) one-hot."""
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i
            tensor_list.append(temp_prob.unsqueeze(1))
        return torch.cat(tensor_list, dim=1).float()

    def _dice_loss(self, score, target):
        """Compute Dice loss between predicted scores and binary target."""
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        dice = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        return 1 - dice

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        
        assert inputs.size() == target.size(), \
            f'predict {inputs.size()} & target {target.size()} shape do not match'
        
        loss = 0.0
        for i in range(self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            loss += dice * weight[i]
        
        return loss / self.n_classes


# ============================================================
# Dice computation for evaluation
# ============================================================

def calculate_metric_percase_dice(pred, gt):
    """
    Compute Dice for a single case.
    
    Returns:
        (dice, 0, 0, 0) — extra zeros are for HD95, Jaccard, ASD compatibility
                          (not computed here for speed; use calculate_metric_percase
                           if you need them).
    """
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        return dice, 0, 0, 0
    elif pred.sum() > 0 and gt.sum() == 0:
        return 1, 0, 1, 0
    else:
        return 0, 0, 0, 0


def calculate_metric_percase(pred, gt):
    """Full set of metrics: Dice, HD95, Jaccard, ASD."""
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        jaccard = metric.binary.jc(pred, gt)
        asd = metric.binary.assd(pred, gt)
        return dice, hd95, jaccard, asd
    elif pred.sum() > 0 and gt.sum() == 0:
        return 1, 0, 1, 0
    else:
        return 0, 0, 0, 0


# ============================================================
# Test inference
# ============================================================

def _save_overlay_visualizations(image_array, lbl, pred, test_save_path, organ, case, ind):
    """Save GT and prediction overlay images as PNG."""
    out_dir = Path(test_save_path) if test_save_path else (Path.cwd() / "EVimages")
    
    # Prepare image: convert to uint8 3-channel
    if image_array.dtype != np.uint8:
        if image_array.max() <= 1.0:
            image_display = (np.clip(image_array, 0, 1) * 255).astype(np.uint8)
        else:
            image_display = np.clip(image_array, 0, 255).astype(np.uint8)
    else:
        image_display = image_array.copy()
    image_display = cv2.cvtColor(image_display, cv2.COLOR_GRAY2BGR)
    
    # GT overlay (purple)
    gt_save_dir = out_dir / organ
    gt_save_dir.mkdir(exist_ok=True, parents=True)
    gt_mask = (lbl > 0)
    overlay_gt = np.zeros_like(image_display, dtype=np.uint8)
    overlay_gt[gt_mask] = (128, 0, 128)
    blended_gt = cv2.addWeighted(image_display, 1.0, overlay_gt, 0.5, 0)
    cv2.imwrite(str(gt_save_dir / f'{case}_{ind}_gt_{uuid4().hex}.png'), blended_gt)
    
    # Prediction overlay (green)
    pred_save_dir = out_dir / organ / "pred"
    pred_save_dir.mkdir(exist_ok=True, parents=True)
    pred_mask = (pred > 0)
    overlay_pr = np.zeros_like(image_display, dtype=np.uint8)
    overlay_pr[pred_mask] = (0, 255, 0)
    blended_pr = cv2.addWeighted(image_display, 1.0, overlay_pr, 0.5, 0)
    cv2.imwrite(str(pred_save_dir / f'{case}_{ind}_pred_{uuid4().hex}.png'), blended_pr)


def _save_niigz(image, prediction, label, test_save_path, case, z_spacing):
    """Save image, prediction, and ground truth as NIfTI files."""
    img_itk = sitk.GetImageFromArray(image.astype(np.float32))
    prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
    lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
    
    img_itk.SetSpacing((1, 1, z_spacing))
    prd_itk.SetSpacing((1, 1, z_spacing))
    lab_itk.SetSpacing((1, 1, z_spacing))
    
    sitk.WriteImage(img_itk, f"{test_save_path}/{case}_img.nii.gz")
    sitk.WriteImage(prd_itk, f"{test_save_path}/{case}_pred.nii.gz")
    sitk.WriteImage(lab_itk, f"{test_save_path}/{case}_gt.nii.gz")


def test_single_volume(image, label, net, classes,
                       patch_size=[256, 256],
                       test_save_path=None, case=None, z_spacing=1,
                       class_names=None, organ=None, view=None, **kwargs):
    """
    Run inference on a single test volume/frame and compute Dice.
    
    Args:
        image: Input tensor of shape (1, 1, H, W) or (1, D, H, W).
        label: Ground truth tensor of same shape.
        net: Trained model.
        classes: Total classes (background + foreground).
        patch_size: Network input size, e.g., [224, 224].
        test_save_path: Directory to save predictions (None = don't save).
        case: Case name for file naming.
        z_spacing: NIfTI z-axis spacing.
        organ: Organ name for overlay save directory.
        view: Optional view label tensor (for FiLM conditioning).
    
    Returns:
        metric_list: List of (dice, 0, 0, 0) tuples, one per foreground class.
        inference_time: Inference time in ms.
    """
    image = image.squeeze(0).cpu().detach().numpy()
    label = label.squeeze(0).cpu().detach().numpy()
    
    # Prepare view tensor for FiLM if provided
    view_tensor = view.to(device) if view is not None else None
    
    inference_time = 0.0  # Cumulative ms (single frame for binary BCI)
    
    if len(image.shape) == 3:
        # ============================================================
        # Multi-slice volume (e.g., 3D MRI/CT)
        # ============================================================
        prediction = np.zeros_like(label)
        
        for ind in range(image.shape[0]):
            slice_img = image[ind, :, :]
            x, y = slice_img.shape
            
            # Resize to patch_size
            if x != patch_size[0] or y != patch_size[1]:
                slice_img = zoom(slice_img, (patch_size[0] / x, patch_size[1] / y), order=3)
            
            input_tensor = torch.from_numpy(slice_img).unsqueeze(0).unsqueeze(0).float().to(device)
            net.eval()
            
            with torch.no_grad():
                start_time = time.time()
                
                if view_tensor is not None:
                    outputs = net(input_tensor, view_tensor)
                else:
                    outputs = net(input_tensor)
                
                inference_time += (time.time() - start_time) * 1000
                
                # Binary threshold at 0.5
                out = outputs.cpu().detach().numpy().squeeze() > 0.5
                
                # Resize back to original size
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                
                prediction[ind] = pred
                
                # Save overlay visualizations
                if test_save_path is not None and organ:
                    _save_overlay_visualizations(
                        image[ind, :, :], label[ind, :, :], pred,
                        test_save_path, organ, case, ind
                    )
    else:
        # ============================================================
        # Single 2D frame (binary segmentation case)
        # ============================================================
        input_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().to(device)
        net.eval()
        
        with torch.no_grad():
            start_time = time.time()
            
            if view_tensor is not None:
                outputs = net(input_tensor, view_tensor)
            else:
                outputs = net(input_tensor)
            
            inference_time = (time.time() - start_time) * 1000
            
            # Binary threshold
            prediction = outputs.cpu().detach().numpy().squeeze() > 0.5
    
    # Compute Dice for each foreground class
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase_dice(prediction == i, label == i))
    
    # Save NIfTI predictions
    if test_save_path is not None:
        _save_niigz(image, prediction, label, test_save_path, case, z_spacing)
    
    return metric_list, inference_time