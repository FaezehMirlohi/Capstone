"""
Training loop for EViT-UNet on bladder-colon interface (BCI) segmentation.

Trains the model with combined BCE + Dice loss, AdamW optimizer, and polynomial
LR decay. Saves checkpoints at fixed epochs and generates loss curves.
"""

import logging
import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import BCELoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from utils.utils import DiceLoss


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
# Helper: plot training curves
# ============================================================

def plot_training_curves(snapshot_path):
    """Generate loss curves from saved .npy files."""
    train_losses = np.load(os.path.join(snapshot_path, 'train_losses.npy'))
    train_dice = np.load(os.path.join(snapshot_path, 'train_dice_losses.npy'))
    epochs = np.arange(1, len(train_losses) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(epochs, train_losses, color='blue', label='Train Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(epochs, train_dice, color='blue', label='Train Dice Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Dice Loss')
    axes[1].set_title('Training Dice Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(snapshot_path, 'training_curves.png'), dpi=150)
    plt.close()
    print(f"Training curves saved to {snapshot_path}/training_curves.png")


# ============================================================
# Main trainer
# ============================================================

def trainer_synapse(args, model, snapshot_path):
    """
    Train the EViT-UNet model.
    
    Args:
        args: Argparse namespace with training config.
        model: EViT-UNet model (already on device).
        snapshot_path: Directory to save checkpoints and logs.
    """
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    
    # ============================================================
    # Setup logging
    # ============================================================
    logging.basicConfig(
        filename=os.path.join(snapshot_path, "log.txt"),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S'
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    
    # ============================================================
    # Setup data
    # ============================================================
    db_train = Synapse_dataset(
        base_dir=args.root_path,
        list_dir=args.list_dir,
        split="train",
        organ=args.organ,
        use_view=args.use_view,
        transform=transforms.Compose([
            RandomGenerator(output_size=[args.img_size, args.img_size])
        ]),
    )
    print(f"Training set size: {len(db_train)}")
    
    batch_size = args.batch_size * args.n_gpu
    trainloader = DataLoader(
        db_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == 'cuda'),
    )
    
    # ============================================================
    # Setup loss, optimizer, logger
    # ============================================================
    model.train()
    
    ce_loss = BCELoss()                                       # Binary cross-entropy
    dice_loss = DiceLoss(args.num_classes)                    # Dice loss
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.base_lr,
        weight_decay=0.001,
    )
    writer = SummaryWriter(os.path.join(snapshot_path, 'log'))
    
    max_iterations = args.max_epochs * len(trainloader)
    logging.info(f"{len(trainloader)} iterations/epoch, {max_iterations} total iterations")
    
    # ============================================================
    # Training loop
    # ============================================================
    train_losses = []
    train_dice_losses = []
    iter_num = 0
    save_epochs = {25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300}
    
    iterator = tqdm(range(args.max_epochs), ncols=70)
    
    for epoch_num in iterator:
        epoch_loss = 0.0
        epoch_dice_loss = 0.0
        
        for sampled_batch in trainloader:
            image_batch = sampled_batch['image'].to(device)
            label_batch = sampled_batch['label'].to(device)
            
            # FiLM view conditioning if enabled
            if 'view' in sampled_batch:
                view = sampled_batch['view'].to(device)
                outputs = model(image_batch, view)
            else:
                outputs = model(image_batch)
            
            # Combined loss: 0.4 × BCE + 0.6 × Dice
            loss_ce = ce_loss(outputs, label_batch.unsqueeze(1).float())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.4 * loss_ce + 0.6 * loss_dice
            
            # Track for epoch averages
            epoch_loss += loss.item()
            epoch_dice_loss += loss_dice.item()
            
            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Polynomial LR decay
            lr_ = args.base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_
            
            # Log iteration metrics
            iter_num += 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/dice_loss', loss_dice, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            logging.info(
                f'iter {iter_num}: loss={loss.item():.4f}, '
                f'ce={loss_ce.item():.4f}, dice={loss_dice.item():.4f}'
            )
        
        # Epoch averages
        train_losses.append(epoch_loss / len(trainloader))
        train_dice_losses.append(epoch_dice_loss / len(trainloader))
        
        # Save checkpoint at fixed epochs and at final epoch
        if (epoch_num + 1) in save_epochs or epoch_num >= args.max_epochs - 1:
            checkpoint_path = os.path.join(snapshot_path, f'epoch_{epoch_num}.pth')
            torch.save(model.state_dict(), checkpoint_path)
            logging.info(f"Saved checkpoint: {checkpoint_path}")
        
        if epoch_num >= args.max_epochs - 1:
            iterator.close()
            break
    
    # ============================================================
    # Save loss curves
    # ============================================================
    np.save(os.path.join(snapshot_path, 'train_losses.npy'), np.array(train_losses))
    np.save(os.path.join(snapshot_path, 'train_dice_losses.npy'), np.array(train_dice_losses))
    plot_training_curves(snapshot_path)
    
    writer.close()
    print("Training finished!")
    return "Training Finished!"