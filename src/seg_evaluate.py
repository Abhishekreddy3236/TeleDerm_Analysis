import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from seg_dataset import ISICSegDataset
from seg_transforms import SegTransform
from unet import UNet

# ===== PATHS =====
DATA_PATH = "data/ISIC_Dataset"
IMG_DIR = os.path.join(DATA_PATH, "ISIC2018_Task1-2_Training_Input")
MASK_DIR = os.path.join(DATA_PATH, "ISIC2018_Task1_Training_GroundTruth")
MODEL_PATH = "models/unet_best.pth"
OUTPUT_DIR = "outputs/segmentation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== DEVICE =====
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# ===== DATA =====
dataset = ISICSegDataset(IMG_DIR, MASK_DIR, transform=SegTransform(augment=False))
loader = DataLoader(dataset, batch_size=1)

# ===== MODEL =====
model = UNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ===== METRIC FUNCTIONS =====
def dice_score(pred, target):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return (2 * intersection + 1) / (pred.sum() + target.sum() + 1)

def iou_score(pred, target):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1) / (union + 1)

# ===== LOOP =====
dice_total = 0
iou_total = 0
count = 0
saved = 0

for imgs, masks in loader:
    imgs = imgs.to(device)
    masks = masks.to(device)

    with torch.no_grad():
        logits = model(imgs)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

    dice_total += dice_score(preds, masks).item()
    iou_total += iou_score(preds, masks).item()
    count += 1

    if saved < 10:
        img_np = imgs[0].cpu().permute(1, 2, 0).numpy()
        mask_np = masks[0].cpu().squeeze().numpy()
        pred_np = preds[0].cpu().squeeze().numpy()

        overlay = img_np.copy()
        overlay[:, :, 0] = np.maximum(overlay[:, :, 0], pred_np)

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(img_np)
        ax[1].imshow(mask_np, cmap="gray")
        ax[2].imshow(overlay)

        for a in ax:
            a.axis("off")

        plt.savefig(os.path.join(OUTPUT_DIR, f"sample_{saved}.png"))
        plt.close()
        saved += 1

# ===== RESULTS =====
print("\nMean Dice:", dice_total / count)
print("Mean IoU:", iou_total / count)

with open(os.path.join(OUTPUT_DIR, "seg_metrics.txt"), "w") as f:
    f.write(f"Mean Dice: {dice_total/count}\n")
    f.write(f"Mean IoU: {iou_total/count}\n")