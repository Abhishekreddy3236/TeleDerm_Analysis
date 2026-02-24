import os
import torch
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms

from seg_dataset import ISICSegDataset
from seg_transforms import SegTransform
from unet import UNet
from seg_loss import DiceBCELoss


# ===== CONFIG =====
DATA_PATH = "data/ISIC_Dataset"
IMG_DIR = os.path.join(DATA_PATH, "ISIC2018_Task1-2_Training_Input")
MASK_DIR = os.path.join(DATA_PATH, "ISIC2018_Task1_Training_GroundTruth")

BATCH_SIZE = 4
EPOCHS = 15
PATIENCE = 5
MODEL_SAVE = "models/unet_best.pth"


# ===== DEVICE =====
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


# ===== DATASET =====
transform = SegTransform(augment=True)
dataset = ISICSegDataset(IMG_DIR, MASK_DIR, transform=transform)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)


# ===== MODEL =====
model = UNet().to(device)
criterion = DiceBCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)


# ===== METRIC =====
def dice_score(logits, targets, smooth=1):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()
    dice = (2 * intersection + smooth) / (preds.sum() + targets.sum() + smooth)
    return dice.item()


# ===== TRAIN LOOP =====
best_dice = 0
patience_counter = 0

for epoch in range(EPOCHS):

    # ---- TRAIN ----
    model.train()
    train_loss = 0

    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)

        logits = model(imgs)
        loss = criterion(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---- VALIDATE ----
    model.eval()
    val_loss = 0
    val_dice = 0

    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)

            logits = model(imgs)
            loss = criterion(logits, masks)

            val_loss += loss.item()
            val_dice += dice_score(logits, masks)

    val_loss /= len(val_loader)
    val_dice /= len(val_loader)

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f} | Dice: {val_dice:.4f}")

    # ---- EARLY STOP ----
    if val_dice > best_dice:
        best_dice = val_dice
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_SAVE)
        print("Saved best model")

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("Early stopping")
        break