import os
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

from seg_dataset import ISICSegDataset
from seg_transforms import SegTransform
from unet import UNet
from seg_loss import DiceBCELoss

# ===== CONFIG =====

DATA_PATH = "data/ISIC_Dataset"
IMG_DIR = os.path.join(DATA_PATH, "ISIC2018_Task1-2_Training_Input")
MASK_DIR = os.path.join(DATA_PATH, "ISIC2018_Task1_Training_GroundTruth")

OUTPUT_DIR = "outputs/seg_report"
MODEL_SAVE = os.path.join(OUTPUT_DIR, "unet_brightness.pth")

BATCH_SIZE = 4
EPOCHS = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== DEVICE =====

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

# ===== DATA =====

dataset = ISICSegDataset(IMG_DIR, MASK_DIR, transform=SegTransform(augment=True))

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

def dice_score(logits, targets):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()
    return (2 * intersection + 1) / (preds.sum() + targets.sum() + 1)

# ===== TRAIN =====

train_losses = []
val_losses = []
val_dices = []

for epoch in range(EPOCHS):
    model.train()
    t_loss = 0

    for img, mask in train_loader:
        img, mask = img.to(device), mask.to(device)

        logits = model(img)
        loss = criterion(logits, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        t_loss += loss.item()

    t_loss /= len(train_loader)

    model.eval()
    v_loss = 0
    v_dice = 0

    with torch.no_grad():
        for img, mask in val_loader:
            img, mask = img.to(device), mask.to(device)

            logits = model(img)
            v_loss += criterion(logits, mask).item()
            v_dice += dice_score(logits, mask).item()

    v_loss /= len(val_loader)
    v_dice /= len(val_loader)

    train_losses.append(t_loss)
    val_losses.append(v_loss)
    val_dices.append(v_dice)

    print(f"Epoch {epoch+1} | Train {t_loss:.3f} | Val {v_loss:.3f} | Dice {v_dice:.3f}")

# ===== SAVE MODEL =====

torch.save(model.state_dict(), MODEL_SAVE)

# ===== PLOT LOSS =====

plt.plot(train_losses, label="train")
plt.plot(val_losses, label="val")
plt.legend()
plt.title("Loss Curve")
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))
plt.close()

# ===== VISUALIZATION =====

model.eval()

with torch.no_grad():
    for i, (img, mask) in enumerate(val_loader):
        if i == 5:
            break

        img, mask = img.to(device), mask.to(device)
        pred = (torch.sigmoid(model(img)) > 0.5).float()

        img_np = img[0].cpu().permute(1, 2, 0).numpy()
        mask_np = mask[0].cpu().squeeze().numpy()
        pred_np = pred[0].cpu().squeeze().numpy()

        fig, ax = plt.subplots(1, 3, figsize=(10, 4))
        ax[0].imshow(img_np)
        ax[1].imshow(mask_np, cmap='gray')
        ax[2].imshow(pred_np, cmap='gray')

        for a in ax:
            a.axis("off")

        plt.savefig(os.path.join(OUTPUT_DIR, f"viz_{i}.png"))
        plt.close()

# ===== SAVE METRICS =====

with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as f:
    f.write(str(val_dices))

print("\nReport artifacts saved to outputs/seg_report/")