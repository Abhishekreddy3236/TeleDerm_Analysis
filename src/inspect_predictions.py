import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from dataset import load_metadata, HAMDataset
from seg_dataset import ISICSegDataset
from seg_transforms import SegTransform
from model import build_model
from unet import UNet

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# =====================
# CLASSIFICATION
# =====================

print("\n===== CLASSIFICATION PRED vs GT =====")

# Load metadata
df, label_encoder = load_metadata("data/HAM10000")

# Transform (IMPORTANT)
cls_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Small dataset
cls_dataset = HAMDataset(df.head(5), transform=cls_transform)
cls_loader = DataLoader(cls_dataset, batch_size=1)

# Load trained classifier
cls_model = build_model(len(label_encoder.classes_)).to(device)
cls_model.load_state_dict(torch.load("models/best_resnet50.pth", map_location=device))
cls_model.eval()

with torch.no_grad():
    for img, label in cls_loader:
        img = img.to(device)
        output = cls_model(img)
        pred = torch.argmax(output, dim=1)
        print(f"GT: {label.item()}  →  Pred: {pred.item()}")

# =====================
# SEGMENTATION
# =====================

print("\n===== SEGMENTATION PRED vs GT =====")

seg_dataset = ISICSegDataset(
    "data/ISIC_Dataset/ISIC2018_Task1-2_Training_Input",
    "data/ISIC_Dataset/ISIC2018_Task1_Training_GroundTruth",
    transform=SegTransform(augment=False),
)

seg_loader = DataLoader(seg_dataset, batch_size=1)

# Load UNet
unet = UNet().to(device)
unet.load_state_dict(torch.load("models/unet_best.pth", map_location=device))
unet.eval()

with torch.no_grad():
    for i, (img, mask) in enumerate(seg_loader):
        if i == 2:
            break

        img = img.to(device)
        mask = mask.to(device)

        logits = unet(img)
        pred = (torch.sigmoid(logits) > 0.5).float()

        print("\n--- Sample ---")
        print("GT mask (first 30):")
        print(mask.view(-1)[:30])

        print("Pred mask (first 30):")
        print(pred.view(-1)[:30])