import torch
from dataset import load_metadata
from seg_dataset import ISICSegDataset
from seg_transforms import SegTransform

# =========================

# CLASSIFICATION GROUND TRUTH

# =========================

print("\n===== CLASSIFICATION GROUND TRUTH =====")

# Load metadata (labels already encoded in your pipeline)

df, label_encoder = load_metadata("data/HAM10000")

print("\nFirst 10 labels from dataframe:")
print(df["label"].head(10).values)

print("\nTensor form of first 10 labels:")
print(torch.tensor(df["label"].head(10).values))

# =========================

# SEGMENTATION GROUND TRUTH

# =========================

print("\n===== SEGMENTATION GROUND TRUTH =====")

# Load segmentation dataset

seg_dataset = ISICSegDataset(
"data/ISIC_Dataset/ISIC2018_Task1-2_Training_Input",
"data/ISIC_Dataset/ISIC2018_Task1_Training_GroundTruth",
transform=SegTransform(augment=False),
)

# Get first sample

img, mask = seg_dataset[0]

print("\nMask tensor shape:")
print(mask.shape)

print("\nMask tensor (first 10x10 region):")
print(mask[0][:10, :10])

print("\nFlattened mask vector (first 50 values):")
print(mask.view(-1)[:50])
