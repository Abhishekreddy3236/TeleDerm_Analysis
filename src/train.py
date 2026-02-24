import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from dataset import load_metadata, HAMDataset
from model import build_model
from engine import validate

# ========================
# 1. Configuration
# ========================

BASE_PATH = "data/HAM10000"
MODEL_SAVE_PATH = "models/best_resnet50.pth"
OUTPUT_DIR = "outputs"
BATCH_SIZE = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========================
# 2. Device Setup
# ========================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# ========================
# 3. Load Metadata
# ========================

df, label_encoder = load_metadata(BASE_PATH)
num_classes = len(label_encoder.classes_)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

class_names = label_encoder.classes_

# ========================
# 4. Transforms
# ========================

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ========================
# 5. Dataset & Loader
# ========================

val_dataset = HAMDataset(val_df, transform=val_transform)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ========================
# 6. Build Model
# ========================

model = build_model(num_classes)
model = model.to(device)

# ========================
# 7. Load Saved Model
# ========================

print("\nLoading saved model...")
state_dict = torch.load(MODEL_SAVE_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()

# ========================
# 8. Run Validation
# ========================

print("\nRunning evaluation...")
_, val_preds, val_labels = validate(model, val_loader, nn.CrossEntropyLoss(), device)

val_preds = np.array(val_preds)
val_labels = np.array(val_labels)

# ========================
# 9. Classification Report
# ========================

print("\nSaving classification report...")

report = classification_report(val_labels, val_preds, target_names=class_names)

# txt
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

# csv
report_dict = classification_report(val_labels, val_preds, target_names=class_names, output_dict=True)
df_report = pd.DataFrame(report_dict).transpose()
df_report.to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))

print(report)

# ========================
# 10. Metrics Summary
# ========================

metrics_summary = {
    "accuracy": accuracy_score(val_labels, val_preds),
    "balanced_accuracy": balanced_accuracy_score(val_labels, val_preds),
    "macro_f1": f1_score(val_labels, val_preds, average="macro"),
    "weighted_f1": f1_score(val_labels, val_preds, average="weighted"),
    "macro_precision": precision_score(val_labels, val_preds, average="macro"),
    "macro_recall": recall_score(val_labels, val_preds, average="macro"),
}

with open(os.path.join(OUTPUT_DIR, "metrics_summary.txt"), "w") as f:
    for k, v in metrics_summary.items():
        f.write(f"{k}: {v:.4f}\n")

print("\nMetrics Summary:")
for k, v in metrics_summary.items():
    print(f"{k}: {v:.4f}")

# ========================
# 11. Confusion Matrix
# ========================

print("\nSaving confusion matrix...")

cm = confusion_matrix(val_labels, val_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.close()

# ========================
# 12. Normalized Confusion Matrix
# ========================

cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8, 6))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Normalized Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_normalized.png"))
plt.close()

print("\nAll outputs saved in /outputs folder ✅")

# ========================
# 13. Brightness Robustness Experiment
# ========================

print("\n=== Brightness Robustness Experiment ===")

from sklearn.metrics import accuracy_score, f1_score

# ---- Define transforms
normal_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

dark_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=0.4),
    transforms.ToTensor(),
])

bright_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=1.6),
    transforms.ToTensor(),
])


# ---- Evaluation helper
def evaluate_condition(transform, name):
    dataset = HAMDataset(val_df, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    _, preds, labels = validate(model, loader, nn.CrossEntropyLoss(), device)

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")

    print(f"{name} → Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")

    return acc, macro_f1


# ---- Run experiment
results = {}

results["Normal"] = evaluate_condition(normal_transform, "Normal")
results["Dark"] = evaluate_condition(dark_transform, "Dark")
results["Bright"] = evaluate_condition(bright_transform, "Bright")


# ---- Save table
import pandas as pd

df_robust = pd.DataFrame(results, index=["Accuracy", "Macro_F1"]).T
df_robust.to_csv(os.path.join(OUTPUT_DIR, "brightness_robustness.csv"))

print("\nSaved brightness_robustness.csv")
print(df_robust)