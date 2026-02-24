# evaluate.py

import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, balanced_accuracy_score, f1_score

# ---- Import objects already created in train.py
import train

print("Running evaluation using trained model...")

model = train.model
val_loader = train.val_loader
device = train.device

# ---- Load best weights
model.load_state_dict(torch.load("models/best_resnet50.pth", map_location=device))
model.to(device)
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# ---- Confusion matrix
cm = confusion_matrix(all_labels, all_preds)

class_names = ['akiec','bcc','bkl','df','mel','nv','vasc']

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)

plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# ---- Normalized
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8,6))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
            xticklabels=class_names,
            yticklabels=class_names)

plt.title("Normalized Confusion Matrix")
plt.savefig("confusion_matrix_normalized.png")
plt.show()

print("Balanced Accuracy:", balanced_accuracy_score(all_labels, all_preds))
print("Macro F1:", f1_score(all_labels, all_preds, average="macro"))