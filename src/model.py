import torch
import torch.nn as nn
import torchvision.models as models


def build_model(num_classes):
    model = models.resnet50(weights="DEFAULT")

    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


def unfreeze_layer4(model):
    for param in model.layer4.parameters():
        param.requires_grad = True
    return model


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True
    return model
