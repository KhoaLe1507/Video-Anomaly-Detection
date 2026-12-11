"""Torchvision R(2+1)D-18, randomly initialized, 2-class head. No checkpoint is ever downloaded or loaded."""
import torch.nn as nn
from torchvision.models.video import r2plus1d_18


def build_model(num_classes=2):
    model = r2plus1d_18(weights=None)            # weights=None -> torchvision random init, nothing downloaded
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
