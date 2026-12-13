"""Torchvision R(2+1)D-18, randomly initialized, 2-class head. No checkpoint is ever downloaded or loaded.

embed_dim (optional, TIME-VAD-scratch): the head becomes  512 -> Linear(embed_dim) -> ReLU -> Dropout -> Linear(2).
The ReLU output is the per-frame feature that replaces the CLIP ViT-L/14 image feature (also 768-d) in TIME-VAD.
"""
import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18


def build_model(num_classes=2, embed_dim=None, embed_dropout=0.0):
    model = r2plus1d_18(weights=None)            # weights=None -> torchvision random init, nothing downloaded
    if embed_dim:
        model.fc = nn.Sequential(nn.Linear(model.fc.in_features, embed_dim), nn.ReLU(inplace=True),
                                 nn.Dropout(embed_dropout), nn.Linear(embed_dim, num_classes))
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def forward_embed(model, x):
    """Returns (embedding [B,embed_dim], logits [B,num_classes]) for a model built with embed_dim."""
    x = model.stem(x)
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    x = model.avgpool(x).flatten(1)
    e = model.fc[1](model.fc[0](x))
    return e, model.fc[3](model.fc[2](e))


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
