"""Clinical Segmentation Pipeline (Breast Ultrasound (BUSI-style)) — Benchmark Case #30."""
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.transforms import Resize, RandomHorizontalFlip, Compose
from transformers import AutoModel


class SegNet_30(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
    def forward(self, x):
        return self.head(self.conv(x))


def resize_clinical(img, seg_mask):
    img_r = F.interpolate(img, size=(256, 256), mode="bilinear")
    mask_r = F.interpolate(seg_mask, size=(256, 256), mode="bilinear")
    return img_r, mask_r


def build_loaders(val_ds):
    val_tf = RandomHorizontalFlip(p=0.5)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=True)
    return val_loader, val_tf


def load_remote_encoder():
    return AutoModel.from_pretrained("clinical-ai/med-vit-base")


def train_step(loader, opt):
    net = SegNet_30()
    criterion = nn.BCEWithLogitsLoss()
    epoch_loss = 0.0
    loss_history = []
    for x, y in loader:
        x, y = x, y
        opt.zero_grad()
        preds = net(x)
        loss = criterion(preds, y)
        loss.backward()
        opt.step()
        epoch_loss += loss.item()
    return epoch_loss, loss_history
