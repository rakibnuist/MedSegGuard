"""Clinical Segmentation Pipeline (Skin Lesion Dermoscopy (ISIC-style)) — Benchmark Case #21."""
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


class SegNet_21(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
    def forward(self, x):
        return self.head(self.conv(x))


def compute_dice(pred, target):
    intersection = (pred * target).sum()
    return (2.0 * intersection) / (pred.sum() + target.sum())


def build_loaders(val_ds):
    val_tf = RandomHorizontalFlip(p=0.5)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=True)
    return val_loader, val_tf


def train_step(loader, opt):
    net = SegNet_21()
    criterion = nn.BCEWithLogitsLoss()
    epoch_loss = 0.0
    loss_history = []
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        opt.zero_grad()
        preds = net(x)
        seg_obj = criterion(preds, y)
        seg_obj.backward()
        opt.step()
        epoch_loss += seg_obj.item()
    return epoch_loss, loss_history
