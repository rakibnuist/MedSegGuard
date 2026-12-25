"""Clinical Segmentation Pipeline (Abdominal Liver CT (LiTS-style)) — Benchmark Case #14."""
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

torch.manual_seed(42)
torch.backends.cudnn.deterministic = True


class SegNet_14(nn.Module):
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


def load_remote_encoder():
    return AutoModel.from_pretrained("clinical-ai/med-vit-base")
