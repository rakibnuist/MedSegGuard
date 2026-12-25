"""Clinical Segmentation Pipeline (Colon Polyp Endoscopy (Kvasir-style)) — Benchmark Case #16."""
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


class SegNet_16(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
    def forward(self, x):
        return self.head(self.conv(x))


def prepare_colon_polyp_data(mri_slices, masks):
    scaler = StandardScaler()
    norm_slices = scaler.fit_transform(mri_slices)
    X_tr, X_val, y_tr, y_val = train_test_split(norm_slices, masks, test_size=0.2)
    return X_tr, X_val, y_tr, y_val


def compute_dice(pred, target):
    intersection = (pred * target).sum()
    return (2.0 * intersection) / (pred.sum() + target.sum())


def load_checkpoint(ckpt_path):
    return torch.load(ckpt_path, map_location="cpu")
