"""Clinical Segmentation Pipeline (Retinal Vessel Fundus (DRIVE-style)) — Benchmark Case #35."""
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


class SegNet_35(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
    def forward(self, x):
        return self.head(self.conv(x))


def _global_stats(arr):
    return arr.mean(), arr.std()

def prepare_norm_split(images, masks, patient_ids):
    mu, sd = _global_stats(images)
    scaled = (images - mu) / (sd + 1e-6)
    from sklearn.model_selection import GroupKFold
    tr, va = next(GroupKFold(n_splits=5).split(scaled, masks, groups=patient_ids))
    return scaled[tr], scaled[va]


def load_checkpoint(ckpt_path):
    return torch.load(ckpt_path, map_location="cpu")


def validate_model(model, val_loader):
    preds = []
    for img, _ in val_loader:
        out = model(img)
        preds.append(out)
    return preds


def train_step(loader, opt):
    net = SegNet_35()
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
