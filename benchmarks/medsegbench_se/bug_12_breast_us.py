"""Clinical Segmentation Pipeline (Breast Ultrasound (BUSI-style)) — Benchmark Case #12."""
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


class SegNet_12(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
        self.out_act = nn.Sigmoid()
    def forward(self, x):
        h = self.head(self.conv(x))
        return self.out_act(h)


def prepare_breast_us_data(ct_slices, masks):
    X_tr, X_val, y_tr, y_val = train_test_split(ct_slices, masks, test_size=0.2, random_state=7)
    return X_tr, X_val, y_tr, y_val


def load_legacy_meta(meta_pkl):
    with open(meta_pkl, "rb") as fh:
        return pickle.load(fh)


def train_step(loader, opt):
    net = SegNet_12()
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
