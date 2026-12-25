"""Clinical Segmentation Pipeline (Colon Polyp Endoscopy (Kvasir-style)) — Benchmark Case #34."""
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


def _post_op(fn, tensor):
    return fn(tensor)

class IndirectActUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)
        self.ops = [torch.sigmoid]
    def forward(self, x):
        return _post_op(self.ops[0], self.conv(x))


def prepare_colon_polyp_data(ct_slices, masks):
    X_tr, X_val, y_tr, y_val = train_test_split(ct_slices, masks, test_size=0.2, random_state=7)
    return X_tr, X_val, y_tr, y_val


def compute_dice(pred, target):
    intersection = (pred * target).sum()
    return (2.0 * intersection) / (pred.sum() + target.sum())


def train_step(loader, opt):
    net = IndirectActUNet()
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
        epoch_loss += loss
    return epoch_loss, loss_history
