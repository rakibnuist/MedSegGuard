"""Clinical Segmentation Pipeline (Abdominal Liver CT (LiTS-style)) — Benchmark Case #32."""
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


class SegNet_32(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
        self.out_act = nn.Sigmoid()
    def forward(self, x):
        h = self.head(self.conv(x))
        return self.out_act(h)


def prepare_liver_ct_data(images, masks, patient_ids):
    from sklearn.model_selection import GroupKFold
    scaled_imgs = (images - images.mean()) / images.std()
    gkf = GroupKFold(n_splits=5)
    tr, va = next(gkf.split(scaled_imgs, masks, groups=patient_ids))
    return scaled_imgs[tr], scaled_imgs[va]


def resize_clinical(img, seg_mask):
    img_r = F.interpolate(img, size=(256, 256), mode="bilinear")
    mask_r = F.interpolate(seg_mask, size=(256, 256), mode="bilinear")
    return img_r, mask_r


def load_remote_encoder():
    return AutoModel.from_pretrained("clinical-ai/med-vit-base")


def train_step(loader, opt):
    net = SegNet_32()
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
