"""Clean Clinical Segmentation Pipeline (Colon Polyp Endoscopy (Kvasir-style)) — Control #16.
Note: Avoid naive train_test_split() or unguarded torch.load() or pre-split fit_transform().
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True


class CleanUNet_16(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU())
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        return self.head(self.enc(x))


def prepare_colon_polyp_splits(slices, masks, patient_ids):
    gkf = GroupKFold(n_splits=5)
    tr_idx, va_idx = next(gkf.split(slices, masks, groups=patient_ids))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(slices[tr_idx])
    X_val = scaler.transform(slices[va_idx])
    return X_train, X_val, masks[tr_idx], masks[va_idx]


def resize_sample(img, mask):
    img_r = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
    mask_r = F.interpolate(mask, size=(256, 256), mode="nearest")
    return img_r, mask_r


def dice_metric(preds, target, smooth=1e-6):
    inter = (preds * target).sum()
    return (2.0 * inter + smooth) / (preds.sum() + target.sum() + smooth)


def train_and_eval(train_ds, val_ds, ckpt_path):
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    model = CleanUNet_16().cuda()
    state = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    model.load_state_dict(state)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    total_loss = 0.0
    for imgs, masks in train_loader:
        imgs, masks = imgs.cuda(), masks.cuda()
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            logits = model(imgs)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total_loss += loss.item()
        probs_vis = torch.sigmoid(logits.detach())
    return total_loss, val_loader, probs_vis


def validate_epoch(model, val_loader):
    model.eval()
    scores = []
    with torch.no_grad():
        for imgs, masks in val_loader:
            logits = model(imgs.cuda())
            probs = torch.sigmoid(logits)
            scores.append(dice_metric((probs > 0.5).float(), masks.cuda()).item())
    return float(np.mean(scores))
