"""Clean Clinical Segmentation Pipeline (Colon Polyp Endoscopy (Kvasir-style)) — Control #10."""
import hashlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True


def verify_sha256(path, expected):
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert digest == expected


def load_model(local_ckpt):
    verify_sha256(local_ckpt, "deadbeef")
    model = torch.hub.load("pytorch/vision", "fcn_resnet50", pretrained=True)
    return model


def split_and_norm(ct_images, masks, subject_ids):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, va = next(gss.split(ct_images, masks, groups=subject_ids))
    X_train, X_val = ct_images[tr], ct_images[va]
    mu, sigma = X_train.mean(), X_train.std() + 1e-6
    return (X_train - mu) / sigma, (X_val - mu) / sigma


def safe_iou(pred, target):
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return inter / union.clamp(min=1e-6)


def train_cpu_step(model, loader, opt):
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    for imgs, masks in loader:
        opt.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks.long())
        loss.backward()
        opt.step()
        running_loss += loss.detach().item()
    return running_loss
