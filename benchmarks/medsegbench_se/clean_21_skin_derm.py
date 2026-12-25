"""Clean Clinical Segmentation Pipeline (Skin Lesion Dermoscopy (ISIC-style)) — Control #21."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.transforms import InterpolationMode, Resize
from transformers import AutoModel
from torch.utils.data import DataLoader

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True


def load_verified_backbone():
    # Pinned immutable SHA revision prevents upstream weight tampering
    return AutoModel.from_pretrained("med-vision/seg-encoder", revision="c9a4b7e2f103")


def split_patients(mri_slices, labels, patient_ids):
    sgkf = StratifiedGroupKFold(n_splits=5)
    tr, va = next(sgkf.split(mri_slices, labels, groups=patient_ids))
    return mri_slices[tr], mri_slices[va]


def build_transforms():
    img_resize = Resize((256, 256), interpolation=InterpolationMode.BILINEAR)
    mask_resize = Resize((256, 256), interpolation=InterpolationMode.NEAREST)
    return img_resize, mask_resize


@torch.no_grad()
def evaluate_clinical(model, test_ds):
    model.eval()
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    total_dice = 0.0
    for img, gt in test_loader:
        logits = model(img)
        pred = (torch.sigmoid(logits) > 0.5).float()
        inter = (pred * gt).sum()
        dice = (2 * inter + 1e-5) / (pred.sum() + gt.sum() + 1e-5)
        total_dice += float(dice.item())
    return total_dice / max(1, len(test_loader))
