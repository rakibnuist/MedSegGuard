"""Clean Clinical Segmentation Pipeline (Skin Lesion Dermoscopy (ISIC-style)) — Control #03."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True


def split_by_patient(volume_slices, mask_slices, case_ids):
    unique_cases = np.unique(case_ids)
    val_cases = set(unique_cases[: len(unique_cases) // 5])
    tr_mask = np.array([c not in val_cases for c in case_ids])
    return volume_slices[tr_mask], volume_slices[~tr_mask]


def predict_volume(unet, test_ds, ckpt_file):
    weights = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    unet.load_state_dict(weights)
    unet.eval()
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    outs = []
    with torch.inference_mode():
        for x, _ in test_loader:
            outs.append(torch.sigmoid(unet(x)))
    return outs
