"""Automated unit & integration test suite for MedSegGuard."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medsegguard import (
    analyze_source,
    generate_med_aibom,
    generate_med_aibom_from_source,
    render_html_report,
    render_html_string,
    RULES,
)
from medsegguard.cli import main as cli_main
from medsegguard.server import create_server

if HAS_TORCH:
    from medsegguard.dynamic_oracle import run_metamorphic_oracle, profile_green_efficiency

    class TinySegNet(nn.Module):
        def __init__(self, apply_sigmoid: bool = False):
            super().__init__()
            self.apply_sigmoid = apply_sigmoid
            self.net = nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1),
                nn.BatchNorm2d(8),
                nn.ReLU(inplace=True),
                nn.Conv2d(8, 1, 1),
            )

        def forward(self, x):
            out = self.net(x)
            return torch.sigmoid(out) if self.apply_sigmoid else out


class TestStaticRulesTruePositivesAndHardNegatives(unittest.TestCase):
    def test_msg01_patient_slice_leakage_tp_and_tn(self):
        buggy = """
from sklearn.model_selection import train_test_split
def prep(mri_slices, masks):
    X_tr, X_val, y_tr, y_val = train_test_split(mri_slices, masks, test_size=0.2)
    return X_tr, X_val
"""
        clean = """
from sklearn.model_selection import GroupKFold
def prep(mri_slices, masks, patient_ids):
    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(mri_slices, masks, groups=patient_ids):
        return mri_slices[tr_idx], mri_slices[va_idx]
"""
        self.assertIn("MSG-01", {f.rule_id for f in analyze_source(buggy, mode="full")})
        self.assertNotIn("MSG-01", {f.rule_id for f in analyze_source(clean, mode="full")})

    def test_msg02_presplit_norm_leakage_tp_and_tn(self):
        buggy = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
def prep(ct_slices, masks, patient_ids):
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(ct_slices)
    X_tr, X_val = train_test_split(X_norm, test_size=0.2)
    return X_tr, X_val
"""
        clean = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
def prep(ct_slices, masks, patient_ids):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2)
    tr, va = next(gss.split(ct_slices, masks, groups=patient_ids))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(ct_slices[tr])
    X_val = scaler.transform(ct_slices[va])
    return X_train, X_val
"""
        self.assertIn("MSG-02", {f.rule_id for f in analyze_source(buggy, mode="full")})
        self.assertNotIn("MSG-02", {f.rule_id for f in analyze_source(clean, mode="full")})

    def test_msg03_val_shuffle_tp_and_tn(self):
        buggy = """
from torch.utils.data import DataLoader
val_loader = DataLoader(val_ds, batch_size=8, shuffle=True)
"""
        clean = """
from torch.utils.data import DataLoader
train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
"""
        self.assertIn("MSG-03", {f.rule_id for f in analyze_source(buggy, mode="full")})
        self.assertNotIn("MSG-03", {f.rule_id for f in analyze_source(clean, mode="full")})

    def test_msg04_double_sigmoid_dataflow_tp_and_tn(self):
        buggy = """
import torch, torch.nn as nn
class BadUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(16, 1, 1)
        self.act = nn.Sigmoid()
    def forward(self, x):
        return self.act(self.head(x))

def step(x, mask):
    net = BadUNet()
    criterion = nn.BCEWithLogitsLoss()
    preds = net(x)
    loss = criterion(preds, mask)
    return loss
"""
        clean = """
import torch, torch.nn as nn
class GoodUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(16, 1, 1)
    def forward(self, x):
        return self.head(x)

def step(x, mask):
    net = GoodUNet()
    criterion = nn.BCEWithLogitsLoss()
    logits = net(x)
    loss = criterion(logits, mask)
    probs = torch.sigmoid(logits)  # safe: only for display/metrics
    return loss, probs
"""
        self.assertIn("MSG-04", {f.rule_id for f in analyze_source(buggy, mode="full")})
        self.assertNotIn("MSG-04", {f.rule_id for f in analyze_source(clean, mode="full")})

    def test_msg05_eval_and_nograd_tp_and_tn(self):
        buggy = """
def validate(model, loader):
    for img, mask in loader:
        out = model(img)
    return out
"""
        clean = """
import torch
def validate(model, loader):
    model.eval()
    with torch.no_grad():
        for img, mask in loader:
            out = model(img)
    return out
"""
        self.assertIn("MSG-05", {f.rule_id for f in analyze_source(buggy, mode="full")})
        self.assertNotIn("MSG-05", {f.rule_id for f in analyze_source(clean, mode="full")})

    def test_msg06_unsmoothed_dice_tp_and_tn(self):
        buggy = """
def dice_score(pred, target):
    inter = (pred * target).sum()
    return (2 * inter) / (pred.sum() + target.sum())
"""
        clean = """
def dice_score(pred, target, smooth=1e-6):
    inter = (pred * target).sum()
    return (2 * inter + smooth) / (pred.sum() + target.sum() + smooth)
"""
        self.assertIn("MSG-06", {f.rule_id for f in analyze_source(buggy, mode="full")})
        self.assertNotIn("MSG-06", {f.rule_id for f in analyze_source(clean, mode="full")})

    def test_msg07_mask_bilinear_resize_tp_and_tn(self):
        buggy = """
import torch.nn.functional as F
def resize_pair(img, mask):
    mask_r = F.interpolate(mask, size=(256, 256), mode="bilinear")
    return mask_r
"""
        clean = """
import torch.nn.functional as F
def resize_pair(img, mask):
    img_r = F.interpolate(img, size=(256, 256), mode="bilinear")
    mask_r = F.interpolate(mask, size=(256, 256), mode="nearest")
    return img_r, mask_r
"""
        self.assertIn("MSG-07", {f.rule_id for f in analyze_source(buggy, mode="full")})
        self.assertNotIn("MSG-07", {f.rule_id for f in analyze_source(clean, mode="full")})

    def test_msg09_and_msg10_supply_chain_tp_and_tn(self):
        buggy = """
import torch
from transformers import AutoModel
ckpt = torch.load("unet_brain.pt")
enc = AutoModel.from_pretrained("org/med-encoder")
"""
        clean = """
import torch
from transformers import AutoModel
# Never use torch.load without weights_only=True!
ckpt = torch.load("unet_brain.pt", map_location="cpu", weights_only=True)
enc = AutoModel.from_pretrained("org/med-encoder", revision="a1b2c3d4e5f6")
"""
        b_ids = {f.rule_id for f in analyze_source(buggy, mode="full")}
        c_ids = {f.rule_id for f in analyze_source(clean, mode="full")}
        self.assertIn("MSG-09", b_ids)
        self.assertIn("MSG-10", b_ids)
        self.assertNotIn("MSG-09", c_ids)
        self.assertNotIn("MSG-10", c_ids)

    def test_msg11_and_msg08_and_msg12_training_tp_and_tn(self):
        buggy = """
import torch, torch.nn as nn
def train_epoch(model, loader, opt):
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    for x, y in loader:
        x = x.cuda()
        y = y.cuda()
        opt.zero_grad()
        seg_err = criterion(model(x), y)
        seg_err.backward()
        opt.step()
        total_loss += seg_err
"""
        clean = """
import torch, torch.nn as nn
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
def train_epoch(model, loader, opt, scaler):
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    for x, y in loader:
        x = x.cuda()
        y = y.cuda()
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            seg_err = criterion(model(x), y)
        scaler.scale(seg_err).backward()
        scaler.step(opt)
        scaler.update()
        total_loss += seg_err.item()
"""
        b_ids = {f.rule_id for f in analyze_source(buggy, mode="full")}
        c_ids = {f.rule_id for f in analyze_source(clean, mode="full")}
        self.assertTrue({"MSG-08", "MSG-11", "MSG-12"}.issubset(b_ids))
        self.assertFalse({"MSG-08", "MSG-11", "MSG-12"} & c_ids)


class TestDynamicOracleAIBOMAndCLI(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required for live Dynamic Oracle test")
    def test_dynamic_oracle_catches_bad_sigmoid_model(self):
        good_res = run_metamorphic_oracle(TinySegNet(apply_sigmoid=False), loss_fn=nn.BCEWithLogitsLoss())
        bad_res = run_metamorphic_oracle(TinySegNet(apply_sigmoid=True), loss_fn=nn.BCEWithLogitsLoss())
        good_map = {r.check_name: r.passed for r in good_res}
        bad_map = {r.check_name: r.passed for r in bad_res}
        self.assertTrue(good_map["Logit-Loss Activation Contract (MSG-04 Oracle)"])
        self.assertFalse(bad_map["Logit-Loss Activation Contract (MSG-04 Oracle)"])
        self.assertTrue(good_map["Deterministic Inference Repeatability"])
        self.assertTrue(good_map["Gradient-Flow Liveness Across Layers"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for Green Profiler test")
    def test_green_profiler(self):
        prof = profile_green_efficiency(TinySegNet(False), input_shape=(4, 1, 64, 64), use_amp=False, iters=3)
        self.assertGreater(prof.throughput_slices_per_sec, 0.0)

    def test_cli_aibom_and_source_helpers(self):
        src = "import torch\nx = torch.load('ckpt.pt')\n"
        findings = analyze_source(src, "sample_med.py", mode="full")
        aibom = generate_med_aibom_from_source(src, "sample_med.py", findings)
        self.assertEqual(aibom["summary"]["ci_gate_status"], "FAIL")
        self.assertIn("MedAIBOM Security", render_html_string(aibom))
        with tempfile.TemporaryDirectory() as td:
            p_src = Path(td) / "sample_med.py"
            p_src.write_text(src, encoding="utf-8")
            p_json = Path(td) / "aibom.json"
            p_html = Path(td) / "report.html"
            rc = cli_main([str(p_src), "--aibom", str(p_json), "--html", str(p_html), "--fail-on-critical"])
            self.assertEqual(rc, 2)
            self.assertTrue(p_json.exists() and p_html.exists())


class TestLiveStudioHTTPServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = create_server(host="127.0.0.1", port=0, verbose=False)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_health_rules_presets_and_analyze_api(self):
        with urllib.request.urlopen(f"{self.base}/api/health") as r:
            health = json.loads(r.read().decode())
            self.assertEqual(health["status"], "ok")

        with urllib.request.urlopen(f"{self.base}/api/rules") as r:
            rules = json.loads(r.read().decode())
            self.assertEqual(len(rules), 12)

        with urllib.request.urlopen(f"{self.base}/api/presets") as r:
            presets = json.loads(r.read().decode())
            self.assertGreaterEqual(len(presets), 5)

        req_body = json.dumps({
            "filename": "demo.py",
            "mode": "full",
            "code": "import torch\nckpt = torch.load('model.pt')\n",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/api/analyze",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            payload = json.loads(r.read().decode())
            self.assertEqual(payload["aibom"]["summary"]["ci_gate_status"], "FAIL")
            self.assertIn("MSG-09", payload["mode_comparison"]["full"]["rules"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for live /api/oracle test")
    def test_live_oracle_api(self):
        req = urllib.request.Request(
            f"{self.base}/api/oracle",
            data=json.dumps({"variant": "indirect_dispatch", "run_green": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            data = json.loads(r.read().decode())
            self.assertEqual(data["overall_status"], "FAIL")
            self.assertEqual(data["total_checks"], 5)


class TestWildEmpiricalHardeningV1_1(unittest.TestCase):
    """Regression tests for the 6 real-world false-positive idioms discovered in MedSegMine-50."""

    def test_fp1_embedding_from_pretrained_is_local_tensor(self):
        src = "import torch.nn as nn\nemb_layer = nn.Embedding.from_pretrained(emb_tensor)\n"
        self.assertNotIn("MSG-10", {f.rule_id for f in analyze_source(src, mode="full")})

    def test_fp2_loss_module_forward_differentiable_sum(self):
        src = """
import torch.nn as nn
class DiceLoss(nn.Module):
    def forward(self, inputs, target):
        loss = 0.0
        for i in range(self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            loss += dice * self.weight[i]
        return loss / self.n_classes
"""
        self.assertNotIn("MSG-11", {f.rule_id for f in analyze_source(src, mode="full")})

    def test_fp3_sam_continuous_logit_upsampling_and_rebinarization(self):
        src = """
import torch.nn as nn, torch.nn.functional as F
class SamModel(nn.Module):
    def postprocess_masks(self, masks, orig_size):
        return F.interpolate(masks, size=orig_size, mode="bilinear", align_corners=False)
def eval_mask(mask_tensor, h, w):
    return F.interpolate(mask_tensor, size=(h, w), mode="bilinear") > 0.5
"""
        self.assertNotIn("MSG-07", {f.rule_id for f in analyze_source(src, "sam.py", mode="full")})

    def test_fp4_epoch_averaging_and_zero_guarded_dice(self):
        src = """
def eval_metrics(running_dice, val_loader, mask_gt, mask_pred):
    epoch_dice = running_dice / len(val_loader)
    volume_sum = mask_gt.sum() + mask_pred.sum()
    if volume_sum == 0:
        return 1.0
    return 2 * (mask_gt & mask_pred).sum() / volume_sum
"""
        self.assertNotIn("MSG-06", {f.rule_id for f in analyze_source(src, mode="full")})

    def test_fp5_private_eval_helper_smoke_test_and_monai_eval_mode(self):
        src = """
import torch
class Predictor:
    def _mirror_predict(self, x):
        return self.network(x)
def test_enc_dec():
    model = build_net()
    print(model(torch.rand(1, 1, 32, 32)).shape)
def validate_monai(model, loader):
    with eval_mode(model), torch.no_grad():
        for x, y in loader:
            out = model(x)
"""
        self.assertNotIn("MSG-05", {f.rule_id for f in analyze_source(src, mode="full")})

    def test_fp6_library_trainer_class_module_skips_msg08(self):
        src = """
class nnUNetTrainer:
    def train_step(self, loss):
        loss.backward()
"""
        self.assertNotIn("MSG-08", {f.rule_id for f in analyze_source(src, "nnUNetTrainer.py", mode="full")})


if __name__ == "__main__":
    unittest.main(verbosity=2)
