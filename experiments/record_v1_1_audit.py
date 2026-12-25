#!/usr/bin/env python3
"""Record line-by-line manual precision audit labels for the 80 stratified
MedSegMine-50 (v1.1) wild findings and compute Fisher exact comparison vs v1.0.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

V1_1_LABELS = {
    # MSG-01 (5 TP, 3 FP)
    "AUD-001": ("TP", "Random train_test_split on 2D image IDs in U-KAN val.py without patient grouping"),
    "AUD-002": ("TP", "Random train_test_split on 2D image IDs in UNeXt post_process.py"),
    "AUD-003": ("FP", "3D-Case-Split: BraTS datalist folders are already 3D patient-level cases"),
    "AUD-004": ("TP", "Random train_test_split on processed 2D slice list in Swin-Unet make_dataset_txt.py"),
    "AUD-005": ("FP", "3D-Case-Split: SegVol splits 3D CT case folders (case_name), not 2D slices"),
    "AUD-006": ("TP", "Random train_test_split on 2D image IDs in U-KAN train.py without patient grouping"),
    "AUD-007": ("TP", "Random train_test_split on 2D image IDs in UNeXt train.py"),
    "AUD-008": ("FP", "3D-Case-Split: Second split of 3D BraTS patient-level datalist in MONAI model-zoo"),
    # MSG-03 (8 TP, 0 FP)
    "AUD-009": ("TP", "KiU-Net train.py sets valloader shuffle=True"),
    "AUD-010": ("TP", "SAM-Med3D data_loader.py sets test_dataloader shuffle=True"),
    "AUD-011": ("TP", "Medical-Transformer test.py sets valloader shuffle=True"),
    "AUD-012": ("TP", "Attention-Gated-Networks sets valid_loader and test_loader shuffle=True"),
    "AUD-013": ("TP", "LViT train_model.py sets val_loader shuffle=True"),
    "AUD-014": ("TP", "Cellpose noise2self.py sets val_loader shuffle=True"),
    "AUD-015": ("TP", "KiU-Net test.py sets valloader shuffle=True"),
    "AUD-016": ("TP", "Medical-Transformer train.py sets valloader shuffle=True"),
    # MSG-05 (6 TP, 2 FP)
    "AUD-017": ("TP", "KiU-Net BRATS/predict_kiunet.py validate() omits torch.no_grad()"),
    "AUD-018": ("FP", "Caller-Guarded-Helper: SSL4MIS val_3D.py test_single_case uses torch.no_grad(); caller sets eval()"),
    "AUD-019": ("TP", "CaraNet Train.py test() runs model(image) loop without torch.no_grad()"),
    "AUD-020": ("TP", "MedSAM3 compare_lora_base.py inference omits torch.no_grad()"),
    "AUD-021": ("TP", "FewShot_GAN-Unet3D supervised_baseline.py test loop runs self.net(patches) without torch.no_grad()"),
    "AUD-022": ("TP", "vnet.pytorch train.py test_nll uses deprecated PyTorch 0.3 volatile=True without torch.no_grad()"),
    "AUD-023": ("TP", "UNet-Zoo main_small.py test() omits both model.eval() and torch.no_grad()"),
    "AUD-024": ("FP", "Caller-Guarded-Helper: SSL4MIS val_urpc_util.py test_single_case uses torch.no_grad(); caller sets eval()"),
    # MSG-06 (7 TP, 1 FP)
    "AUD-025": ("TP", "STU-Net nnUNet-1.7.1 surface_dice.py divides by numel_b without empty-mask zero guard"),
    "AUD-026": ("TP", "Swin-UMamba SurfaceDice.py divides (overlap_gt+overlap_pred)/(sum+sum) without eps guard"),
    "AUD-027": ("FP", "Batch-Averaging: SegVol utils/loss.py divides dice_loss.sum() by batch dim dice_loss.shape[0]"),
    "AUD-028": ("TP", "CoTr nnUNet surface_dice.py divides by numel_a without empty-mask zero guard"),
    "AUD-029": ("TP", "KiU-Net LiTS calculate_metrics.py returns intersection/union with zero eps guard"),
    "AUD-030": ("TP", "MedNeXt surface_dice.py divides by numel_a without empty-mask zero guard"),
    "AUD-031": ("TP", "Cellpose metrics.py computes overlap.sum()/union without zero-union guard"),
    "AUD-032": ("TP", "UNETR++ surface_dice.py divides by numel_b without empty-mask zero guard"),
    # MSG-07 (6 TP, 2 FP)
    "AUD-033": ("FP", "Logit-Prediction-Upsample: DinoUNet inference.py upsamples slide_inference() continuous logits"),
    "AUD-034": ("TP", "MedSAM3 loss_fns.py bilinearly downsamples ground-truth targets['masks'] without nearest mode"),
    "AUD-035": ("TP", "SSL4MIS dataset.py calls default bilinear self.resize(label) on uint8 segmentation label"),
    "AUD-036": ("TP", "SegVol data_utils.py applies default bilinear MONAI Resize to discrete pseudo_seg_array"),
    "AUD-037": ("TP", "UNet-Zoo data.py calls PIL mask.resize() without Image.NEAREST"),
    "AUD-038": ("TP", "LViT Load_Dataset.py calls cv2.resize(mask) without cv2.INTER_NEAREST"),
    "AUD-039": ("TP", "MedSAM2 transforms.py resizes discrete obj.segment using InterpolationMode.BILINEAR"),
    "AUD-040": ("FP", "Logit-Prediction-Upsample: MedSAM3 loss_fns.py bilinearly resizes continuous src_masks predictions"),
    # MSG-08 (6 TP, 2 FP)
    "AUD-041": ("TP", "Min_Max_Similarity train_mms.py standalone training script lacks torch.manual_seed"),
    "AUD-042": ("TP", "DinoUNet eval/linear.py training entrypoint lacks deterministic seed pinning"),
    "AUD-043": ("FP", "Inline-Main-SmokeTest: STU-Net generic_modular_residual_UNet.py runs dummy_input backward in __main__"),
    "AUD-044": ("TP", "MONAI model-zoo pancreas_ct_dints search.py training script omits torch.manual_seed"),
    "AUD-045": ("TP", "Multi-Scale-Attention src/main.py standalone training entrypoint omits torch.manual_seed"),
    "AUD-046": ("TP", "Cellpose cellpose/train.py training pipeline lacks deterministic seed pinning"),
    "AUD-047": ("TP", "KiU-Net train.py standalone training script lacks torch.manual_seed"),
    "AUD-048": ("FP", "Callback-Module: InnerEye ssl_online_evaluator.py is a PyTorch Lightning callback module"),
    # MSG-09 (8 TP, 0 FP)
    "AUD-049": ("TP", "LViT train_model.py calls torch.load() without weights_only=True"),
    "AUD-050": ("TP", "CoTr model_restore.py calls torch.load() without weights_only=True"),
    "AUD-051": ("TP", "vnet.pytorch train.py calls bare torch.load(args.resume)"),
    "AUD-052": ("TP", "VM-UNet vmunet.py calls bare torch.load(self.load_ckpt_path)"),
    "AUD-053": ("TP", "FewShot_GAN-Unet3D normal_gan.py calls bare torch.load(filename)"),
    "AUD-054": ("TP", "TransBTS train.py calls torch.load() without weights_only=True"),
    "AUD-055": ("TP", "U-KAN Diffusion/Train.py calls torch.load() without weights_only=True"),
    "AUD-056": ("TP", "MONAI model-zoo export_to_onnx.py calls torch.load() without weights_only=True"),
    # MSG-10 (8 TP, 0 FP)
    "AUD-057": ("TP", "SegVol network/model.py calls AutoTokenizer.from_pretrained(clip_ckpt) without revision SHA"),
    "AUD-058": ("TP", "MONAI perceptual.py calls torch.hub.load('...:main', trust_repo=True) unpinned"),
    "AUD-059": ("TP", "SegMamba monai/transchex.py calls MultiModal.from_pretrained() without immutable revision"),
    "AUD-060": ("TP", "MedSAM3 inference.py calls Sam3Processor.from_pretrained() without revision SHA"),
    "AUD-061": ("TP", "MONAI transchex.py calls MultiModal.from_pretrained() without immutable revision"),
    "AUD-062": ("TP", "SegMamba benchmark_generation_mamba_simple.py calls MambaLMHeadModel.from_pretrained() unpinned"),
    "AUD-063": ("TP", "MedSAM3 train_sam3_lora.py calls Sam3Processor.from_pretrained() without revision SHA"),
    "AUD-064": ("TP", "MONAI perceptual.py radimagenet calls torch.hub.load('...:main', trust_repo=True) unpinned"),
    # MSG-11 (4 TP, 4 FP)
    "AUD-065": ("FP", "Prior-Detach-Reassign: Self-supervised-Fewshot detaches query_loss on line 147 before += on line 152"),
    "AUD-066": ("FP", "Multi-Click-Backprop-Sum: SAM-Med3D accumulates return_loss across clicks before returning for backprop"),
    "AUD-067": ("TP", "MedSAM3 train_sam3_lora.py accumulates attached loss tensor across gradient-accumulation steps"),
    "AUD-068": ("FP", "Multi-Head-DeepSupervision: EMCAD trainer.py sums deep-supervision outputs into loss before loss.backward()"),
    "AUD-069": ("FP", "Legacy-Data-Index: vnet.pytorch extracts scalar via deprecated .data[0] on line 354 before +="),
    "AUD-070": ("TP", "SegVol train.py accumulates epoch_loss += loss_step_avg inside epoch loop"),
    "AUD-071": ("TP", "LViT Train_one_epoch.py accumulates attached out_loss into loss_sum without .item()/.detach()"),
    "AUD-072": ("TP", "SegVol train.py accumulates epoch_ssl_loss += ssl_loss_step_avg inside epoch loop"),
    # MSG-12 (7 TP, 1 FP)
    "AUD-073": ("TP", "SegMamba trainer_fp32.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-074": ("TP", "Multi-Scale-Attention src/main.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-075": ("TP", "LViT Train_one_epoch.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-076": ("TP", "Medical-Transformer train.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-077": ("TP", "DinoUNet eval/linear.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-078": ("FP", "Inline-Main-SmokeTest: STU-Net generic_modular_UNet.py runs dummy_gt backward in __main__ graph dump"),
    "AUD-079": ("TP", "Swin-Unet trainer.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-080": ("TP", "Cellpose noise2self.py runs CUDA backward loop in FP32 without autocast"),
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def main() -> None:
    src = RESULTS_DIR / "wild_fp_audit_sample_v1_1.json"
    items = json.loads(src.read_text(encoding="utf-8"))
    by_rule = defaultdict(lambda: {"tp": 0, "fp": 0})
    fp_taxonomy = Counter()

    for it in items:
        lbl, reason = V1_1_LABELS[it["sample_id"]]
        it["manual_label"] = lbl
        it["fp_reason"] = reason
        if lbl == "TP":
            by_rule[it["rule_id"]]["tp"] += 1
        else:
            by_rule[it["rule_id"]]["fp"] += 1
            fp_taxonomy[reason.split(":")[0]] += 1

    total_tp = sum(v["tp"] for v in by_rule.values())
    total_n = len(items)
    ci_lo, ci_hi = wilson_ci(total_tp, total_n)

    v10 = json.loads((RESULTS_DIR / "wild_fp_audit_labeled_v1_0.json").read_text(encoding="utf-8"))
    _, p_fisher = fisher_exact([[total_tp, total_n - total_tp], [v10["total_tp"], v10["total_fp"]]])

    per_rule_summary = {}
    for rid in sorted(by_rule.keys()):
        tp = by_rule[rid]["tp"]
        fp = by_rule[rid]["fp"]
        n = tp + fp
        lo, hi = wilson_ci(tp, n)
        per_rule_summary[rid] = {
            "tp": tp, "fp": fp, "n": n,
            "precision": round(tp / n, 4),
            "wilson_95_ci": [lo, hi],
            "v1_0_precision": v10["per_rule_precision"][rid]["precision"],
            "delta_pp": round((tp / n - v10["per_rule_precision"][rid]["precision"]) * 100.0, 1),
        }

    out = {
        "tag": "v1_1",
        "total_audited": total_n,
        "total_tp": total_tp,
        "total_fp": total_n - total_tp,
        "overall_precision": round(total_tp / total_n, 4),
        "wilson_95_ci": [ci_lo, ci_hi],
        "comparison_vs_v1_0": {
            "v1_0_tp": v10["total_tp"],
            "v1_0_precision": v10["overall_precision"],
            "precision_gain_pp": round((total_tp / total_n - v10["overall_precision"]) * 100.0, 1),
            "fisher_exact_p": float(p_fisher),
        },
        "residual_fp_taxonomy": dict(fp_taxonomy.most_common()),
        "per_rule_precision": per_rule_summary,
        "labeled_samples": items,
    }
    out_p = RESULTS_DIR / "wild_fp_audit_labeled_v1_1.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved labeled v1.1 audit ({total_tp}/{total_n} TP = {total_tp/total_n*100:.1f}%, 95% CI [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%])")
    print(f"Precision improvement vs v1.0: +{out['comparison_vs_v1_0']['precision_gain_pp']} pp (Fisher exact p = {p_fisher:.5f})")
    for rid, d in per_rule_summary.items():
        print(f"  {rid}: {d['tp']}/{d['n']} ({d['precision']*100:5.1f}%)  [v1.0: {d['v1_0_precision']*100:5.1f}%, delta: {d['delta_pp']:+5.1f} pp]")


if __name__ == "__main__":
    main()
