#!/usr/bin/env python3
"""Record line-by-line manual precision audit labels for the 80 stratified
MedSegMine-50 (v1.0) wild findings and compute exact 95% Wilson CIs.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# Ground-truth manual audit labels derived from direct inspection of all 80
# findings (AUD-001 .. AUD-080) in results/wild_fp_audit_sample_v1_0.json:
# Tuple: (label: "TP" | "FP", reason_category)
V1_0_LABELS = {
    # MSG-01: Patient-Level Slice Split Leakage (5 TP, 3 FP)
    "AUD-001": ("TP", "Random train_test_split on 2D image IDs in U-KAN val.py without patient grouping"),
    "AUD-002": ("TP", "Random train_test_split on 2D image IDs in UNeXt post_process.py"),
    "AUD-003": ("FP", "3D-Case-Split: BraTS datalist folders are already 3D patient-level cases"),
    "AUD-004": ("TP", "Random train_test_split on processed 2D slice list in Swin-Unet make_dataset_txt.py"),
    "AUD-005": ("FP", "3D-Case-Split: SegVol splits 3D CT case folders (case_name), not 2D slices"),
    "AUD-006": ("TP", "Random train_test_split on 2D image IDs in U-KAN train.py without patient grouping"),
    "AUD-007": ("TP", "Random train_test_split on 2D image IDs in UNeXt train.py"),
    "AUD-008": ("FP", "3D-Case-Split: Second split of 3D BraTS patient-level datalist in MONAI model-zoo"),
    # MSG-03: Val/Test DataLoader shuffle=True (8 TP, 0 FP)
    "AUD-009": ("TP", "KiU-Net train.py sets valloader shuffle=True"),
    "AUD-010": ("TP", "SAM-Med3D data_loader.py sets test_dataloader shuffle=True"),
    "AUD-011": ("TP", "Medical-Transformer test.py sets valloader shuffle=True"),
    "AUD-012": ("TP", "Attention-Gated-Networks sets valid_loader and test_loader shuffle=True"),
    "AUD-013": ("TP", "LViT train_model.py sets val_loader shuffle=True"),
    "AUD-014": ("TP", "Cellpose noise2self.py sets val_loader shuffle=True"),
    "AUD-015": ("TP", "KiU-Net test.py sets valloader shuffle=True"),
    "AUD-016": ("TP", "Medical-Transformer train.py sets valloader shuffle=True"),
    # MSG-05: Missing model.eval() / torch.no_grad() (3 TP, 5 FP)
    "AUD-017": ("TP", "UNet-Zoo main_small.py uses deprecated volatile=True with no model.eval()/no_grad()"),
    "AUD-018": ("FP", "Caller-Guarded-Helper: SSL4MIS test_single_case uses torch.no_grad(); caller calls eval()"),
    "AUD-019": ("TP", "vnet.pytorch test_nll uses deprecated PyTorch 0.3 volatile=True without torch.no_grad()"),
    "AUD-020": ("TP", "CaraNet Train.py test() runs model(image) loop without torch.no_grad()"),
    "AUD-021": ("FP", "Custom-Eval-Context: MONAI lr_finder._validate uses eval_mode/no_grad context"),
    "AUD-022": ("FP", "Smoke-Test-Fn: MedicalZooPytorch test_enc_dec() is an inline tensor-shape smoke test"),
    "AUD-023": ("FP", "Private-Helper: Swin-UMamba _internal_maybe_mirror_and_predict guarded by caller"),
    "AUD-024": ("FP", "Private-Helper: nnUNet _mirror_predict guarded by caller's inference_mode"),
    # MSG-06: Unsmoothed Dice/IoU Division (2 TP, 6 FP)
    "AUD-025": ("FP", "Epoch-Averaging: running_dice_val_2 / len(val_loader) is epoch averaging, not pixel Dice"),
    "AUD-026": ("FP", "Explicit-Zero-Guard: CBIM metrics.py checks volume_sum == 0 right above line 879"),
    "AUD-027": ("FP", "Upstream-Epsilon: Medical-Transformer precision & recall already add +epsilon"),
    "AUD-028": ("FP", "Explicit-Zero-Guard: Swin-UMamba checks count_nonzero(gt)==0 in if/elif above"),
    "AUD-029": ("FP", "Non-Empty-Instance-Guard: MONAI panoptic_quality skips pred_id==0 empty masks"),
    "AUD-030": ("TP", "Self-supervised-Fewshot util/metric.py computes unsmoothed 2*tp/(2*tp+fp+fn)"),
    "AUD-031": ("FP", "Surface-Distance-Len: surface_dice divides by surface element count numel_a"),
    "AUD-032": ("TP", "SSL4MIS dataloaders/utils.py divides sum(iou)/len(iou) which crashes with 0-div when all classes empty"),
    # MSG-07: Bilinear Mask Resize (3 TP, 5 FP)
    "AUD-033": ("FP", "SAM-Logit-Upsample: SegVol mask_postprocessing bilinearly upsamples continuous logits"),
    "AUD-034": ("TP", "SSL4MIS dataset.py calls default bilinear self.resize(label) on uint8 segmentation label"),
    "AUD-035": ("FP", "SAM-Logit-Upsample: SAM-Med3D sam.py postprocess_masks upsamples continuous logits"),
    "AUD-036": ("TP", "LViT Load_Dataset.py calls cv2.resize(mask) without INTER_NEAREST"),
    "AUD-037": ("FP", "SAM-Logit-Upsample: MedSAM2 converts masks to continuous -10/+10 logits before bilinear resize"),
    "AUD-038": ("FP", "Immediate-Binarization: MedSAM3 immediately thresholds bilinear binary mask with > 0.5"),
    "AUD-039": ("TP", "Self-supervised-Fewshot resizes binary_masks with mode='bilinear' without re-binarizing"),
    "AUD-040": ("FP", "SAM-Logit-Upsample: SAMed sam.py upsamples continuous mask logits before thresholding"),
    # MSG-08: Missing Seed Pinning (1 TP, 7 FP)
    "AUD-041": ("FP", "Library-Trainer-Module: 3DUnetCNN training_utils.py is a helper module; CLI seeds"),
    "AUD-042": ("FP", "Library-Trainer-Module: CoTr nnUNetTrainer subclass; CLI entrypoint manages seeds"),
    "AUD-043": ("FP", "Library-Trainer-Module: VM-UNet engine.py helper module; train.py sets seeds"),
    "AUD-044": ("FP", "Library-Trainer-Module: STU-Net nnUNetTrainer.py class module"),
    "AUD-045": ("TP", "CaraNet Train.py standalone training script lacks torch.manual_seed pinning"),
    "AUD-046": ("FP", "Library-Trainer-Module: SAMed trainer.py imported by train.py which pins seeds"),
    "AUD-047": ("FP", "Library-Trainer-Module: MedSAM3 trainer.py class module"),
    "AUD-048": ("FP", "Library-Trainer-Module: UNetPlusPlus nnUNetTrainerV2_DP.py class module"),
    # MSG-09: Unsafe Deserialization CWE-502 (8 TP, 0 FP)
    "AUD-049": ("TP", "Cellpose vit.py calls torch.load() without weights_only=True"),
    "AUD-050": ("TP", "SAM-Med3D train.py explicitly passes weights_only=False to torch.load()"),
    "AUD-051": ("TP", "SegMamba monai/bundle/scripts.py calls bare torch.load(ckpt_file_)"),
    "AUD-052": ("TP", "LViT train_model.py calls torch.load() without weights_only=True"),
    "AUD-053": ("TP", "STU-Net predict_from_raw_data.py calls torch.load() without weights_only=True"),
    "AUD-054": ("TP", "Microsoft InnerEye activation_maps.py calls bare torch.load(checkpoint_path)"),
    "AUD-055": ("TP", "UNet-Zoo main_bdclstm.py calls bare torch.load(UNET_MODEL_FILE)"),
    "AUD-056": ("TP", "MedSAM3 train_lora.py calls torch.load() without weights_only=True"),
    # MSG-10: Unpinned Remote Weights CWE-494 (6 TP, 2 FP)
    "AUD-057": ("TP", "MedSAM3 train_sam3_lora.py calls Sam3Processor.from_pretrained() without revision SHA"),
    "AUD-058": ("FP", "Local-Tensor-Embedding: nn.Embedding.from_pretrained(emb) initializes from local tensor"),
    "AUD-059": ("TP", "MONAI perceptual.py calls torch.hub.load('...:main', trust_repo=True) unpinned"),
    "AUD-060": ("TP", "SegMamba perceptual.py disables hub fork validation & calls unpinned torch.hub.load()"),
    "AUD-061": ("TP", "SegVol network/model.py calls AutoTokenizer.from_pretrained(clip_ckpt) unpinned"),
    "AUD-062": ("TP", "MedSAM3 inference.py calls Sam3Processor.from_pretrained() unpinned"),
    "AUD-063": ("FP", "Local-Tensor-Embedding: nn.Embedding.from_pretrained(emb) initializes from local tensor"),
    "AUD-064": ("TP", "MONAI transchex.py calls MultiModal.from_pretrained() without immutable revision"),
    # MSG-11: Autograd Graph Memory Leak (0 TP, 8 FP)
    "AUD-065": ("FP", "Loss-Module-Forward: sam3_loss.py sums differentiable auxiliary losses inside forward()"),
    "AUD-066": ("FP", "Single-Step-Loss-Sum: Cellpose train.py adds loss += loss3 before immediate loss.item()"),
    "AUD-067": ("FP", "Loss-Module-Forward: TransUNet DiceLoss.forward sums classwise losses for backprop"),
    "AUD-068": ("FP", "Loss-Module-Forward: MedSAM2 loss_fns.py aggregates differentiable loss dict inside module"),
    "AUD-069": ("FP", "Loss-Module-Forward: VM-UNet DiceLoss.forward sums classwise losses for backprop"),
    "AUD-070": ("FP", "Loss-Module-Forward: EMCAD DiceLoss.forward sums classwise losses for backprop"),
    "AUD-071": ("FP", "Loss-Module-Forward: Pytorch-Medical-Segmentation DiceLoss.forward sums classwise losses"),
    "AUD-072": ("FP", "Loss-Module-Forward: SAMed DiceLoss.forward sums classwise losses for backprop"),
    # MSG-12: FP32-Only CUDA Training Loop (8 TP, 0 FP)
    "AUD-073": ("TP", "SAMed trainer.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-074": ("TP", "LightM-UNet nnUNetTrainerSwinUNETR.py overrides train_step without AMP autocast"),
    "AUD-075": ("TP", "vnet.pytorch train.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-076": ("TP", "Min_Max_Similarity train_mms.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-077": ("TP", "UNeXt-pytorch train.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-078": ("TP", "EMCAD trainer.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-079": ("TP", "PraNet MyTrain.py runs CUDA backward loop in FP32 without autocast"),
    "AUD-080": ("TP", "Swin-Unet trainer.py runs CUDA backward loop in FP32 without autocast"),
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
    src = RESULTS_DIR / "wild_fp_audit_sample_v1_0.json"
    items = json.loads(src.read_text(encoding="utf-8"))
    by_rule = defaultdict(lambda: {"tp": 0, "fp": 0})
    fp_taxonomy = Counter()

    for it in items:
        lbl, reason = V1_0_LABELS[it["sample_id"]]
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
        }

    out = {
        "tag": "v1_0",
        "total_audited": total_n,
        "total_tp": total_tp,
        "total_fp": total_n - total_tp,
        "overall_precision": round(total_tp / total_n, 4),
        "wilson_95_ci": [ci_lo, ci_hi],
        "fp_root_cause_taxonomy": dict(fp_taxonomy.most_common()),
        "per_rule_precision": per_rule_summary,
        "labeled_samples": items,
    }
    out_p = RESULTS_DIR / "wild_fp_audit_labeled_v1_0.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved labeled v1.0 audit ({total_tp}/{total_n} TP = {total_tp/total_n*100:.1f}%, 95% CI [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]) -> {out_p}")
    for rid, d in per_rule_summary.items():
        print(f"  {rid}: {d['tp']}/{d['n']} ({d['precision']*100:5.1f}%)")


if __name__ == "__main__":
    main()
