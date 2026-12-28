# MedSegMine-50: Large-Scale Empirical GitHub Mining Study of Silent Clinical-AI Defects in Open-Source Medical Image Segmentation

- **Author:** Abdullah Al Rakib (杜广志), PhD Researcher (ID: `202651200012`)
- **Affiliation:** School of Computer Science & School of Software, Nanjing University of Information Science & Technology (NUIST), Nanjing, China
- **Tool Version Evaluated:** `MedSegGuard v1.0` (initial deployment) → `MedSegGuard v1.1` (empirically hardened)
- **Live Interactive Explorer:** https://rakibnuist.github.io/MedSegGuard/
- **Replication Scripts & Raw Data:**
  - Discovery & cloning: [`experiments/mine_github_medseg.py`](../experiments/mine_github_medseg.py)
  - Audit & statistics: [`experiments/analyze_mined_corpus.py`](../experiments/analyze_mined_corpus.py)
  - Pinned 50-repo SHA manifest: [`results/github_mining_manifest.json`](../results/github_mining_manifest.json)
  - Per-repo CSV dataset (`v1.1`): [`results/github_mining_repos_v1_1.csv`](../results/github_mining_repos_v1_1.csv)
  - Labeled manual precision audits (`N=160` total across `v1.0` & `v1.1`): [`results/wild_fp_audit_labeled_v1_0.json`](../results/wild_fp_audit_labeled_v1_0.json), [`results/wild_fp_audit_labeled_v1_1.json`](../results/wild_fp_audit_labeled_v1_1.json)

---

## 1. Study Design & Strict Corpus Construction (MedSegMine-50)

To move beyond synthetic benchmarks and measure the true prevalence of silent clinical-AI software defects in published medical imaging software, we constructed **MedSegMine-50** following strict MSR/ICSE construct-validity criteria:

1. **Metadata-Scoped Search (Zero README Contamination):** Queried the public GitHub Search API across 6 domain queries restricted strictly to repository `name`, `description`, and `topic:medical-image-segmentation` (`language:Python`, `fork:false`, `stars >= 50`).
2. **Word-Boundary Domain Gate:** Required both a word-boundary clinical imaging term (`medical`, `biomedical`, `mri`, `\bct\b`, `brats`, `polyp`, `nnunet`, `monai`, `medsam`, `pathology`, `ultrasound`, etc.) and a segmentation term (`seg`, `unet`, `mamba`, `mask`, `vnet`, etc.)—explicitly rejecting generic computer-vision repos that match `"ct"` inside `"object"` or `"detect"`.
3. **Executable PyTorch Verification & Commit Pinning:** Shallow-cloned the top 50 verified repositories importing `torch`, pinned exact `HEAD` commit SHAs, and excluded test/docs directories (`1,421` test files skipped) to audit strictly **production source code**.

### Corpus Scale & Parser Reliability

| Corpus Metric | Measured Value |
| :--- | :--- |
| **Repositories Audited** | **50** flagship PyTorch medical segmentation repos (e.g., `MIC-DKFZ/nnUNet`, `Project-MONAI/MONAI`, `TotalSegmentator`, `TransUNet`, `Swin-Unet`, `SSL4MIS`, `UNet++`, `Cellpose`, `MedSAM2`, `MedSAM3`, `SegMamba`, `MedNeXt`, `SAM-Med3D`, `InnerEye`, `PraNet`, `U-KAN`, `VM-UNet`, `STU-Net`, `SegVol`, `MOOSE`) |
| **Combined Popularity** | **66,264 GitHub Stars** (Median `577`, Range `333`–`9,196`) |
| **Production Code Audited** | **5,023 Python files · 988,371 Lines of Code (~1M LOC)** |
| **Execution Throughput (`v1.1`)** | **34.18 seconds total (`28,919 LOC/s`)** |
| **Parser / Analyzer Crashes** | **0 crashes · 0 syntax errors skipped** |

---

## 2. RQ-M1: Real-World Defect Prevalence (`MedSegGuard v1.1`)

Across 50 flagship repositories (`988,371` LOC), **46 of 50 repositories (92.0%) fail the clinical CI/CD gate** due to at least one `CRITICAL` or `HIGH` finding—driven overwhelmingly by unsafe checkpoint deserialization (`MSG-09`). Only 3 repositories (`JunMa11/SegLossOdyssey`, `JJGO/UniverSeg`, `ENHANCE-PET/MOOSE`) achieved **zero findings** across all 12 rules.

![Figure 5: Prevalence and Temporal Shift](../figures/fig5_github_mining_prevalence.png)

| Rule ID | Severity | Defect Category | Repos Affected (`v1.1`) | Instances (`v1.0 → v1.1`) | Audited Wild Precision (`v1.1`, `n=8`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **MSG-09** | CRITICAL | Unsafe `torch.load` / `pickle.load` (CWE-502 RCE) | **46 / 50 (92.0%)** | `307 → 307` | **100.0%** (`8/8`) |
| **MSG-12** | LOW | FP32-Only CUDA Training Loop (Missing AMP) | **35 / 50 (70.0%)** | `88 → 83` (`−5.7%`) | **87.5%** (`7/8`) |
| **MSG-08** | MEDIUM | Non-Deterministic Training Pipeline (No Seed) | **29 / 50 (58.0%)** | `132 → 68` (`−48.5%`) | **75.0%** (`6/8`) |
| **MSG-06** | MEDIUM | Unsmoothed Dice/IoU Division-by-Zero | **14 / 50 (28.0%)** | `119 → 47` (`−60.5%`) | **87.5%** (`7/8`) |
| **MSG-05** | HIGH | Missing `model.eval()` / `torch.no_grad()` | **7 / 50 (14.0%)** | `25 → 15` (`−40.0%`) | **75.0%** (`6/8`) |
| **MSG-07** | HIGH | Bilinear Interpolation on Discrete Masks | **7 / 50 (14.0%)** | `102 → 14` (`−86.3%`) | **75.0%** (`6/8`) |
| **MSG-11** | HIGH | Autograd Graph Memory Leak (`+= loss`) | **7 / 50 (14.0%)** | `29 → 11` (`−62.1%`) | **50.0%** (`4/8`) |
| **MSG-03** | MEDIUM | Validation/Test DataLoader `shuffle=True` | **6 / 50 (12.0%)** | `9 → 9` | **100.0%** (`8/8`) |
| **MSG-01** | CRITICAL | Random Slice Split Without Patient Grouping | **5 / 50 (10.0%)** | `14 → 14` | **62.5%** (`5/8`) |
| **MSG-10** | HIGH | Unpinned Remote Hub / HF Weight Loading | **4 / 50 (8.0%)** | `21 → 16` (`−23.8%`) | **100.0%** (`8/8`) |
| **MSG-02** | HIGH | Pre-Split Normalization Statistics Leakage | `0 / 50 (0.0%)` | `0 → 0` | — |
| **MSG-04** | CRITICAL | Double-Sigmoid Into Logit Loss | `0 / 50 (0.0%)` | `0 → 0` | — |
| **TOTAL** | — | **All 12 Rules** | **46 / 50 CI FAIL** | **`846 → 584` (`−31.0%`)** | **81.2% (`65/80`, 95% CI `[71.3%, 88.3%]`)** |

---

## 3. RQ-M2 & RQ-M3: Statistical Findings (Popularity, Scale & Temporal Drift)

1. **Popularity Does NOT Protect Against Clinical-AI Defects:**
   - Spearman rank correlation between **GitHub Stars** and **Defect Density (findings/kLOC)** is weak and non-significant ($\rho = -0.154, p = 0.287$), and similarly non-significant for total critical defects ($\rho = -0.194, p = 0.176$).
   - Top-quartile flagship repositories ($\ge 1,168$ stars, median `0.662` findings/kLOC) do not significantly outperform remaining repositories (median `1.044` findings/kLOC; Mann–Whitney $U = 174.0, p = 0.144$).
   - Instead, raw defect volume scales strongly with codebase size ($\rho = +0.632, p = 8.50 \times 10^{-7}$).
2. **Legacy Era ($\le 2022$, $n=34$) vs. Modern Foundation-Model Era ($2023\text{–}2026$, $n=16$):**
   - **CWE-502 (`MSG-09`) has NOT improved:** `91.2%` of legacy repos vs. **`93.8%`** of modern 2023–2026 SAM/Mamba/Foundation repos still call `torch.load()` without `weights_only=True` (some even explicitly pass `weights_only=False` to bypass PyTorch 2.6's new secure default!).
   - **Unpinned Remote Hub/HF Supply-Chain Exposure (`MSG-10`) jumped 6.5×:** Rising from `2.9%` in legacy repos to **`18.8%`** in 2023–2026 foundation-model repos (Fisher's exact $p = 0.091$), driven by unpinned `from_pretrained()` calls to Hugging Face and `torch.hub.load(..., trust_repo=True)`.
   - **AMP Adoption (`MSG-12`) shows only modest improvement:** `73.5%` legacy vs. `62.5%` modern repos still contain FP32-only CUDA training loops ($p = 0.514$).

---

## 4. RQ-M4: Controlled-to-Wild Gap & Iterative Empirical Hardening (`v1.0 → v1.1`)

A central methodological finding of **MedSegMine-50** is that **near-perfect accuracy on a synthetic benchmark (`1.000` Precision / `0.986` MCC on `MedSegBench-SE`) does not automatically translate to wild production codebases**.

Our manual inspection of 80 stratified `v1.0` wild alerts uncovered **6 concrete real-world false-positive idioms** (overall `v1.0` wild precision = `44/80 = 55.0%`, 95% Wilson CI `[44.1%, 65.4%]`):

1. **`FP-1` (`MSG-10`):** `nn.Embedding.from_pretrained(tensor)` initializes an embedding matrix from an in-memory tensor rather than downloading remote Hub weights (`CUHK-AIM-Group/U-KAN`).
2. **`FP-2` (`MSG-11`):** Custom `Loss(nn.Module).forward()` classes legitimately accumulate differentiable per-class tensors (`loss += dice * weight[i]`) for backpropagation (`TransUNet`, `VM-UNet`, `EMCAD`, `SAMed`).
3. **`FP-3` (`MSG-07`):** Segment Anything (`SAM`/`MedSAM`) models bilinearly upsample **continuous float logits** before thresholding (`> 0.5`), distinct from corrupting discrete ground-truth masks.
4. **`FP-4` (`MSG-06`):** Epoch metric averaging (`/ len(val_loader)`, `/ nTotal`), pre-guarded branches (`if volume_sum == 0:`), post-division `np.isnan` sanitization, and multi-line smoothed denominators (`den = o.sum() + t.sum() + eps; return num / den`).
5. **`FP-5` (`MSG-05`):** Private helper methods (`_mirror_predict` in `nnUNet`), inline shape smoke tests (`test_enc_dec()`), and custom MONAI `with eval_mode(model):` context managers.
6. **`FP-6` (`MSG-08`):** Library trainer class modules (`nnUNetTrainer.py`, `engine.py`, `training_utils.py`) delegating random seeding to CLI entrypoints.

Encoding these 6 domain-principled dataflow refinements into **`MedSegGuard v1.1`** reduced total corpus alerts by **`−31.0%` (`846 → 584`)**, boosted manually audited wild precision by **`+26.2 percentage points` (`55.0% → 81.2%`, `65/80` TP, Fisher exact $p = 0.00062$)**, and preserved **zero regression** on `MedSegBench-SE` (`0.986` MCC, `1.000` Precision, `20/20` unit tests).

![Figure 6: Empirical Hardening and Popularity vs. Defect Density](../figures/fig6_mining_hardening_and_stats.png)

---

## 5. Highlighted Verified Real-World Findings (Direct GitHub Permalinks)

| Finding | Repository (Stars) | Verified Evidence & Direct Permalink |
| :--- | :--- | :--- |
| **Security Guard Bypass + Unpinned Hub (`MSG-10`)** | `ge-xing/SegMamba` (★588) | Monkey-patches `torch.hub._validate_not_a_forked_repo = lambda a,b,c: True` before unpinned `torch.hub.load("warvito/MedicalNet-models")` — [`monai/losses/perceptual.py#L212`](https://github.com/ge-xing/SegMamba/blob/cff35970e0c542ad940b5701267f1ac888298b06/monai/losses/perceptual.py#L212) |
| **Explicit `weights_only=False` CWE-502 (`MSG-09`)** | `uni-medical/SAM-Med3D` (★981) | Explicitly disables PyTorch's secure checkpoint guard via `torch.load(..., weights_only=False)` — [`train.py#L182`](https://github.com/uni-medical/SAM-Med3D/blob/f3de1fa10da98e46f49f176773d2b1e306ba131f/train.py#L182) |
| **Inherited `surface_dice` Empty-Mask Crash (`MSG-06`)** | `MIC-DKFZ/MedNeXt`, `STU-Net`, `CoTr`, `UNETR++` | Divides by `numel_a = len(a_to_b)` with zero empty-mask check four lines before adding `# 1e-8 just so that we don't get div by 0` — [`surface_dice.py#L49`](https://github.com/uni-medical/STU-Net/blob/0652eaf5cafda6bc269942238c3695994f2dc4f0/nnUNet-1.7.1/nnunet/evaluation/surface_dice.py#L49) |
| **Random Slice Split Without Patient Grouping (`MSG-01`)** | `HuCaoFighting/Swin-Unet` (★2,430), `CUHK-AIM-Group/U-KAN` (★563) | Calls `train_test_split(img_ids, ...)` on 2D image files without patient-ID grouping — [`Seg_UKAN/train.py#L336`](https://github.com/CUHK-AIM-Group/U-KAN/blob/b20bf63490f01ba45cc2c18834bc0c4975c12715/Seg_UKAN/train.py#L336) |
| **Shuffled Validation/Test Loaders (`MSG-03`)** | `MouseLand/cellpose` (★2,491), `Attention-Gated-Networks` (★2,066), `SAM-Med3D` (★981) | Sets `shuffle=True` on validation/test DataLoaders — [`data_loader.py#L327`](https://github.com/uni-medical/SAM-Med3D/blob/f3de1fa10da98e46f49f176773d2b1e306ba131f/utils/data_loader.py#L327) |
| **Discrete Mask Bilinear Resize (`MSG-07`)** | `HiLab-git/SSL4MIS` (★2,718), `BAAI-DCAI/SegVol` (★397) | Applies default bilinear `Resize` directly to discrete `uint8` segmentation masks / pseudo-labels — [`dataset.py#L114`](https://github.com/HiLab-git/SSL4MIS/blob/06df6047a59aba9988ced8331998b5957ecb356b/code/dataloaders/dataset.py#L114) |
| **Attached Loss Autograd Leak (`MSG-11`)** | `HUANGLIZI/LViT` (★395), `BAAI-DCAI/SegVol` (★397) | Accumulates `loss_sum += len(images) * out_loss` without `.item()`/`.detach()` inside epoch loop — [`Train_one_epoch.py#L91`](https://github.com/HUANGLIZI/LViT/blob/ba90775ead37d6f445f65ce83d1a0be64157f76f/Train_one_epoch.py#L91) |
| **Missing `torch.no_grad()` in Evaluation (`MSG-05`)** | `AngeLouCN/CaraNet` (★427), `KiU-Net` (★389) | Runs test-set forward inference loop without `torch.no_grad()` — [`Train.py#L57`](https://github.com/AngeLouCN/CaraNet/blob/052ed72141653b78cda0f66645e471775ae66583/Train.py#L57) |

---

## 6. Threats to Validity & Remaining Open Challenges

- **Inter-Procedural Boundaries (Residual FPs in `v1.1`):** Remaining false positives in `v1.1` (`15/80 = 18.8%`) stem primarily from inter-procedural contracts—such as 3D patient-level directory structures in `MSG-01` (`3/8`), caller-side `model.eval()` in `MSG-05` (`2/8`), and upstream `.detach()` reassignments in `MSG-11` (`4/8`). Whole-program call-graph & inter-procedural taint propagation is our direct `v2.0` research priority.
- **Absence of `MSG-02` & `MSG-04` in Static Scan:** Zero static hits on `MSG-02`/`MSG-04` across the 50 flagship repos reflect both (a) mature preprocessing libraries (`nnUNet`/`MONAI`) doing per-case z-scoring and (b) multi-file model/loss separation where `model` is instantiated in one file and `criterion` in another—reinforcing the value of combining static auditing with our live PyTorch Dynamic Metamorphic Oracle.
- **Single-Rater Manual Audit:** All `160` stratified samples (`80` `v1.0` + `80` `v1.1`) were inspected line-by-line against primary source with exact GitHub permalinks saved in `results/wild_fp_audit_labeled_*.json` so independent reviewers can verify or compute inter-rater agreement (Cohen's $\kappa$) directly.
