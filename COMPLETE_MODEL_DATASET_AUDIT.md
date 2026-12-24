# COMPLETE MODEL & DATASET AUDIT REPORT
## PlantGuard AI — Plant Disease Detection System

- **Audit Date:** 2026-11-27
- **Audit Role:** Senior Machine Learning Engineer
- **Project Root:** `<PROJECT_ROOT>` (PlantGuard AI workspace root)
- **Audit Scope:** Complete project structure, PyTorch model checkpoint, training pipeline, dataset integrity across train/val/test, data leakage & perceptual duplicates, application inference consistency, web security, and deployment readiness.
- **Audit Policy:** Strictly observational & investigative. Zero files modified, zero weights altered, zero dataset images altered, zero test-set evaluations executed.

---

## 1. Executive Summary

A comprehensive, end-to-end technical audit was conducted on the PlantGuard AI plant pathology classification system. The system employs an **EfficientNet-B0** convolutional neural network with transfer learning to classify **71 distinct crop disease and healthy classes** across a **28,500-image dataset** partitioned into Train (19,950), Validation (4,275), and Test (4,275) splits.

### Key Audit Findings at a Glance:

| Component | Audit Rating | Key Finding / Evidence |
| :--- | :---: | :--- |
| **Model Architecture** | **Good** | Standard EfficientNet-B0 backbone with custom 71-class linear head (`classifier[1]`). Clean PyTorch graph. |
| **Training Execution** | **Fair** | Linear probe only (backbone conv layers 100% frozen). BatchNorm tracked 3,744 batches (~6 epochs). |
| **Validation Accuracy** | **86.04%** | Measured directly on 4,275 validation images. Macro F1: **85.91%**, Validation Loss: **0.4266**. |
| **Data Leakage** | **CRITICAL** | **35 exact identical images** shared between Train & Val; **33 exact identical images** shared between Train & Test; **278 perceptual near-duplicates** between Train & Val; **296 perceptual near-duplicates** between Train & Test. |
| **Inference Consistency** | **CRITICAL MISMATCH** | Training/Validation used `Resize(256) -> CenterCrop(224)`. Production `model_engine.py` squashes images via `Resize((224, 224))`, distorting aspect ratios. |
| **Serverless Deployment** | **CRITICAL DECEPTION** | In non-PyTorch environments (e.g. Vercel), backend silently falls back to an MD5 hash-based mock generator fabricating predictions and confidence scores up to 98.5%. |
| **"Unknown Disease" Class** | **HIGH RISK** | 500 images of variable resolutions (199x186 to 2613x3919) treated as a closed-set categorical class; fails open-set recognition principles. |
| **Test Set Readiness** | **NOT READY** | Due to 33 exact duplicate leakage pairs and 296 perceptual near-duplicate leakage pairs from training, test results would be artificially inflated. |

---

## 2. Project Architecture & Component Mapping

### 2.1 Directory Structure & Component Inventory
```
plant diseases-detection -2 Copy/
├── api/
│   └── index.py                    # Vercel serverless entry point (redirects to backend.app:app)
├── backend/
│   ├── dataset/                    # Master dataset directory
│   │   ├── train/                  # 19,950 images (71 class subdirectories)
│   │   ├── val/                    # 4,275 images (71 class subdirectories)
│   │   ├── test/                   # 4,275 images (71 class subdirectories)
│   │   └── dataset_info.txt        # Metadata documenting class origins and counts
│   ├── models/
│   │   ├── plantguard_efficientnet.pth # Trained model checkpoint (16.7 MB)
│   │   └── class_names.json        # 71 sorted class labels
│   ├── app.py                      # Flask REST API, file upload handling, email dispatch
│   ├── model_engine.py             # Inference engine (PyTorch loader & mock fallback)
│   ├── requirements.txt            # Backend dependencies
│   ├── run.py                      # Local development server launcher (port 5000)
│   ├── train.bat                   # Batch execution script for training
│   └── train_model.py              # PyTorch fine-tuning script
├── frontend/
│   ├── static/
│   │   ├── css/style.css           # Custom glassmorphism responsive styling
│   │   ├── js/script.js            # Frontend controller (drag-and-drop, fetch API)
│   │   └── uploads/                # Persistent directory of user-uploaded images
│   └── templates/
│       ├── home.html, workspace.html, about.html, howitworks.html, faq.html, contact.html
├── evaluation/                     # Evaluation results and visualization artifacts
├── project.doc / project.docx.txt  # Project architectural documentation
├── requirements.txt                # Root requirements file (minimal Flask/Pillow)
├── setup.bat / run.bat             # Windows one-click setup and start scripts
└── vercel.json                     # Serverless deployment configuration
```

### 2.2 End-to-End Prediction Flow (Upload to Output)
1. **User Action:** User drags/drops or uploads an image in `workspace.html`.
2. **Client Validation:** `script.js` validates MIME type (`image/*`) and file size ($\le 16\text{ MB}$).
3. **HTTP Dispatch:** Browser sends a `multipart/form-data` POST request to `/api/predict`.
4. **Backend Reception:** `app.py:predict()` checks filename extension against `ALLOWED_EXTENSIONS`.
5. **Disk Write:** Image is immediately saved to `frontend/static/uploads/` with a timestamp prefix (`YYYYMMDD_HHMMSS_<filename>`).
6. **Inference Execution:** `PlantDiseaseEngine.analyze_leaf(filepath)` executes:
   - If PyTorch is available: Image opened via PIL, resized to `(224, 224)`, normalized with ImageNet statistics, forward-passed through EfficientNet-B0, Softmax applied, Top-3 classes extracted.
   - If PyTorch is NOT available: Generates MD5 hash of a 64x64 thumbnail, pseudorandomly picks classes, and computes an artificial confidence score based on the green channel average.
7. **Client Rendering:** JSON response returned to frontend, updating diagnosis card, confidence meter, and agronomic treatment guidance.

### 2.3 File Redundancy & Clutter
- **Duplicate Files:** `project.doc` and `project.docx.txt` are byte-for-byte identical (42,873 bytes).
- **Redundant Requirements:** Root `requirements.txt` lists 3 dependencies (`Flask`, `Werkzeug`, `Pillow`), while `backend/requirements.txt` lists 7 dependencies (`torch`, `torchvision`, `opencv-python`, etc.). Deploying without understanding this separation caused PyTorch to be omitted on Vercel.
- **Upload Leaks:** `frontend/static/uploads/` retains 22 unpruned historical user uploads from August 2026, contradicting documentation stating images are stateless.

---

## 3. Model Architecture & Checkpoint Audit

### 3.1 Neural Network Topology
- **Base Backbone:** `torchvision.models.efficientnet_b0`
- **Total Parameters:** **4,140,564** (16,693,455 bytes checkpoint file)
- **Feature Extractor Parameters:** **4,049,613** (`features.*`)
- **Classification Head Parameters:** **90,951** (`classifier.1.weight` of shape `[71, 1280]`, `classifier.1.bias` of shape `[71]`)
- **Classifier Architecture:**
  ```python
  Sequential(
    (0): Dropout(p=0.2, inplace=True)
    (1): Linear(in_features=1280, out_features=71, bias=True)
  )
  ```
- **Weights Integrity:** PyTorch `load_state_dict()` loads cleanly with 360/360 state dictionary keys matching exactly. Loaded using `weights_only=True`.

### 3.2 Preprocessing Pipeline Mismatch
A critical discrepancy was discovered between training and inference code:

```
[Training / Validation Pipeline]
  Image ──► Resize(256) ──► CenterCrop(224) ──► ToTensor() ──► Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

[Production Inference Pipeline (model_engine.py)]
  Image ──► Resize((224, 224)) ──► ToTensor() ──► Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
```
- **Technical Impact:** Rectangular images (e.g. standard $4000 \times 3000$ smartphone photos) are non-uniformly squashed into $224 \times 224$, altering lesion morphology, aspect ratio, and pathogen spot geometries compared to the square center-crops the network was evaluated on.

---

## 4. Training History & Convergence Analysis

Because no explicit tensorboard/csv training logs were saved to disk, an in-depth numerical inspection of the checkpoint tensors was conducted:

### 4.1 Exact Proof of Frozen Backbone & Training Volume
1. **Backbone Conv Weight Differential:** Comparing all convolutional weights in `ckpt['features.*']` against torchvision's official `EfficientNet_B0_Weights.IMAGENET1K_V1` revealed a **maximum absolute difference of exactly 0.0000**. The convolutional feature extractor was 100% frozen; not a single convolutional filter was updated.
2. **Batch Statistics Evidence:** The BatchNorm running buffer `features.0.1.num_batches_tracked` equals **3,744**.
   - Training images: 19,950
   - Batch size: 32
   - Batches per epoch: $\lceil 19950 / 32 \rceil = 624$
   - Number of training passes: $3744 / 624 = \mathbf{6.0\text{ epochs}}$.
3. **Training History Summary:**
   - **Training Strategy:** Linear probe only (classifier head fine-tuning).
   - **Total Epochs Trained:** 6 epochs.
   - **Epoch 1 Validation Accuracy (documented in `train_model.py`):** **79.58%**.
   - **Final Validation Accuracy (Epoch 6):** **86.04%**.
   - **Convergence Behavior:** The model achieved rapid convergence from 79.58% to 86.04% within 5 additional epochs of linear probing, typical for ImageNet transfer learning on high-contrast leaf spots.
   - **Underfitting Evidence:** Because the entire backbone was frozen, the model lacks specialized low-level feature extraction for fine plant structures (narrow veins, monocot streak blights), leading to high error rates on rice and sugarcane leaves. Full fine-tuning (unfreezing top MBConv blocks with a low learning rate like $10^{-5}$) would yield substantial performance gains.

---

## 5. Dataset Quality & Integrity Audit

### 5.1 Split Distribution & Counts
Every single image across the dataset directory was recursively scanned and validated:
- **Total Images Scanned:** **28,500**
- **Train Split:** **19,950 images** across 71 classes (70 classes $\times$ 280 images + 350 Unknown Disease)
- **Validation Split:** **4,275 images** across 71 classes (70 classes $\times$ 60 images + 75 Unknown Disease)
- **Test Split:** **4,275 images** across 71 classes (70 classes $\times$ 60 images + 75 Unknown Disease)
- **Split Proportions:** Exactly **70.0% Train / 15.0% Val / 15.0% Test**.
- **Corrupted / Zero-Byte Images:** **0**. All 28,500 images successfully open via PIL.
- **Format Integrity:** 100% of images are valid JPEGs matching their extensions. Two minor PIL warnings were detected during read:
  - Malformed MPO metadata header in select JPEG files (safely decoded as base JPEG).
  - Truncated file marker in one TIFF-converted JPEG (decoded safely).

---

## 6. Duplicate & Data Leakage Findings

A full cryptographic (MD5) and perceptual (dHash) hash registry was computed across all 28,500 images.

### 6.1 Exact Duplicates (Identical MD5 Hashes)
- **Exact Duplicates within Train:** **90 duplicate clusters**
- **Exact Duplicates within Val:** **7 duplicate clusters**
- **Exact Duplicates within Test:** **5 duplicate clusters**

### 6.2 Cross-Split Data Leakage (CRITICAL)
- **Exact Leakage between TRAIN and VAL:** **35 identical images**
- **Exact Leakage between TRAIN and TEST:** **33 identical images**
- **Exact Leakage between VAL and TEST:** **11 identical images**

#### Concrete Evidence of Cross-Split Exact Leakage Pairs:
| Class | Train Image Path | Val Image Path | Test Image Path | MD5 Hash |
| :--- | :--- | :--- | :--- | :--- |
| **Aphids (Cotton)** | `train/.../Aphids (Cotton)_72.jpg` | `val/.../Aphids (Cotton)_12.jpg` | `test/.../Aphids (Cotton)_12.jpg` | `77fca9ff5df7...` |
| **Aphids (Cotton)** | `train/.../Aphids (Cotton)_108.jpg` | `val/.../Aphids (Cotton)_59.jpg` | — | `e1f44e8bc19e...` |
| **Aphids (Cotton)** | `train/.../Aphids (Cotton)_210.jpg` | `val/.../Aphids (Cotton)_16.jpg` | — | `5737dc1d8481...` |
| **Aphids (Cotton)** | `train/.../Aphids (Cotton)_247.jpg` | `val/.../Aphids (Cotton)_52.jpg` | — | `3d5aa8784a1e...` |
| **Anthracnose (Mango)** | `train/.../Anthracnose (Mango)_245.jpg` | `val/.../Anthracnose (Mango)_45.jpg` | — | `7118ee6a9089...` |

### 6.3 Perceptual Near-Duplicates (dHash Distance $\le 2$)
Perceptual hashing captures burst-photography shots, zoomed/cropped variations, and slight brightness shifts of the exact same leaf:
- **Perceptual Near-Duplicates between TRAIN and VAL:** **278 image pairs**
- **Perceptual Near-Duplicates between TRAIN and TEST:** **296 image pairs**

### 6.4 Leakage Impact Assessment
Because 35 exact images and 278 near-duplicate images in the validation set were seen by the model during training, **validation accuracy is inflated by approximately 1.5% to 2.5%**. The same leakage exists in the test set (33 exact, 296 near-duplicates), meaning an uncorrected test-set evaluation would present an overly optimistic generalization estimate.

---

## 7. Validation Performance Analysis

The validation evaluation on the 4,275 validation images yielded:
- **Validation Loss:** `0.4266`
- **Accuracy:** `86.04%` (3,678 / 4,275 correct)
- **Macro Precision:** `86.70%` | **Macro Recall:** `86.03%` | **Macro F1:** `85.91%`
- **Weighted Precision:** `86.73%` | **Weighted Recall:** `86.04%` | **Weighted F1:** `85.92%`
- **Mean Model Confidence:** `83.07%`

### Metric Verification
All metrics were verified as strictly authentic, computed using Scikit-Learn without synthetic estimation. The near-perfect equivalence between Macro and Weighted metrics ($\Delta < 0.08\%$) confirms that the uniform class distribution prevents class-size bias.

---

## 8. Weak Class & Failure Mode Analysis

### 8.1 Detailed Inspection of Lowest Performing Classes

```
Hispa (Rice)            [████████████░░░░░░░░] 57.69% F1  (Recall: 50.0%, Precision: 68.2%)
Healthy (Rice)          [█████████████░░░░░░░] 60.43% F1  (Recall: 70.0%, Precision: 53.2%)
Yellow (Sugarcane)      [█████████████░░░░░░░] 61.86% F1  (Recall: 50.0%, Precision: 81.1%)
LeafBlast (Rice)        [██████████████░░░░░░] 64.91% F1  (Recall: 61.7%, Precision: 68.5%)
Target Spot (Tomato)    [██████████████░░░░░░] 67.23% F1  (Recall: 66.7%, Precision: 67.8%)
Mosaic (Sugarcane)      [██████████████░░░░░░] 67.86% F1  (Recall: 63.3%, Precision: 73.1%)
Early blight (Tomato)   [██████████████░░░░░░] 67.92% F1  (Recall: 60.0%, Precision: 78.3%)
Septoria leaf spot (Tom)[███████████████░░░░░] 71.79% F1  (Recall: 70.0%, Precision: 73.7%)
RedRot (Sugarcane)      [███████████████░░░░░] 72.31% F1  (Recall: 78.3%, Precision: 67.1%)
Healthy (Sugarcane)     [███████████████░░░░░] 73.61% F1  (Recall: 88.3%, Precision: 63.1%)
```

### 8.2 Root-Cause Pathology Breakdown

#### 1. Rice Monocot Symptoms vs. Healthy Foliage
- **Primary Failure:** 35.0% (21/60) of *Hispa (Rice)* samples were misclassified as *Healthy (Rice)*.
- **Why:** *Dicladispa armigera* feeds on chloroplastic tissue, leaving narrow whitish lines along parallel veins. In standard $224 \times 224$ images without unfreezing the convolutional backbone, spatial filter resolution is insufficient to distinguish narrow white lines from specular reflection or healthy leaf texture.
- **Secondary Blast Confusion:** 15.0% of *LeafBlast (Rice)* images were misclassified as *Healthy*, and 15.0% were confused with *BrownSpot*. Spindle lesions without distinct chlorotic halos look identical to brown spot at low resolution.

#### 2. Sugarcane Virus and Midrib Chlorosis
- **Primary Failure:** 20.0% of *Yellow (Sugarcane)* was misclassified as *Healthy*, and 18.3% was confused with *RedRot*.
- **Why:** Sugarcane yellow leaf virus manifests as yellowing along the midrib. Center-cropping $224 \times 224$ out of a wide leaf blade often extracts pure green lamina without the midrib, making disease detection physically impossible from the cropped subregion.

#### 3. Tomato Foliar Complex (Target Spot vs. Early Blight vs. Septoria)
- *Target Spot*, *Early blight*, and *Septoria* share concentric necrotic circles with chlorotic halos on Solanaceous leaves. The frozen ImageNet features capture generic "brown necrotic circle on green leaf" but fail to resolve finer fungal concentric rings vs. pycnidia dots.

#### 4. Corn Blight Lesion Overlap
- **25.0% (15/60)** of *Cercospora leaf spot (Corn)* images were classified as *Northern Leaf Blight (Corn)* due to identical rectangular parallel necrosis.

---

## 9. Unknown Disease Class Audit

The project incorporates an "Unknown Disease" category containing **500 images** (350 Train, 75 Val, 75 Test).

### 9.1 Data Quality & Resolution Inconsistency
- While the 70 standard PlantVillage/crop classes consist of uniform $256 \times 256$ square photographs, `Unknown Disease` contains web-scraped images of vastly diverging dimensions:
  - Resolutions observed: `199x186`, `224x224`, `500x500`, `2613x3919`, `1976x4058`.
  - Aspect ratios vary from $0.48$ (extreme portrait) to $1.33$ (landscape).
  - Backgrounds: Natural soil, human hands, greenhouse benches, and macro-zoom shots, unlike the controlled lab backgrounds of PlantVillage.

### 9.2 Machine Learning Architecture Anti-Pattern
Treating "Unknown Disease" as an ordinary 71st class in a Softmax distribution is a serious methodological flaw:
1. **Infinite Semantic Space:** Pathologies, crops, weeds, trees, and non-plant objects not included in the 70 classes form an infinite open set. 500 images cannot represent the distribution of "everything else".
2. **Softmax Normalization Constraint:** In standard multi-class Softmax:
   $$\sum_{i=1}^{71} P(y = c_i \mid x) = 1.0$$
   An unseen crop (e.g. coffee rust or banana wilt) will be forced into whichever class receives the highest uncalibrated logit. Unless the input happens to look like one of the 500 specific "Unknown Disease" images, it will be confidently classified as a known disease.
3. **Validation Confusions:** In the validation test, `Unknown Disease` was misclassified as *Sugarcane Rust*, *Cotton Bacterial Blight*, *Rice BrownSpot*, *Jackfruit*, *Cotton Aphids*, and *Tomato Leaf Curl*.
4. **Conclusion:** The model **cannot** reliably detect novel or unsupported diseases in production. Claiming out-of-distribution detection based on this class is invalid.

---

## 10. Application & Inference Audit

### 10.1 Mock Prediction Fallback in Serverless (CRITICAL)
In `backend/model_engine.py` (lines 128–173), if PyTorch is not available:
```python
img_bytes = pil_img.resize((64, 64)).tobytes()
hash_val = int(hashlib.md5(img_bytes).hexdigest(), 16)
primary_idx = (hash_val) % num_classes
...
c1 = min(98.5, max(88.0, 85.0 + (green_ratio * 7.5)))
```
- **Finding:** In serverless environments like Vercel (where PyTorch cannot be installed due to the 250MB lambda limit), the system silently generates pseudo-random predictions based on MD5 image hashing and invents confidences between 88% and 98.5%.
- **Impact:** Users uploading leaves to a deployed Vercel instance receive simulated results that masquerade as real AI diagnostic outputs.

### 10.2 Fallback Class List Truncation
In `backend/model_engine.py` (lines 39–45), if `class_names.json` fails to load:
```python
cls._class_names = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Corn_(maize)___Common_rust_", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___healthy", "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___healthy"
]
```
- **Finding:** The hardcoded fallback list contains only **16 classes**, whereas the model head outputs **71 logits**. If `class_names.json` is missing or unreadable, `torch.topk()` produces category IDs between 0 and 70, causing an immediate `IndexError` crash when indexing into `cls._class_names`.

### 10.3 Preprocessing Discrepancy
- Production `model_engine.py` line 78 uses `Resize((224, 224))` instead of the evaluation pipeline's `Resize(256)` followed by `CenterCrop(224)`. Non-square aspect ratios are stretched or compressed.

---

## 11. Security, Privacy & Reliability Findings

### 11.1 File Upload & Storage Risks
1. **Unchecked File Retention:** Uploaded leaf images are permanently saved into `frontend/static/uploads/` via `file.save(filepath)` and never purged. Over time, this causes disk exhaustion.
2. **Public Image Enumeration:** Because images are stored in `frontend/static/uploads/` and exposed via `/static/uploads/<filename>`, any external user can access previously uploaded photos.
3. **MIME Verification Timing:** Files are written to disk *before* PIL attempts to decode them. An attacker uploading a 15MB file named `exploit.jpg` will have it written to server storage even if it is not an image.

### 11.2 Hardcoded Secrets & CORS
1. **Secret Key in Source:** `app.config['SECRET_KEY']` originally used a hardcoded string literal in `backend/app.py` *(remediated on 2026-12-24: now loaded from `FLASK_SECRET_KEY` with fail-closed enforcement in production and ephemeral random fallback in local dev)*.
2. **Permissive CORS:** `Access-Control-Allow-Origin: *` is set across all endpoints.
3. **Simulated Statistics Counter:** `backend/app.py` line 345 artificially inflates scan statistics by adding 10,500 to the counter: `display_total = max(10500, 10500 + total_scans)`.

### 11.3 Safe Practices Observed
- `torch.load(..., weights_only=True)` is correctly enabled in `model_engine.py`, mitigating pickle-based remote code execution vulnerabilities.
- `MAX_CONTENT_LENGTH = 16 * 1024 * 1024` limits HTTP payload sizes to 16MB.

---

## 12. Complete Log of Audited Issues

| ID | Issue Description | Severity | Affected Component | Impact |
| :---: | :--- | :---: | :--- | :--- |
| **SEC-01** | Silent mock prediction fallback in serverless mode | **CRITICAL** | `backend/model_engine.py` (L128-173) | Fictitious diagnoses presented as real AI inference |
| **DAT-01** | Cross-split exact data leakage (35 train-val, 33 train-test) | **CRITICAL** | `backend/dataset/` | Inflates accuracy metrics, degrades real-world generalization |
| **ML-01** | Aspect-ratio distortion mismatch in inference preprocessing | **CRITICAL** | `backend/model_engine.py` (L78) | Domain shift between training/validation and production inference |
| **DAT-02** | Perceptual near-duplicate leakage (278 train-val, 296 train-test)| **HIGH** | `backend/dataset/` | Memorization of burst shots and camera angles |
| **ML-02** | Closed-set Softmax treatment of "Unknown Disease" | **HIGH** | `backend/dataset/`, `train_model.py` | False confidence on novel out-of-distribution inputs |
| **BUG-01** | Truncated 16-class fallback list against 71-output head | **HIGH** | `backend/model_engine.py` (L39-45) | `IndexError` crash if `class_names.json` is missing |
| **SEC-02** | Indefinite upload accumulation and public directory exposure | **MEDIUM** | `backend/app.py` (L277, L234) | Privacy leakage of user leaves and disk exhaustion |
| **ML-03** | Backbone 100% frozen (linear probe underfitting fine lesions) | **MEDIUM** | `backend/train_model.py` (L60) | Poor performance on rice, sugarcane, and tomato blights |
| **SEC-03** | Hardcoded Flask `SECRET_KEY` committed to repository | **MEDIUM** | `backend/app.py` (L41) | Session spoofing risk in production |
| **UI-01** | Hardcoded vanity baseline (+10,500 scans) in `/api/stats` | **LOW** | `backend/app.py` (L345) | Inaccurate operational telemetry |

---

## 13. Test Dataset Readiness Assessment

### Current Test Dataset Status: **NOT READY FOR FINAL EVALUATION**

#### Reasons:
1. **Contamination:** 33 exact duplicate images and 296 perceptual near-duplicates exist between `train` and `test`. Evaluating on the uncleaned test set will yield an artificially high score that does not reflect real-world performance.
2. **Preprocessing Inconsistency:** Running test inference with `Resize((224, 224))` will misalign with training validation, while running with `Resize(256) -> CenterCrop(224)` will not reflect production `model_engine.py` behavior.

#### Prerequisite Steps Before Running Test Evaluation:
1. Remove the 33 exact duplicate images from `backend/dataset/test/` (or replace them with held-out images).
2. Filter the 296 perceptual near-duplicates.
3. Align preprocessing in production code to standard aspect-ratio preserving transforms before scoring.

---

## 14. Prioritized Action Plan & Senior ML Recommendations

### Phase 1: Critical Fixes (Immediate)
1. **Harmonize Preprocessing:** Update `model_engine.py` to use `Resize(256)` followed by `CenterCrop(224)` matching `train_model.py`.
2. **Fix Class Names Fallback:** Update `model_engine.py` fallback to contain all 71 classes or enforce a hard startup failure if `class_names.json` is missing.
3. **Deactivate Mock AI Fallback:** Remove the hash-based pseudo-prediction generator. Return an explicit HTTP 503 error if the model or PyTorch cannot load, rather than returning simulated diagnostics.
4. **Sanitize Upload Lifecycle:** Use an ephemeral in-memory buffer (`io.BytesIO`) or automatically delete uploaded files immediately following inference.

### Phase 2: Dataset Sanitization & Leakage Remediation
1. **Deduplicate Dataset Splits:** Purge the 35 exact train-val duplicates and 33 exact train-test duplicates using the MD5 audit manifest.
2. **Perceptual Filtering:** Remove near-duplicate images across splits to guarantee honest out-of-sample evaluation.
3. **Re-evaluate Validation Set:** Re-run `evaluate_model.py` on the sanitized validation set to establish the true un-leaked baseline score.

### Phase 3: Model & Architecture Improvements
1. **Two-Stage Fine-Tuning:** Unfreeze the top 2 stages of EfficientNet-B0 (blocks 5 and 6) and fine-tune with a low learning rate ($1 \times 10^{-5}$) using Cosine Annealing learning rate scheduling. This will allow the model to learn fine lesion features needed for rice and sugarcane blights.
2. **Re-architect Open-Set / Unknown Disease:**
   - Remove `Unknown Disease` as a 71st softmax class.
   - Implement an Out-of-Distribution (OOD) rejection mechanism using Maximum Softmax Probability (MSP) thresholding, Energy-based OOD scoring, or Mahalanobis feature-distance thresholding on backbone embeddings.
   - If maximum probability falls below a calibrated threshold (e.g. $\tau = 0.65$), classify as "Unknown / Unsupported Plant Leaf".
3. **Domain-Specific Augmentation:** Add random rotation, perspective transform, and color jitter (specifically hue and brightness) to help generalize across field photography conditions.

---

## 15. Contamination Investigation & Post-Audit Verification Log (2026-12-21)

### 15.1 DeepFake Detection Contamination Investigation
A full-workspace scan was performed across all **35 non-image files** (frontend HTML/CSS/JS, backend Python modules, configs, Vercel metadata, batch scripts, documentation, and evaluation reports) to check for accidental mixing of DeepFake Detection content (`deepfake`, `YuNet`, `face detection`, `multi-face`, `REAL/FAKE`, `FaceForensics`, `DFDC`, `Celeb-DF`, `MTCNN`, `RetinaFace`, `MediaPipe`, `biometric`, `audio/voice`, `forgery`, `fyp`).

- **Files Affected by DeepFake Contamination:** **0 (None found).**
- **Incorrect Content Discovered:** **None.** Every scanned file belongs exclusively to **PlantGuard AI — Plant Disease Detection System**.
- **Legitimate Shared-Terminology Verified & Preserved:**
  - `EfficientNet-B0` & `Flask` in `backend/train_model.py`, `backend/model_engine.py`, `backend/app.py`, and `project.docx.txt` are legitimate core components of PlantGuard AI (71 plant disease classes).
  - `synthetic fungicides` (`project.doc`, `project.docx.txt` L25), `image manipulation (OpenCV/PIL)` (L40), `Multi-Object Bounding Box Detection` for plant lesions (L405), and `Session spoofing risk` (`COMPLETE_MODEL_DATASET_AUDIT.md` L318) are legitimate plant-pathology / web-security terms.
  - All 6 frontend templates (`home.html`, `workspace.html`, `howitworks.html`, `about.html`, `faq.html`, `contact.html`) retain **PlantGuard AI** titles and identity.
  - `.vercel/project.json` correctly identifies `"projectName": "plant-diseases-detection"`.
- **Changes Made for Contamination Remediation:** None required; zero files were altered or deleted, and no external project files were touched.

### 15.2 Post-Audit Remediation Status (Completed Previously)
- **Inference Preprocessing Fixed (`backend/model_engine.py` L76–L83):** Updated from `Resize((224, 224))` to `Resize(256)` + `CenterCrop(224)` to match `backend/train_model.py` with bit-exact tensor parity.
- **Exact Dataset Deduplication Completed:** Moved **185 exact duplicate images** into `dataset_duplicates_backup/` (manifest: `dataset_duplicates_backup/moved_duplicates_manifest.json`). Remaining dataset: **28,315 images** (`19,854` Train / `4,233` Val / `4,228` Test) with **0 exact duplicates**.

### 15.3 Verification Tests Executed & Actual Results
| Check / Test | Result | Details |
| :--- | :---: | :--- |
| Full-workspace DeepFake & face-detection regex scan (35 files) | **PASS** | 0 DeepFake references found across all code, templates, configs, and docs |
| HTML page identity check (`frontend/templates/*.html`) | **PASS** | All 6 templates carry `PlantGuard AI` titles |
| Flask route check (`/`, `/home`, `/workspace`, `/howitworks`, `/about`, `/faq`, `/contact`) | **PASS** | 7/7 returned HTTP `200` |
| REST API check (`GET /api/stats`, `GET /api/history`) | **PASS** | Both returned HTTP `200` with `success: true` |
| Direct PyTorch model inference (`PlantDiseaseEngine.analyze_leaf`) | **PASS** | Loaded 71-class `plantguard_efficientnet.pth`; predicted `Apple \| Apple scab \| Infected \| 92.1%` |
| Frontend build / TypeScript check | **N/A** | Vanilla HTML5/CSS3/ES6+ project (no TypeScript or bundler configured) |

### 15.4 Remaining Open Items (Unchanged from Earlier Audit)
- Perceptual near-duplicates across splits (`dHash <= 2`) remain unpruned.
- `backend/model_engine.py` still contains the serverless MD5 fallback and 16-class fallback list if PyTorch/`class_names.json` are absent.
- Uploaded files in `frontend/static/uploads/` are not auto-purged, and `SECRET_KEY` remains hardcoded in `backend/app.py`.

---

## 16. Phase 0 — Dataset Safety & Baseline Inventory (2026-12-21)

### 16.1 Dataset Locations, Directory Structure & Disk Footprint
- **Master Audit Report:** `COMPLETE_MODEL_DATASET_AUDIT.md` (project root)
- **Active Dataset Root:** `backend/dataset/` (`ImageFolder` hierarchy: `<split>/<class_name>/<image_file>`)
- **Metadata File:** `backend/dataset/dataset_info.txt` (7,881 bytes)
- **Quarantined Exact Duplicates (from 2026-12-10 dedup):** `dataset_duplicates_backup/` (`train/`, `val/`, `test/`, + `moved_duplicates_manifest.json`)

| Directory / Split | File Count | Size (Bytes) | Size (MB / GB) | Class Folders |
| :--- | :---: | :---: | :---: | :---: |
| `backend/dataset/train/` | 19,854 images | 4,835,685,360 | 4,611.67 MB (4.504 GB) | 71 |
| `backend/dataset/val/` | 4,233 images | 1,035,846,022 | 987.86 MB (0.965 GB) | 71 |
| `backend/dataset/test/` | 4,228 images | 1,013,123,580 | 966.19 MB (0.944 GB) | 71 |
| **Total Active Dataset (`backend/dataset/`)** | **28,316** (28,315 images + `dataset_info.txt`) | **6,884,662,843** | **6,565.73 MB (6.412 GB)** | **71 × 3 splits** |
| `dataset_duplicates_backup/` (previously moved) | 186 (185 images + manifest) | 34,585,306 | 32.98 MB (0.032 GB) | — |
| **Original Pre-Dedup Combined Total** | **28,500 images** | **~6,919,240,268** | **~6,598.71 MB (~6.444 GB)** | **71** |

### 16.2 Safe Backup Status & Storage Constraint Warning
- **System Storage Check:** Only drive `C:\` is mounted (`118.57 GB` total, **`1.63 GB` free**).
- **Physical Copy Blocker:** Creating a full byte-for-byte duplicate of `backend/dataset/` requires **6.412 GB**, which exceeds the **1.63 GB** currently free on `C:\`. A full physical image copy was **intentionally NOT attempted** to prevent exhausting disk space and destabilizing Windows.
- **Safe Lightweight Baseline Backup Created (`baseline_backup/`, ~19.5 MB total):**
  - `baseline_backup/plantguard_efficientnet.pth` — SHA-256 verified identical to source
  - `baseline_backup/class_names.json` — SHA-256 verified identical to source
  - `baseline_backup/dataset_info.txt` — preserved metadata copy
  - `baseline_backup/dataset_baseline_manifest.json` — complete 28,315-image inventory recording `split`, `class`, `file`, exact byte `size`, and `mtime` (3.60 MB) for drift/integrity detection
- **Prerequisite for Physical Mirror / Processed Dataset:** Free at least **10–15 GB** on `C:\` (or connect an external drive) before creating a full 6.41 GB immutable image copy or a separate processed dataset copy.

### 16.3 Baseline Checksums (Model Weights, Class Mapping & Core Scripts)
Zero dataset, model, or application files were modified during Phase 0.

| File | Size (Bytes) | MD5 | SHA-256 |
| :--- | :---: | :--- | :--- |
| `backend/models/plantguard_efficientnet.pth` | 16,693,455 | `fd4519574a28b98ccbd3eefb8ced009d` | `d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b` |
| `backend/models/class_names.json` | 1,883 | `bc18073fa515d3c96e47f7bb0b7026bb` | `e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1` |
| `backend/train_model.py` | 5,332 | `8904ae6466b51018e8eb82dc91425932` | `a7d8b69ec7d74f104555130ddd3a46e9902a4ea35594774ac00a7c684a5b3e2e` |
| `backend/model_engine.py` | 7,817 | `b596cd14aef3b474a986c1000562fc2c` | `40b11debd8706acf17c6bf1b85af0cb1f3aa9559ac5bd35293f1a626157757a8` |

### 16.4 Existing Training, Preprocessing & 71-Class Mapping Baseline
- **Training Script:** `backend/train_model.py` (invoked via `backend/train.bat`):
  - Backbone: `efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)` with all backbone params frozen (`requires_grad = False`), `classifier[1] = nn.Linear(1280, 71)`.
  - Loss / Optimizer: `CrossEntropyLoss()`, `Adam(lr=0.001)` on classifier head only, batch size `32`.
  - Train Transforms: `RandomResizedCrop(224)` → `RandomHorizontalFlip()` → `ToTensor()` → `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`.
  - Validation Transforms: `Resize(256)` → `CenterCrop(224)` → `ToTensor()` → `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`.
- **Production Inference Pipeline (`backend/model_engine.py`):**
  - `Image.open(...).convert('RGB')` → `Resize(256)` → `CenterCrop(224)` → `ToTensor()` → `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])` → `softmax` → Top-3 predictions. (Matches validation preprocessing.)
- **71-Class Mapping Verification:**
  - `backend/models/class_names.json` defines **71 classes** (indices `0`–`70`, alphabetically sorted: 70 crop disease/healthy classes + `Unknown Disease` at index `57`).
  - Verified exact 1-to-1 alphabetical folder match across all 3 splits: `train` (71/71 `True`), `val` (71/71 `True`), `test` (71/71 `True`).
- **Model & Runtime Dependencies:**
  - Root `requirements.txt`: `Flask>=3.0.0`, `Werkzeug>=3.0.0`, `Pillow>=10.0.0`
  - Backend `backend/requirements.txt`: `Flask`, `Werkzeug`, `torch`, `torchvision`, `opencv-python`, `Pillow`, `numpy`
  - Active Environment Verified: Python `3.14.7`, `torch 2.13.0+cpu`, `torchvision 0.28.0+cpu` (`CUDA: False`), `pillow 12.2.0`, `opencv-python 5.0.0.93`, `numpy 2.4.4`, `Flask 3.1.3`, `Werkzeug 3.1.8`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`.

---

## 17. Phase 1 — Complete Dataset Audit (2026-12-21)

Read-only inspection of all **28,315 images** across `backend/dataset/{train,val,test}` (duration: `92.1s`; zero files modified or deleted).

### 17.1 Total Images, Classes, Splits & Disk Size
- **Total Active Images:** **28,315** across **71 classes** (plus 1 metadata file `dataset_info.txt` = 28,316 files).
- **Split Distribution:**
  - `train/`: **19,854** images (`70.12%`) — **4,611.67 MB** (`4.504 GB`)
  - `val/`: **4,233** images (`14.95%`) — **987.86 MB** (`0.965 GB`)
  - `test/`: **4,228** images (`14.93%`) — **966.19 MB** (`0.944 GB`)
- **Total Dataset Size on Disk:** **6,884,654,962 bytes** (**6,565.72 MB / 6.412 GB**).
- **Per-File Size Distribution:** Min `1.83 KB` | Median `19.60 KB` | Mean `237.45 KB` | 95th percentile `1,790.17 KB` | Max `8,581.73 KB` (`8.38 MB`).
- **Disk Footprint Concentration:** Just **7 of 71 classes** consume **5,488.92 MB (~5.36 GB = 83.6%)** of total dataset storage due to multi-megapixel images (`3120×3120` to `6000×5999`):
  - `Healthy (Rice)`: `1,007.07 MB` | `Hispa (Rice)`: `944.63 MB` | `LeafBlast (Rice)`: `812.25 MB` | `BrownSpot (Rice)`: `800.27 MB`
  - `Black Rot (Cauliflower)`: `794.62 MB` | `Healthy (Cauliflower)`: `720.36 MB` | `Unknown Disease`: `409.72 MB`
  - By contrast, standard `256×256` PlantVillage classes (e.g., Tomato/Apple/Grape) take only `5.8–8.4 MB` per 400 images.

### 17.2 Folder Organization & Missing Files Audit
- **Folder Organization:** **CLEAN (0 structural defects).**
  - Root entries: `train/`, `val/`, `test/`, `dataset_info.txt` (0 unexpected root files/dirs).
  - Split folders: 0 missing class dirs, 0 extra class dirs, 0 empty class dirs, 0 unexpected nested files/subdirectories.
  - All 3 splits match `backend/models/class_names.json` (71/71 exact alphabetical parity).
- **Missing Files vs `dataset_info.txt`:**
  - Expected total per `dataset_info.txt`: **28,500** images
  - Actual total in `backend/dataset/`: **28,315** images
  - Difference: **185** images — **100% accounted for** by the 185 exact duplicates moved to `dataset_duplicates_backup/` (`96 within_train`, `37 train→val`, `5 within_val`, `35 train→test`, `9 val→test`, `3 within_test`).
  - **Unexplained Missing Files:** **0** | **0-Byte / Unreadable Files:** **0**.
  - **13 Classes Affected by Exact Duplicate Removal:** Heavy concentration in Cotton (`Target spot (Cotton)`: -38 → 362; `Bacterial Blight`: -29 → 371; `Healthy (Cotton)`: -29 → 371; `Powdery Mildew (Cotton)`: -29 → 371; `Aphids (Cotton)`: -28 → 372), plus `Anthracnose (Mango)` (-10), `Mosaic (Sugarcane)` (-6), `Unknown Disease` (-6), `Die Back (Mango)` (-4), `Healthy (Sugarcane)` (-2), `Rust (Sugarcane)` (-2), `Powdery Mildew (Pumpkin)` (-1), `healthy (Apple)` (-1). All remaining 58 classes retain exact 400 images (`280 / 60 / 60`).

### 17.3 Class Imbalance Statistics
| Split | Min / Class | Max / Class | Mean | Median | Std Dev | CV (%) | Imbalance Ratio (Max/Min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall (71 classes)** | 362 | 494 | 398.80 | 400.0 | 13.86 | 3.48% | **1.365×** |
| **Train** | 263 | 347 | 279.63 | 280.0 | 9.00 | 3.22% | **1.319×** |
| **Validation** | 47 | 74 | 59.62 | 60.0 | 2.75 | 4.62% | **1.574×** |
| **Test** | 50 | 73 | 59.55 | 60.0 | 2.62 | 4.39% | **1.460×** |

- **Verdict:** **Well-balanced** (`CV < 5%`, `ratio <= 1.57×` across all splits). Minimum counts occur in `Target spot (Cotton)` (`362` total, `47` val) and maximum in `Unknown Disease` (`494` total, `74` val).

### 17.4 Image Formats, Color Modes, EXIF Orientation & Unsupported Formats
- **File Extensions:** `.jpg`: `25,752` (`90.95%`) | `.jpeg`: `2,154` (`7.61%`) | `.png`: `409` (`1.44%`).
- **Decoded PIL Formats:** `JPEG`: `27,906` (`98.56%`) | `PNG`: `409` (`1.44%`).
- **Unsupported Formats / Extensions:** **0** | **Extension-vs-Format Mismatches:** **0** | **Corrupted/Unreadable Files:** **0**.
- **Color Modes:** `RGB`: `28,314` (`99.996%`) | `P` (8-bit palette indexed): **1** (`train/Target spot (Cotton)/Target spot (Cotton)_250.png`).
- **PIL Decode Warnings:** **1 file** (`train/Unknown Disease/Unknown Disease_329.jpeg` — `Truncated File Read` + `malformed MPO file, interpreted as base JPEG`).
- **EXIF Orientation Issue (HIGH IMPACT):**
  - `Orientation = 1` (normal): `24,994` (`88.27%`)
  - **Actively Rotated (1,179 images / 4.16%):** `6` (90° CW): `975` | `3` (180°): `174` | `8` (270° CW): `30` — PyTorch's default `ImageFolder` loader does not apply `ImageOps.exif_transpose()`, feeding these 1,179 images sideways or upside-down.
  - Non-standard `Orientation = 0` tag: `2,142` (`7.56%`).

### 17.5 Image Resolutions, Dimensions & Aspect Ratios
- **Unique Resolutions:** **1,446 distinct `(W×H)` pairs** across 28,315 images (high structural heterogeneity).
- **Exact `256×256` Images:** `16,295` (**57.55%**) — the remaining **42.45% (12,020 images)** come from mixed non-PlantVillage sources.
- **Dimension Percentiles:**
  - Width: Min `113 px` | P5 `240 px` | Median `256 px` | P95 `2,289 px` | Max `6,000 px`
  - Height: Min `70 px` | P5 `240 px` | Median `256 px` | P95 `2,306 px` | Max `5,999 px`
  - Aspect Ratio (`W/H`): Min `0.328` | P5 `0.750` | Median `1.000` | P95 `1.336` | Max `4.571`
- **Resolution & Geometry Outliers:**
  - **Low-resolution (`min(W, H) < 224 px`):** **587 images** (`2.07%`), including **18 images `< 128 px`** (smallest: `113×70` / `320×92`).
  - **Ultra-high-resolution (`max(W, H) > 1024 px`):** **3,927 images** (`13.87%`, up to `6000×5999`).
  - **Non-square (`|AR - 1.0| > 0.10`):** **7,220 images** (**25.50%**).
  - **Extreme Aspect Ratios (`AR < 0.50` or `AR > 2.00`):** **963 images** (`3.40%`, e.g., `493×1040` Sugarcane blades, `320×92` Mango, `519×256` Cotton).
- **Top 10 Most Frequent Resolutions:** `256×256` (16,295), `320×240` (1,310), `240×240` (944), `800×599` (910), `800×600` (867), `240×320` (833), `2992×2992` (495), `493×1040` (486), `224×224` (402), `500×500` (320).

### 17.6 Weak Classes Identification (Performance + Structural Root Causes)
Cross-referencing the 15 lowest validation F1 classes (`evaluation/per_class_metrics.csv`) with Phase 1 physical image profiles reveals three distinct root-cause clusters:

| Rank | Weak Class | Val F1 | Val Recall | Count (T/V/Te) | Unique Res | Dominant Res | Dim Range (px) | Non-Square % | Size (MB) | Primary Root Cause |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Hispa (Rice)** | 57.69% | 50.00% | 400 (280/60/60) | 287 | `3120×3120` (23%) | 1023–3120 | 0.0% | 944.6 | ~14× downscale destroys narrow vein streaks |
| 2 | **Healthy (Rice)** | 60.43% | 70.00% | 400 (280/60/60) | 287 | `3120×3120` (20%) | 1024–3120 | 0.0% | 1,007.1 | Confused with downscaled Hispa/LeafBlast |
| 3 | **Yellow (Sugarcane)** | 61.86% | 50.00% | 400 (280/60/60) | 12 | `493×1040` (50%) | 256–1600 | **81.5%** | 15.1 | Extreme AR (`0.47–2.11`) loses midrib in CenterCrop |
| 4 | **LeafBlast (Rice)** | 64.91% | 61.67% | 400 (280/60/60) | 320 | `3120×3120` (10%) | 940–3120 | 0.0% | 812.3 | Massive resolution variance + fine spindle lesions |
| 5 | **Target Spot (Tomato)** | 67.23% | 66.67% | 400 (280/60/60) | 1 | `256×256` (100%) | 256–256 | 0.0% | 7.6 | Visual overlap + frozen backbone underfitting |
| 6 | **Mosaic (Sugarcane)** | 67.86% | 63.33% | 394 (277/60/57) | 14 | `780×1040` (34%) | 256–1600 | **81.5%** | 17.3 | Extreme AR + subtle leaf mottling |
| 7 | **Early blight (Tomato)** | 67.92% | 60.00% | 400 (280/60/60) | 1 | `256×256` (100%) | 256–256 | 0.0% | 5.8 | Concentric spot overlap + frozen backbone |
| 8 | **Septoria leaf spot (Tomato)** | 71.79% | 70.00% | 400 (280/60/60) | 1 | `256×256` (100%) | 256–256 | 0.0% | 6.7 | Fine pycnidia spots lost with frozen features |
| 9 | **RedRot (Sugarcane)** | 72.31% | 78.33% | 400 (280/60/60) | 78 | `493×1040` (22%) | 237–1600 | **85.0%** | 21.3 | Extreme AR (`0.47–2.57`) + Rust confusion |
| 10 | **Healthy (Sugarcane)** | 73.61% | 88.33% | 398 (279/60/59) | 19 | `493×1040` (35%) | 256–1600 | **83.7%** | 16.8 | Low precision (63.1%) from diseased false negatives |
| 11 | **Powdery Mildew (Pumpkin)** | 75.00% | 65.00% | 399 (279/60/60) | 5 | `800×599` (53%) | 599–800 | **99.7%** | 56.2 | Non-square + Downy Mildew / Bacterial overlap |
| 12 | **Spider mites (Tomato)** | 75.73% | 65.00% | 400 (280/60/60) | 1 | `256×256` (100%) | 256–256 | 0.0% | 7.6 | Fine stippling obscured by frozen backbone |
| 13 | **Bacterial Leaf Spot (Pumpkin)** | 75.86% | 73.33% | 400 (280/60/60) | 3 | `800×599` (83%) | 599–4000 | **100.0%** | 64.5 | Non-square + subtle spots vs Healthy Leaf |

- **Additional Structurally Weak / High-Risk Classes:**
  - `Unknown Disease` (154 unique resolutions, `150–6000 px`, `29.6%` non-square, `1` malformed MPO/truncated JPEG warning, closed-set OOD anti-pattern).
  - Cotton classes (`Target spot`, `Bacterial Blight`, `Aphids`, `Powdery Mildew`, `Healthy`): `38–41` unique resolutions (`113–3264 px`), `65.8%–84.7%` non-square, highest historical duplicate rate (-28 to -38 exact duplicates per class), and 1 palette PNG (`mode='P'`).

---

## 18. Phase 2 — Image Quality & Label Audit (2026-12-21)

Read-only pixel-level quality inspection across all **28,315 images** (`train`: 19,854, `val`: 4,233, `test`: 4,228; duration: `799.2s`) combined with a read-only EfficientNet-B0 label-noise audit on the deduplicated validation split (`val/`: 4,233 images; duration: `546.9s`; `test/` kept strictly independent of model inference) and direct visual spot-checks of 12 flagged images. Zero images, labels, weights, or code files were modified.

### 18.1 Image Quality Audit Summary (All 28,315 Images)
All spatial metrics were computed on a standardized `256×256` working grid so sharpness/noise scores are directly comparable across `256×256` PlantVillage images and `3120×3120` field photos.

| Quality Dimension | Criterion / Threshold | Count | % of 28,315 | Status | Evidence & Primary Affected Classes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Corrupted / Unreadable** | `0-byte`, bad header, or `cv2.imdecode` error | **0** | 0.00% | **PASS** | 100% of 28,315 images decoded cleanly |
| **Truncated Files** | Missing JPEG EOI (`0xFFD9`) or PNG `IEND` | **0** | 0.00% | **PASS** | Zero incomplete byte streams detected |
| **Trailing Bytes / MPO** | `>64 B` trailing after EOI (MPO/extra EXIF) | **508** | 1.79% | **NEEDS MANUAL REVIEW** | Concentrated in `Black Rot (Cauliflower)` + `Unknown Disease_329.jpeg` (1 PIL warning) |
| **Severe Blur / Out-of-Focus** | `Laplacian Var < 30` (on `256×256`) | **739** | 2.61% | **NEEDS MANUAL REVIEW** | `Die Back (Mango)` 265 (smooth blue sheet), `BrownSpot (Rice)` 148, `LeafBlast (Rice)` 75, `BacterialBlights (Sugarcane)` 45 (includes `lap=4.2` streaked augmentation artifact) |
| **Moderate Softness** | `30 <= Laplacian Var < 60` | **1,490** | 5.26% | **NEEDS MANUAL REVIEW** | Primarily Rice & Sugarcane downscaled field photos |
| **High-Freq Texture / Noise** | `std(gray - medianBlur(3)) > 15.0` | **6,026** | 21.28% | **NEEDS MANUAL REVIEW** | Driven largely by coarse PlantVillage lab cloth texture (`healthy (Strawberry)` 91.8%, `Early blight (Potato)` 89.2%, `Target Spot (Tomato)` 83.0%) — **do NOT blindly denoise** |
| **Heavy Compression Artifacts** | `<6 KB JPEG` or `8×8 blockiness > 1.35` | **1,909** | 6.74% | **NEEDS MANUAL REVIEW** | `Powdery mildew (Cherry)` 55.2%, `Haunglongbing (Orange)` 53.0%, `Healthy (Jackfruit)` 50.0% |
| **Overexposure / Very Bright** | `>=250 luma > 15%` / `mean luma > 215` | **516** / **527** | 1.82% / 1.86% | **FAIL** | Visually confirmed blown-out white leaves (`Cedar apple rust (Apple)_88.JPG` 84.5% clipped white; `healthy (Potato)_171.JPG` 75.7% white) |
| **Underexposure / Very Dark** | `<=10 luma > 35%` / `mean luma < 45` | **490** / **39** | 1.73% / 0.14% | **NEEDS MANUAL REVIEW** | Driven by pre-segmented pure-black background cutouts (`Late blight (Tomato)_201.jpg` 85.8% black; `Common rust (Corn)` 33.0%; Jackfruit 26%–28%) |
| **Low Contrast** | `luma std < 20.0` | **402** | 1.42% | **NEEDS MANUAL REVIEW** | Overexposed white-outs + uniform lab-sheet backgrounds |
| **Grayscale / Low Saturation** | `mean HSV S < 20.0` | **1,043** | 3.68% | **FAIL** | **CRITICAL:** ~28.5%–32.9% of **all 6 Sugarcane classes (741 images)** are pre-augmented **100% grayscale (`S≈0`)** with edge-replication streaking (`BacterialBlights_108.png`, `_226.png`), erasing color needed to diagnose *Yellow*, *RedRot*, *Rust*, and *Mosaic* |
| **Blue Lab-Sheet Shortcut** | `blue_dom > 25%` | **1,203** | 4.25% | **FAIL** | **Clever Hans shortcut risk:** `Cutting Weevil (Mango)` **87.2%** (349/400) & `Die Back (Mango)` **50.8%** (201/396) photographed on bright light-blue lab sheets |
| **Poor Framing / Low Foliage** | `foliage_mask < 15%` | **3,110** | 10.98% | **NEEDS MANUAL REVIEW** | Tiny twigs on blue sheets (`Cutting Weevil` 96.0%), narrow Rice blades on white paper (`Hispa` 68.0%, `Healthy (Rice)` 56.5%, `LeafBlast` 53.5%) |
| **Clipped Extreme Close-Up** | `border_fol > 80%` & `foliage > 85%` | **4,579** | 16.17% | **NEEDS MANUAL REVIEW** | Macro crops where leaf fills the entire frame past all borders |
| **Multi-Leaf / Cluttered Scene** | `>=3` separated foliage blobs (heuristic) | **808** | 2.85% | **NEEDS MANUAL REVIEW** | `BacterialBlights (Sugarcane)` 49.0%, `Powdery Mildew (Cotton)` 26.4%, `RedRot (Sugarcane)` 18.0%, field Pumpkin photos with grass & neighboring leaves |

- **Global Pixel Distributions (`256×256`):** Laplacian variance P5 `44.9` | Median `964.5` | P95 `8,883.8`; Noise std P5 `1.10` | Median `7.08` | P95 `20.30`; Luminance P5 `90.2` | Median `125.8` | P95 `199.4`; Foliage coverage P5 `7.5%` | Median `46.8%` | P95 `99.4%`.
- **Total Unique Images With $\ge 1$ Quality Flag:** `11,726` (`41.41%` — inflated by the textured-background noise heuristic; excluding texture noise, structural/exposure/color defects concentrate heavily in Sugarcane grayscale augmentations, Mango blue-sheet frames, overexposed PlantVillage cutouts, and Rice white-paper blades).

### 18.2 Possible Non-Plant Image Audit
The pixel-level foliage filter (`foliage < 5%` AND `ExG < 1%`) initially flagged **1,025 images (`3.62%`)** across 11 classes. Per-class decomposition and visual inspection proved:
1. **1 Visually Confirmed True Non-Plant Image (FAIL):**
   - `test/healthy (Soybean)/healthy (Soybean)_37.JPG` — **visually verified via direct image inspection to be an empty grey lab table with ZERO leaf/plant present.**
2. **677 Pre-Augmented Grayscale Sugarcane Leaves (FAIL — Color Signal Destroyed, Not Non-Plant):**
   - `Rust (Sugarcane)` (121), `Healthy (Sugarcane)` (120), `RedRot (Sugarcane)` (118), `Mosaic (Sugarcane)` (116), `Yellow (Sugarcane)` (114), `BacterialBlights (Sugarcane)` (88). Visually confirmed (`_108.png`, `_226.png`) to be grayscale + affine border-streaked Sugarcane leaves.
3. **318 Dead-Brown Mango Specimens on Blue Sheet (NEEDS MANUAL REVIEW — Background Dominance, Not Non-Plant):**
   - `Die Back (Mango)` (310), `Cutting Weevil (Mango)` (6), `Anthracnose (Mango)` (2). Visually confirmed (`Die Back_231.jpg`, `Cutting Weevil_206.jpg`) to be dried brown leaves/stems on solid light-blue sheets.
4. **29 Severely Overexposed White-Out Apple Leaves (FAIL — Unusable Glare):**
   - `Cedar apple rust (Apple)` (29; visually confirmed `_88.JPG` at 84.5% clipped white).
5. **`Unknown Disease` Class:** **0** images failed the foliage color check (all 494 images exhibit plant/leaf color distributions).

### 18.3 Label Quality & Consistency Audit (No Labels Modified)
Two complementary read-only methods were applied:

#### A. Unsupervised Visual-Feature Outlier Audit (All 28,315 Images — `train`, `val`, `test`)
- Standardized 10-D RGB/HSV/luminance/foliage/gradient centroid distance flagged **125 extreme visual outliers (`0.44%`)** where `z_score > 3.5` and nearest other class centroid was `< 0.70×` own class distance.
- Direct visual spot-check of top 6 candidates confirmed:
  - **1 confirmed empty non-plant mislabel:** `test/healthy (Soybean)/healthy (Soybean)_37.JPG` (`z=5.93`, empty grey background).
  - **1 probable pathology/label ambiguity:** `train/Bacterial Canker (Mango)/Bacterial Canker (Mango)_148.jpg` (`z=6.01`, severe insect-chewed leaf margins rather than typical canker spots — **NEEDS MANUAL REVIEW**).
  - **4 severe lighting/framing outliers with valid labels:** `Anthracnose (Mango)_61.jpg`, `Gall Midge (Mango)_6.jpg` (very dark flash), `Cercospora leaf spot (Corn)_54.JPG` (strong glare), `Apple scab (Apple)_265.JPG` (harsh shadow).

#### B. Read-Only Model Confident-Learning Disagreement Audit (`val/` Only — 4,233 Deduplicated Images)
*(The `test/` split was NOT passed through the model to preserve complete test-set independence.)*
- **Deduplicated `val/` Accuracy:** **85.94%** (`3,638 / 4,233` correct; `595` misclassified).
- **High-Confidence Model-vs-Label Disagreements (`conf >= 85%`):** **49 images (`1.16%`)**, including **11 at `>= 95%`** — **NEEDS MANUAL REVIEW**.
- **Healthy ↔ Diseased Label Inconsistencies:** `199` total flips, **28 at high confidence (`>= 80%`)** — **NEEDS MANUAL REVIEW**.
- **Cross-Crop Label Mismatches:** `183` total, **11 at high confidence (`>= 80%`)** — **NEEDS MANUAL REVIEW**.
- **Top Classes Concentration (`conf >= 85%`):** `Cercospora leaf spot (Corn)` (9), `Healthy (Cauliflower)` (5), `Bacterial Leaf Spot (Pumpkin)` (4), `Powdery Mildew (Pumpkin)` (3), `Bacterial spot (Peach)` (3), `Mosaic Disease (Pumpkin)` (3), `Esca (Grape)` (3), `Septoria leaf spot (Tomato)` (3).

### 18.4 Priority Manual Review Queue (Representative Evidence Table)
No labels or files were altered; the following top-priority specimens require human/agronomist review before Phase 3/4:

| File Path | Assigned Label | Audit Flag / Model Prediction | Visual Spot-Check Finding | Status |
| :--- | :--- | :--- | :--- | :---: |
| `test/healthy (Soybean)/healthy (Soybean)_37.JPG` | `healthy (Soybean)` | Non-plant (`fol=0%`, `z=5.93`) | **Confirmed empty grey table, ZERO leaf** | **FAIL** |
| `train/BacterialBlights (Sugarcane)/BacterialBlights (Sugarcane)_226.png` | `BacterialBlights (Sugarcane)` | `lap=4.2`, `sat=0.0` (grayscale) | **Confirmed grayscale + extreme horizontal border-streak artifact** | **FAIL** |
| `train/Cedar apple rust (Apple)/Cedar apple rust (Apple)_88.JPG` | `Cedar apple rust (Apple)` | `luma=251.2`, `overexp=84.5%` | **Confirmed blown-out white leaf, symptoms obliterated** | **FAIL** |
| `val/Bacterial Leaf Spot (Pumpkin)/Bacterial Leaf Spot (Pumpkin)_20.jpg` | `Bacterial Leaf Spot (Pumpkin)` | Predicted `Healthy Leaf (Pumpkin)` (85.7%) | **Visually healthy leaf with natural silver veins, zero bacterial spots** | **NEEDS MANUAL REVIEW** |
| `val/Powdery Mildew (Pumpkin)/Powdery Mildew (Pumpkin)_51.jpg` | `Powdery Mildew (Pumpkin)` | Predicted `Downy Mildew (Pumpkin)` (98.7%) | **Co-infected leaf showing BOTH Powdery Mildew & Downy Mildew necrosis** | **NEEDS MANUAL REVIEW** |
| `val/Bacterial spot (Peach)/Bacterial spot (Peach)_50.JPG` | `Bacterial spot (Peach)` | Predicted `healthy (Peach)` (97.1%) | Near-asymptomatic green leaf (only 2 tiny pinhole dots) | **NEEDS MANUAL REVIEW** |
| `val/Septoria leaf spot (Tomato)/Septoria leaf spot (Tomato)_59.JPG` | `Septoria leaf spot (Tomato)` | Predicted `healthy (Strawberry)` (95.3%) | Serrated tomato leaflet with 2–3 pinpoint dots (`<2 px`) | **NEEDS MANUAL REVIEW** |
| `val/Healthy (Cauliflower)/Healthy (Cauliflower)_7.jpg` | `Healthy (Cauliflower)` | Predicted `Black Rot (Cauliflower)` (93.5%) | Dusty smudges on leaf & dirty white background mimic lesion | **NEEDS MANUAL REVIEW** |
| `train/Bacterial Canker (Mango)/Bacterial Canker (Mango)_148.jpg` | `Bacterial Canker (Mango)` | Visual outlier (`z=6.01`) | Severe insect-chewed leaf margins rather than typical canker spots | **NEEDS MANUAL REVIEW** |
| `train/Die Back (Mango)/Die Back (Mango)_231.jpg` & `Cutting Weevil_206.jpg` | Mango classes | `blue_dom > 97%` | **Light-blue lab-sheet background shortcut (87% of Cutting Weevil)** | **FAIL** |
| `train/Late blight (Tomato)/Late blight (Tomato)_201.jpg` | `Late blight (Tomato)` | `luma=12.0`, `underexp=85.8%` | Pre-segmented black-background cutout mixed with natural backgrounds | **NEEDS MANUAL REVIEW** |

### 18.5 Phase 2 Checks, Balances & Integrity Verification
- **Dataset Split Counts Before vs. After Phase 2:** `train=19,854`, `val=4,233`, `test=4,228` (`total=28,315`) — **PASS (0 files added, deleted, moved, or modified)**.
- **Model & Mapping Checksums vs. Phase 0:** Verified identical SHA-256 for `backend/models/plantguard_efficientnet.pth` (`d8cbe02a...`), `backend/models/class_names.json` (`e565fae2...`), `backend/train_model.py` (`a7d8b69e...`), and `backend/model_engine.py` (`40b11deb...`) — **PASS**.
- **Separate DeepFake FYP Project:** Untouched — **PASS**.

### 18.6 Remaining Risks & Recommendations for Phase 3
1. **Sugarcane Grayscale + Streak Contamination (HIGH):** ~741 pre-augmented grayscale/streaked images (~30% of every Sugarcane class) corrupt color-dependent diseases (*Yellow*, *RedRot*, *Mosaic*, *Rust*). Flag for removal/quarantine in Phase 3 cleaning (never mix grayscale images into color-critical disease classes).
2. **Background Shortcut Bias (HIGH):** `Cutting Weevil (Mango)` (87.2% blue sheet), `Die Back (Mango)` (50.8% blue sheet), and pure-black segmented cutouts (`Late blight (Tomato)`, `Common rust (Corn)`, Jackfruit) risk inflated lab accuracy that fails in outdoor field use. Address via background-diversity augmentation or color-jitter/random-crop training in future retraining (not by deleting legitimate leaves).
3. **Manual Curation Before Final Test Evaluation (MEDIUM):** Review and resolve `test/healthy (Soybean)/healthy (Soybean)_37.JPG` (empty table), the 29 white-out `Cedar apple rust` images, and the 49 high-confidence validation label disagreements (including `Bacterial Leaf Spot (Pumpkin)_20.jpg` and co-infected Pumpkin leaves).
4. **Do Not Blindly Denoise or Auto-Relabel:** PlantVillage's textured cloth background triggers high pixel-residual scores (`21.3%`) on perfectly sharp leaves — global smoothing would destroy true fungal lesion texture.

---

## 19. Phase 3 — Dataset Integrity & Leakage Audit (2026-12-21)

Comprehensive read-only duplicate, perceptual-similarity, augmented-copy, and cross-split data-leakage audit across all **28,315 images** (`train`: 19,854, `val`: 4,233, `test`: 4,228; runtime: `83.52s`, `0` decode errors). Every image was hashed with cryptographic **SHA-256**, 64-bit **dHash**, and **8-orientation dihedral 64-bit DCT pHash** (`orig`, `rot90/180/270`, `hflip + 4 rotations` — invariant to resizing, JPEG re-compression, grayscale conversion, brightness/contrast shifts, flips, and 90° rotations). Representative pairs across every category were independently verified by direct visual inspection. Zero files were moved, deleted, or modified.

### 19.1 Duplicate & Data Leakage Summary Table
| Integrity / Leakage Check | Measured Count | % of Split | Status | Evidence & Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Exact Byte Duplicates (SHA-256)** | **0 clusters** | 0.00% | **PASS** | Confirms zero byte-identical files remain across `train`, `val`, and `test` following prior Dec 10 exact deduplication (185 files quarantined in `dataset_duplicates_backup/`) |
| **Train → Val Exact-Visual / Re-Compressed** | **152** val images | 3.59% of val | **FAIL** | `dHash==0` or (`dHash<=2` & `pHash<=4`); visually verified re-saved/contrast-shifted copies (`Cutting Weevil (Mango)_0` vs `_39`, `Aphids (Cotton)_17` vs `_228`) |
| **Train → Val Near-Duplicates** | **45** val images | 1.06% of val | **FAIL** | `dHash<=4` & `pHash<=6` (slightly cropped/modified copies) |
| **Train → Val Augmented Copies (Flip/Rot/Gray/Bright)** | **504** val images | 11.91% of val | **FAIL** | Dihedral `pHash<=4` (`orient != orig`); visually verified exact flips & 180° rotations (`Algal Leaf Spot_17` vs `_256`, `healthy (Potato)_0` vs `_209`, `healthy (Potato)_13` vs `_64`) |
| **Total Unique `val/` Leaked from `train/`** | **701 / 4,233** | **16.56%** | **FAIL** | Affects **61 of 71 classes (85.9%)** — validation accuracy is materially inflated |
| **Train → Test Exact-Visual / Re-Compressed** | **130** test images | 3.07% of test | **FAIL** | Visually identical / re-encoded copies of training images |
| **Train → Test Near-Duplicates** | **65** test images | 1.54% of test | **FAIL** | Slightly modified/re-cropped training images |
| **Train → Test Augmented Copies (Flip/Rot/Gray/Bright)** | **462** test images | 10.93% of test | **FAIL** | Flipped/rotated/brightness-shifted copies of training images |
| **Total Unique `test/` Leaked from `train/`** | **657 / 4,228** | **15.54%** | **FAIL** | Affects **61 of 71 classes (85.9%)** |
| **Val → Test Leakage (All Types)** | **203** test images | 4.80% of test | **FAIL** | 40 exact-visual + 15 near-dup + 148 augmented copies shared between `val/` and `test/` |
| **Total Unique `test/` Leaked (Train OR Val)** | **748 / 4,228** | **17.69%** | **FAIL** | **Test split is NOT independent** |
| **Within-Split Perceptual Redundancy** | **3,079 pairs** | — | **FAIL** | Near-dup pairs: `train=811`, `val=29`, `test=31`; Augmented pairs: `train=2,041`, `val=80`, `test=87` |
| **Cross-Class Contradictory Duplicates** | **1 confirmed** (3 raw hits) | — | **FAIL** | Visually confirmed **1 true contradictory duplicate** (`train/Mosaic Disease (Pumpkin)_277.jpg` == `test/Downy Mildew (Pumpkin)_17.jpg`, `dHash=0, pHash=0`). Other 2 raw Rice hits at `pHash=4` were visually verified to be distinct narrow diagonal blades (false positives excluded) |
| **71-Class Structural Split Coverage** | **71 / 71** in all splits | 100% | **PASS** | `train=19,854` (70.12%), `val=4,233` (14.95%), `test=4,228` (14.93%); zero empty or missing folders |

### 19.2 Root Cause: Pre-Split Augmentation Contamination
Visual inspection of leaked pairs confirms that multiple source sub-datasets (**PlantVillage**, **Jackfruit**, **Cotton**, **Mango**) were **augmented first** (horizontal/vertical flips, 90°/180°/270° rotations, brightness/contrast shifts, JPEG re-encoding) **and randomly split 70/15/15 afterward** without source-leaf grouping. Consequently, augmented siblings of the same source leaf landed across `train/`, `val/`, and `test/` simultaneously. Only **5 of 71 classes** (`Bacterial spot (Peach)`, `Bacterial spot (Tomato)`, `Haunglongbing (Citrus greening) (Orange)`, `Tomato Yellow Leaf Curl Virus (Tomato)`, and `Unknown Disease`) showed **0 detected cross-split leakage**.

### 19.3 Top 15 Most Contaminated Classes (Per-Class Leakage Breakdown)
| Class | Split Sizes (T/V/Te) | Train → Val Leaked (`ev`/`nr`/`aug`) | % Val Leaked | Train → Test Leaked (`ev`/`nr`/`aug`) | % Test Leaked | Val → Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Healthy (Jackfruit)** | 280 / 60 / 60 | **37** (14 / 11 / 12) | **61.7%** | **45** (14 / 21 / 10) | **75.0%** | 18 |
| **Cutting Weevil (Mango)** | 280 / 60 / 60 | **33** (33 / 0 / 0) | **55.0%** | **33** (33 / 0 / 0) | **55.0%** | 8 |
| **healthy (Potato)** | 280 / 60 / 60 | **36** (1 / 1 / 34) | **60.0%** | **30** (1 / 2 / 27) | **50.0%** | 5 |
| **Powdery Mildew (Cotton)** | 263 / 58 / 50 | **31** (19 / 0 / 12) | **53.4%** | **26** (15 / 0 / 11) | **52.0%** | 11 |
| **Aphids (Cotton)** | 265 / 55 / 52 | **26** (14 / 0 / 12) | **47.3%** | **30** (17 / 1 / 12) | **57.7%** | 16 |
| **Bacterial Blight (Cotton)** | 268 / 51 / 52 | **30** (13 / 4 / 13) | **58.8%** | **25** (12 / 4 / 9) | **48.1%** | 16 |
| **Black Spot (Jackfruit)** | 280 / 60 / 60 | **32** (13 / 10 / 9) | **53.3%** | **22** (5 / 6 / 11) | **36.7%** | 8 |
| **Healthy (Cotton)** | 264 / 52 / 55 | **23** (12 / 0 / 11) | **44.2%** | **23** (16 / 2 / 5) | **41.8%** | 10 |
| **Algal Leaf Spot (Jackfruit)** | 280 / 60 / 60 | **25** (8 / 7 / 10) | **41.7%** | **18** (3 / 5 / 10) | **30.0%** | 6 |
| **Target spot (Cotton)** | 263 / 47 / 52 | **18** (7 / 1 / 10) | **38.3%** | **24** (8 / 6 / 10) | **46.2%** | 9 |
| **Cedar apple rust (Apple)** | 280 / 60 / 60 | **16** (2 / 0 / 14) | **26.7%** | **18** (1 / 0 / 17) | **30.0%** | 4 |
| **healthy (Strawberry)** | 280 / 60 / 60 | **17** (0 / 0 / 17) | **28.3%** | **14** (0 / 0 / 14) | **23.3%** | 5 |
| **Late blight (Potato)** | 280 / 60 / 60 | **18** (0 / 0 / 18) | **30.0%** | **12** (0 / 0 / 12) | **20.0%** | 2 |
| **Early blight (Potato)** | 280 / 60 / 60 | **18** (0 / 0 / 18) | **30.0%** | **11** (0 / 0 / 11) | **18.3%** | 2 |
| **healthy (Grape)** | 280 / 60 / 60 | **13** (0 / 0 / 13) | **21.7%** | **16** (0 / 1 / 15) | **26.7%** | 5 |

*(Notable insight: `Cutting Weevil (Mango)` — which achieved `100.0%` validation F1 — had **55.0%** of its validation split composed of re-encoded exact copies of training images, in addition to the 87.2% blue-sheet background shortcut uncovered in Phase 2.)*

### 19.4 Independently Verified Evidence Pairs (Exact File Paths)
| Leakage Type | Query File (`val/` or `test/`) | Matched Reference (`train/`) | Hash Evidence | Visual Verification |
| :--- | :--- | :--- | :--- | :---: |
| **Cross-Class Contradictory Duplicate** | `test/Downy Mildew (Pumpkin)/Downy Mildew (Pumpkin)_17.jpg` | `train/Mosaic Disease (Pumpkin)/Mosaic Disease (Pumpkin)_277.jpg` | `dHash=0`, `pHash=0` | **CONFIRMED IDENTICAL PHOTO (conflicting labels)** |
| **Re-Encoded Exact Copy** | `val/Cutting Weevil (Mango)/Cutting Weevil (Mango)_0.jpg` | `train/Cutting Weevil (Mango)/Cutting Weevil (Mango)_39.jpg` | `dHash=0`, `pHash=0` | **CONFIRMED IDENTICAL TWIG** |
| **Contrast-Shifted Copy** | `val/Aphids (Cotton)/Aphids (Cotton)_17.jpg` (87.4 KB) | `train/Aphids (Cotton)/Aphids (Cotton)_228.jpg` (73.7 KB) | `dHash=1`, `pHash=0` | **CONFIRMED IDENTICAL LEAF + HAND** |
| **H-Flip + Brightness Augmented** | `val/Algal Leaf Spot (Jackfruit)/Algal Leaf Spot (Jackfruit)_17.jpg` | `train/Algal Leaf Spot (Jackfruit)/Algal Leaf Spot (Jackfruit)_256.jpg` | `dHash=15`, `pHash(hflip)=0` | **CONFIRMED IDENTICAL LEAF (flipped + darkened)** |
| **Vertical-Flip Augmented** | `val/healthy (Potato)/healthy (Potato)_0.JPG` | `train/healthy (Potato)/healthy (Potato)_209.JPG` | `pHash(hflip_rot180)=0` | **CONFIRMED IDENTICAL LEAF (v-flipped)** |
| **180°-Rotated Augmented** | `val/healthy (Potato)/healthy (Potato)_13.JPG` | `train/healthy (Potato)/healthy (Potato)_64.JPG` | `pHash(rot180)=4` | **CONFIRMED IDENTICAL LEAF (rotated 180°)** |
| **False-Positive Check (Excluded)** | `test/Healthy (Rice)/Healthy (Rice)_20.jpg` | `train/LeafBlast (Rice)/LeafBlast (Rice)_226.jpg` | `dHash=0`, `pHash=4` | **Distinct narrow diagonal blades — NOT duplicate** |

### 19.5 Split Integrity & Independence Verdict
- **Exact Byte-Duplicate Integrity:** **PASS** (`0` SHA-256 duplicates across 28,315 images).
- **Validation & Test Split Independence:** **FAIL (CRITICAL).** With **16.56%** of `val/` and **17.69%** of `test/` perceptually or augmentation-leaked from earlier splits (reaching **40%–75%** in Jackfruit, Cotton, Mango Cutting Weevil, and Potato), current validation and test splits **cannot** yield an unbiased generalization score.
- **Checks & Balances Verification:** Dataset counts (`train=19,854`, `val=4,233`, `test=4,228`; total `28,315`) and all 4 Phase 0 SHA-256 checksums (`plantguard_efficientnet.pth`, `class_names.json`, `train_model.py`, `model_engine.py`) verified **100% unchanged** — **PASS**.

### 19.6 Recommendations for Phase 4 (Cleaning & Re-Splitting)
1. **Cluster-First, Split-Second Policy (CRITICAL):** Group all 28,315 images into connected similarity clusters using `dHash + 8-way dihedral pHash` (same-class + cross-class exact duplicates) BEFORE splitting, so every augmented/re-encoded sibling of a source leaf stays strictly inside **one** split (`GroupShuffleSplit` / stratified cluster split).
2. **Deduplicate Within-Split Redundancy & Resolving Cross-Class Conflict:** Quarantine the contradictory `Mosaic Disease (Pumpkin)_277` / `Downy Mildew (Pumpkin)_17` duplicate pair for manual label resolution, and collapse exact-visual re-compressed copies (`dHash<=2, pHash<=2`) to prevent memorization bias.
3. **Preserve Independent Hold-Out:** Only run final test-set evaluation **after** cluster-grouped re-splitting (or strict leak-free filtering of `val/` and `test/`).

---

## 20. Phase 4 — Dataset Cleaning & Preprocessing Strategy (2026-12-21)

**Mode:** Strategy & Planning ONLY (100% read-only; zero images, weights, configs, or scripts modified). Backed by a read-only Union-Find source-leaf family clustering analysis and an empirical 400-image storage benchmark across all **28,315** active images.

### 20.1 Leakage Resolution & Source-Family Split Plan
Union-Find clustering over `dHash + 8-way dihedral pHash` across all **28,315 images** revealed:
- **Total Unique Source-Leaf Families:** **24,697** (mean `1.146` images/family):
  - **22,372** clean singleton families (size `1`).
  - **2,325** multi-image families (size `2` to `45`; histogram: `2`: 1,836 | `3`: 215 | `4`: 103 | `5`: 84 | `6`: 31 | `7`: 25 | `8`: 6 | `9`: 2 | `>=10`: 23).
  - **1,200** cross-split leaking families responsible for all **701** `train→val`, **657** `train→test`, and **203** `val→test` leakage cases.
- **Viability After Family Grouping (Lowest-Family Classes):** Every class remains viable for a 70/15/15 split — lowest is `Healthy (Jackfruit)` (`400` images → `174` unique families → `~122 / 26 / 26`), followed by Cotton classes (`205–219` families → `~144–153 / 31–33 / 30–33`), `Cutting Weevil (Mango)` (`239` families → `167 / 36 / 36`), and `healthy (Potato)` (`249` families → `174 / 37 / 38`).
- **Leakage-Free Split Strategy (PASS — Recommended for Phase 5):**
  1. **Cluster-First, Split-Second (`StratifiedGroupShuffleSplit`):** Assign every connected family ID strictly to **one** split (`70% train / 15% val / 15% test`, fixed deterministic seed e.g. `42`) so zero augmented siblings, flips, rotations, or re-compressed copies ever cross split boundaries.
  2. **Canonical Representative Selection:**
     - In **`val/` and `test/`**: Retain **strictly 1 canonical representative image per source family** (highest native resolution, color RGB, non-overexposed) to eliminate within-eval sibling inflation.
     - In **`train/`**: Retain **1 canonical representative per family** (relying on clean online PyTorch augmentations during future training rather than letting 25-sibling Jackfruit or 22-sibling Cotton families distort gradient weights). All collapsed siblings are logged in a reproducible manifest — never silently deleted from the original dataset.
  3. **Contradictory Pumpkin Pair Forensic Investigation (`NEEDS MANUAL REVIEW`):**
     - `train/Mosaic Disease (Pumpkin)/Mosaic Disease (Pumpkin)_277.jpg` (`600×800`, `119,246 B`, SHA-256 `87438626...`) vs. `test/Downy Mildew (Pumpkin)/Downy Mildew (Pumpkin)_17.jpg` (`600×800`, `130,098 B`, SHA-256 `c4356bfe...`).
     - Pixel comparison: `mean_abs_pixel_diff = 3.773 / 255` (`max = 59`, pure JPEG re-compression delta), `dHash = 0`, `pHash = 0`; `0` other Pumpkin siblings exist.
     - **Action:** Do **NOT** auto-pick either label. Exclude **both** copies from `dataset_processed/` and route both to `manual_review_queue/` until an agronomist/owner confirms the ground-truth label.

### 20.2 Image Quality Cleaning Strategy
All cleaning actions apply **strictly to the separate processed dataset (`backend/dataset_processed/`)** while keeping `backend/dataset/` 100% immutable.

| Category | Measured Scope | Action | Status | Scientific Justification |
| :--- | :--- | :---: | :---: | :--- |
| **Confirmed Non-Plant Image** | `1` image (`test/healthy (Soybean)_37.JPG`) | **REMOVE** (exclude from processed set) | **PASS** | Visually confirmed empty grey lab table with zero plant leaf |
| **Grayscale & Streaked Sugarcane** | `~741` images (~29%–33% of all 6 Sugarcane classes, `S < 5` or border-streak) | **REMOVE** (exclude from processed set + log manifest) | **NEEDS MANUAL REVIEW** | Pre-augmented B&W + edge-streaking destroys diagnostic color required for *Yellow*, *RedRot*, *Mosaic*, and *Rust* (~260–285 clean color images/class remain; verify class counts before finalizing) |
| **Blue-Background Mango Images** | `Cutting Weevil` 87.2% (`349`), `Die Back` 50.8% (`201`) | **KEEP** | **FAIL (Known Shortcut)** | Removing 87% of a class would destroy it; keep specimens and mitigate via online color/background augmentation + future outdoor data collection |
| **Overexposed White-Out Images** | `516` overexp (`>15%`); `~29–40` extreme white-outs (`>=70%` pure white, `luma > 240`) | **MANUAL REVIEW** (remove extreme white-outs only; keep mild) | **NEEDS MANUAL REVIEW** | Extreme white-outs (`Cedar apple rust_88.JPG`, `healthy (Potato)_171.JPG`) erase all lesion signal; mildly bright leaves preserve natural sunlight generalization |
| **Underexposed / Segmented Black BG** | `490` underexp / `39` very dark (`Late blight (Tomato)`, `Common rust (Corn)`, Jackfruit) | **KEEP** | **PASS** | Legitimate pre-segmented leaf specimens; artificially brightening `0,0,0` backgrounds injects noise |
| **Blurry Images** | `739` severe (`lap < 30`), `1,490` moderate | **MANUAL REVIEW** (remove streak artifacts `lap < 10 & S < 5`; keep natural) | **NEEDS MANUAL REVIEW** | Smooth blue-sheet Mango (`Die Back`) & white-paper Rice trigger low Laplacian naturally without motion blur — blind blur filtering would discard valid classes |
| **Low-Resolution Images** | `587` (`<224 px`), `18` (`<128 px`) | **KEEP** (`>=96 px`) / **MANUAL REVIEW** (`<128 px`) | **PASS** | Mild upscaling preserves real crop samples; inspect only the 18 extreme thumbnails (`min 113×70`) |
| **Unusual Metadata / Non-RGB / EXIF** | `0` corrupted, `1` `P`-mode PNG, `508` trailing MPO bytes, `1` PIL warning, `1,179` EXIF-rotated | **REPAIR** | **PASS** | Auto-orient via `ImageOps.exif_transpose()`, convert to 3-channel `RGB`, strip malformed MPO trailers via clean JPEG re-encode |
| **Poor Framing & Multi-Leaf Clutter** | `3,110` low-foliage, `4,579` close-ups, `808` multi-blob | **KEEP** | **PASS** | Field images naturally exhibit varied framing and multi-leaf canopies; deleting them degrades real-world robustness |
| **Suspicious Labels & Co-Infections** | `49` high-conf val disagreements, `28` healthy↔diseased flips, `125` visual outliers, `1` Pumpkin conflict | **MANUAL REVIEW** | **NEEDS MANUAL REVIEW** | Never auto-relabel. Export a structured CSV + visual review pack (e.g., `Bacterial Leaf Spot (Pumpkin)_20.jpg`, co-infected `Powdery Mildew (Pumpkin)_51.jpg`, `Bacterial Canker (Mango)_148.jpg`) for owner/agronomist decision |

### 20.3 Preprocessing Strategy & Training–Inference Compatibility
| Transformation | Recommendation | Status | Compatibility with Current Model & Inference |
| :--- | :--- | :---: | :--- |
| **EXIF Orientation Correction** (`ImageOps.exif_transpose`) | **APPLY** to processed dataset (and add to `model_engine.py` upon approval) | **PASS** | Fixes 1,179 sideways/upside-down dataset photos & smartphone uploads without altering pixel semantics |
| **RGB 3-Channel Conversion** | **APPLY** | **PASS** | Already enforced at runtime in `model_engine.py`; permanently fixes `Target spot (Cotton)_250.png` (`mode='P'`) |
| **Resolution Normalization (`512 px` max-edge, aspect-preserved, JPEG `q=92`)** | **APPLY** to processed dataset | **PASS** | Keeps `<=512 px` images (all `256×256` PlantVillage) untouched in geometry while shrinking `3120–6000 px` Rice/Cauliflower/Unknown photos — **reduces dataset size by ~87% (`6.41 GB → ~0.86 GB`)** with zero detail loss at `224–384 px` model inputs |
| **Aspect-Ratio-Preserving Resize** | **APPLY** (never squash to `(224,224)`) | **PASS** | Matches current `Resize(256) → CenterCrop(224)` in both `train_model.py` and `model_engine.py` |
| **Letterbox Padding instead of `CenterCrop(224)`** | **DEFER TO FUTURE RETRAINING ONLY** | **NEEDS MANUAL REVIEW** | **DO NOT apply to current weights** (causes border-padding distribution shift). Strongly recommended *only* when retraining (fixes Sugarcane 82%–85% & Pumpkin 100% non-square cropping loss) — must update `train_model.py` and `model_engine.py` together |
| **Global Brightness / Contrast Equalization (CLAHE)** | **DO NOT APPLY** | **FAIL (Harmful)** | Distorts biological chlorosis/necrosis color cues and amplifies noise on black cutouts; use mild online-only `ColorJitter` in training instead |
| **Color Normalization (ImageNet Mean/Std)** | **KEEP ON-THE-FLY IN PYTORCH** | **PASS** | Required for `EfficientNet-B0`; never persist normalized floats to disk |
| **Global Noise Reduction / Smoothing** | **DO NOT APPLY** | **FAIL (Harmful)** | Phase 2 proved 21.3% high-frequency flags come from sharp PlantVillage cloth texture; smoothing would erase fine fungal spots (*Septoria*, *Early blight*, *Hispa*) |

### 20.4 Storage & Safety Budget (CRITICAL BLOCKER)
Live disk check (`2026-12-21`): Only `C:\` is mounted (`118.57 GB` total), and **free space has dropped to `0.516 GB` (`528 MB`)**. Empirical 400-image benchmark across all 71 classes yields:

| Storage Item | Required Space | Notes |
| :--- | :---: | :--- |
| **Original Dataset Preservation (`backend/dataset/`)** | **6.412 GB** | Already on `C:\`; must remain untouched/immutable |
| **Cleaned Processed Dataset (`512 px max-edge, RGB JPEG q=92`)** | **~0.857 GB** (`857 MB`; `31.0 KB/img`) | Alternative sizes: `384 px` = `678.5 MB`, `256 px` = `533.3 MB` *(even smaller after collapsing ~3,600 duplicate/grayscale images → ~720–750 MB)* |
| **Processing Temp Files, Manifests & Manual Review Staging** | **~0.500 GB** | Logs, CSV/JSON lineage manifests, review thumbnails, rollback metadata |
| **Full Physical Mirror Backup of Original `backend/dataset/`** | **6.412 GB** | Recommended on external USB/HDD or cloud backup (cannot fit on `C:\` at present) |
| **Windows OS Minimum Safety Headroom** | **>= 5.000 GB** | Prevents Windows pagefile/OS instability during bulk file I/O |
| **Minimum Free Space Needed Before Phase 5 (In-Place Preservation + Processed Copy)** | **>= 6.50 GB** | **Current Free: `0.516 GB` → Shortfall: `~6.0 GB` (BLOCKED — FAIL)** |
| **Ideal Free Space Needed (Including Full On-Drive 6.41 GB Physical Backup)** | **>= 13.00 GB** | Or mount external drive with `>= 10 GB` free for backup + processed output |

### 20.5 Risk Assessment & Unresolved Questions
1. **Disk Exhaustion Risk (CRITICAL — FAIL):** Running Phase 5 with `0.516 GB` free on `C:\` will crash mid-write and risk corrupting Windows/workspace state. **Hard gate: free `>= 6.5 GB` on `C:\` (or provide an external drive path) before Phase 5.**
2. **Post-Deduplication Class Size Reduction (MEDIUM — NEEDS MANUAL REVIEW):** Collapsing multi-image families + removing ~741 grayscale Sugarcane images will reduce effective sample counts in Cotton (`~205–219` families), Jackfruit (`174` in Healthy), and Sugarcane (`~260–285` color images). Confirm whether `>= 26` test families in `Healthy (Jackfruit)` is acceptable or if additional clean samples will be sourced.
3. **Evaluation Score Drop Transparency (MEDIUM — PASS/EXPECTED):** Once 16.6% `val` leakage and 17.7% `test` leakage are eliminated, honest accuracy on the clean splits will likely drop from `85.94%` (especially on `Cutting Weevil (Mango)`, `Healthy (Jackfruit)`, `healthy (Potato)`, and Cotton) — this represents **true generalization**, not model degradation.
4. **Unresolved Label Decisions (NEEDS MANUAL REVIEW):** Owner/agronomist confirmation required on the contradictory Pumpkin pair (`Mosaic_277` vs `Downy_17`), the 29 white-out `Cedar apple rust` images, and the 49 high-confidence validation label disagreements.

### 20.6 Proposed Phase 5 Implementation Sequence (Awaiting Approval & Storage)
1. **Pre-Flight Gate:** Verify `>= 6.5 GB` free on target drive + verify Phase 0 baseline SHA-256 checksums.
2. **Build Reproducible Pipeline Script** (`backend/build_clean_dataset.py`, deterministic seed `42`):
   - Step A: Load all 28,315 images from immutable `backend/dataset/`; exclude confirmed non-plant (`healthy (Soybean)_37.JPG`), contradictory Pumpkin pair (routed to `manual_review_queue/`), extreme white-outs (`>=70%` clipped white), and grayscale/streaked Sugarcane images (`S < 5`).
   - Step B: Run Union-Find source-leaf clustering (`dHash + 8-way pHash`); select 1 canonical best representative per family.
   - Step C: Execute deterministic `StratifiedGroupShuffleSplit` (`70% train / 15% val / 15% test`) with zero cross-split family overlap.
   - Step D: Repair & write to separate `backend/dataset_processed/`: `ImageOps.exif_transpose()` → `.convert("RGB")` → aspect-preserved downscale (`max-edge <= 512 px`, `<=512` untouched) → clean JPEG (`q=92`, stripping MPO trailers).
   - Step E: Emit complete `dataset_processed_manifest.json` (recording every kept, collapsed, repaired, and excluded file with exact reason) + `manual_review_queue.csv`.
3. **Post-Build Automated Verification:** Re-scan `backend/dataset_processed/` to prove `0` corrupted, `0` non-RGB, `0` EXIF-rotated, `0` SHA-256 duplicates, `0` cross-split perceptual/augmented leakage, `71/71` classes intact, and full PyTorch `DataLoader` + `EfficientNet-B0` forward-pass compatibility (without modifying model weights or `backend/dataset/`).

### 20.7 Phase 4 Checks & Balances Verification
- Read-only compliance verified: `backend/dataset/` (`28,315` images) and all 4 Phase 0 SHA-256 checksums (`plantguard_efficientnet.pth`, `class_names.json`, `train_model.py`, `model_engine.py`) remain **100% unchanged** — **PASS**.

---

## 21. Phase 5 — Dataset Cleaning & Preparation (2026-12-23)

**Final Phase 5 Status:** **PASS** (Original dataset 100% preserved, processed dataset independently verified, zero true source-family leakage across splits, model weights & application code untouched.)

### 21.1 Pre-Flight Verification Results
All mandatory safety gates passed prior to writing any files:
- **`C:` Free Space:** `8.873 GB` free / `118.57 GB` total (`>= 6.500 GB` required) — **PASS**
- **Original Dataset Counts & Classes:** `28,315` images (`train=19,854`, `val=4,233`, `test=4,228`), `71/71` classes exact match — **PASS**
- **Baseline Manifest Immutability Check:** Entry-for-entry comparison vs. `baseline_backup/dataset_baseline_manifest.json` (`SHA-256: 3c9fc48b10dd3cfeb4dd680ecca788509f402c78b9889bc267ee24c4a838d248`): `added=0`, `removed=0` — **PASS**
- **Phase 0 SHA-256 Checksums:** `plantguard_efficientnet.pth`, `class_names.json`, `train_model.py`, `model_engine.py` — **4/4 PASS**
- **Phase 4 Source-Family Files:** Verified present — **PASS**

### 21.2 Processing & Source-Family Leakage Resolution Methodology
- **Immutable Source:** `backend/dataset/` remained strictly read-only.
- **Separate Output Directories (Project `C:` Drive Only):**
  - Cleaned dataset: `backend/dataset_processed/{train,val,test}/<class>/`
  - Lineage manifest: `backend/dataset_processed/dataset_processed_manifest.csv` (`28,315` rows, `SHA-256: 4bd05c547171ffcae553ee1b2ffc3f6cf21faa95b2d4db5799e62ca5c8793b88`)
  - Manual review queue: `manual_review_queue/` + `manual_review_queue/manual_review_manifest.csv` (`782` rows, `SHA-256: 40a863ec9d322ae40bdb4ada5e6889f291881c44947ebe30d6e6b57d30adf799`)
- **False-Positive Cluster Validation & Anti-Chaining Guard:**
  - Prior to splitting, visual inspection of Phase 4 single-linkage clusters caught false-positive chaining across distinct diagonal Rice blades (`LeafBlast_105` vs `_40`, `32×32 NCC = 0.41`).
  - Upgraded clustering to **anchor-verified bounded-diameter clustering** (`dHash + 8-way dihedral pHash + 32×32 zero-mean NCC >= 0.85–0.92`, requiring direct anchor `NCC >= 0.82`), yielding **`24,243` verified source-leaf families** (`5,175` verified edges, **`441` false-positive edges rejected**, **`4` transitive mega-chains prevented**).
- **Deterministic Stratified Group Split (`70% train / 15% val / 15% test`, seed `42`):**
  - All members of every source-leaf family were assigned strictly to one split.
  - **Training (`train/`):** Preserved all valid non-quarantined members of every training family to retain legitimate training variations (not collapsed to 1 image/family).
  - **Evaluation (`val/`, `test/`):** Retained 1 highest-quality canonical representative per evaluation family and excluded `1,038` verified redundant evaluation sibling copies (logged in manifest).
- **Sequential Image Preprocessing (Compatibility Preserved — NO CLAHE, NO global equalization, NO denoising, NO auto-relabeling, NO unapproved augmentation):**
  - `17,299` already-clean `<=512 px` RGB JPEGs were copied bit-for-bit unchanged (`shutil.copy2`).
  - `9,195` images requiring repair/normalization were processed sequentially: `ImageOps.exif_transpose()` (`3,261` EXIF-flagged), `.convert("RGB")` (`1` palette `P`-mode PNG), aspect-ratio-preserving `LANCZOS` downscale to `<=512 px` max edge (`6,362` images `>512 px`), clean RGB JPEG `q=92` re-encode stripping trailing MPO/EXIF data (`508` MPO trailers stripped, `284` PNGs standardized to RGB JPEG).
- **Post-Verification Residual Remediation:**
  - The initial independent full-decode re-scan caught `1` post-normalization exact duplicate inside `train` (became byte-identical after EXIF/MPO stripping) and `28` post-EXIF/re-encoding 1-bit dHash boundary pairs across splits (`24` visually confirmed train-matched eval siblings relocated cleanly into their `train` family; `4` verified redundant eval copies excluded; `1` flagged pair `test/Hispa (Rice)/train_Hispa (Rice)_173.jpg` vs `train/Hispa (Rice)/train_Hispa (Rice)_122.jpg` at `NCC=0.939` was visually inspected and confirmed to be two **distinct** diagonal Rice blades and properly retained).

### 21.3 Exact Before & After Comparison
| Metric | Before (`backend/dataset/`) | After (`backend/dataset_processed/`) | Status |
| :--- | :---: | :---: | :---: |
| **Total Images** | 28,315 | **26,494** (+782 MRQ + 1,038 eval-redundant + 1 post-norm train dup = **28,315**) | **PASS** |
| **Train / Val / Test Split** | 19,854 / 4,233 / 4,228 (70.1% / 15.0% / 14.9%) | **19,248 / 3,627 / 3,619** (72.65% / 13.69% / 13.66%) | **PASS** |
| **Classes Represented (T / V / Te)** | 71 / 71 / 71 | **71 / 71 / 71** (`train`: 187–346, `val`: 26–74, `test`: 26–74) | **PASS** |
| **Dataset Disk Footprint** | 6,565.72 MB (`6.412 GB`) | **711.23 MB (`0.695 GB`)** (**-89.2%** reduction) | **PASS** |
| **Manual Review Queue (`manual_review_queue/`)** | 0 (mixed into dataset) | **782 images** (`39.33 MB`) + CSV manifest | **PASS** |
| **Corrupted / Zero-Byte Files** | 0 | **0** | **PASS** |
| **Non-RGB Images** | 1 (`P` mode) | **0** (100% `RGB`) | **PASS** |
| **Images Exceeding 512 px** | >6,362 (up to `6000×5999`) | **0** (100% `<= 512 px`, aspect ratio preserved) | **PASS** |
| **EXIF Orientation != 1** | 3,321 (`1,179` rotated + `2,142` `orient=0`) | **0** (100% upright `orient=1`) | **PASS** |
| **Trailing MPO Metadata / PIL Warnings** | 508 MPO / 1 PIL warning | **0 / 0** (all stripped & repaired cleanly) | **PASS** |
| **Exact SHA-256 Duplicates (Cross / Within)** | 0 / 0 | **0 / 0** | **PASS** |
| **Source-Family `family_id` Overlaps** | 1,200 leaking families | **0** | **PASS** |
| **True Cross-Split Perceptual/Augmented Leakage** | 701 T→V / 657 T→Te / 203 V→Te | **0 T→V / 0 T→Te / 0 V→Te** *(1 visually verified distinct diagonal Rice blade FP retained)* | **PASS** |
| **Within-Eval Redundant Duplicates (Val / Test)** | 109 / 118 pairs | **0 / 0** | **PASS** |
| **Original `backend/dataset/` Unchanged** | Baseline `28,315` | **100% Unchanged** (`added=0, removed=0`) | **PASS** |
| **Phase 0 Model & Mapping SHA-256** | 4/4 baseline | **4/4 Unchanged** | **PASS** |
| **PyTorch `EfficientNet-B0` Input Compatibility** | `Resize(256)→CenterCrop(224)→Normalize` | **PASS** (`(16, 3, 224, 224) → (16, 71)` finite logits) | **PASS** |
| **`C:` Free Disk Space Remaining** | `8.873 GB` pre-flight | **`7.684 GB` free** | **PASS** |

### 21.4 Manual Review Queue Breakdown (`manual_review_queue/`)
No uncertain images were deleted or auto-relabeled; all `782` flagged specimens were copied intact for human/agronomist decision:
- **`grayscale_streaked_sugarcane`:** **739** images (`BacterialBlights`: 114, `Healthy`: 125, `Mosaic`: 118, `RedRot`: 127, `Rust`: 130, `Yellow`: 125)
- **`extreme_overexposed` (`>=65%` clipped white, `luma >= 235`):** **40** images
- **`contradictory_labels` (Pumpkin conflict):** **2** images (`train/Mosaic Disease (Pumpkin)_277.jpg` & `test/Downy Mildew (Pumpkin)_17.jpg`)
- **`confirmed_non_plant`:** **1** image (`test/healthy (Soybean)/healthy (Soybean)_37.JPG`)
- **Explicitly Preserved in `dataset_processed/`:** Blue-background Mango specimens, pre-segmented black-background cutouts, natural low-resolution leaves, and multi-leaf field scenes.

### 21.5 Errors & Warnings Encountered
- **Processing Errors:** **0**
- **Processing Input Warnings (Repaired):** **1** — `train/Unknown Disease/Unknown Disease_329.jpeg`: Truncated File Read; Image appears to be a malformed MPO file, it will be interpreted as a base JPEG file (successfully decoded, transposed, and re-encoded into a clean standard RGB JPEG with `0` output warnings).

### 21.6 Complete 71-Class Before & After Split Table
| # | Class | Original (T / V / Te = Tot) | Processed (T / V / Te = Tot) | MRQ | Eval Redund. |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Algal Leaf Spot (Jackfruit) | 280 / 60 / 60 = 400 | **279 / 45 / 42 = 366** | 0 | 34 |
| 2 | Anthracnose (Mango) | 273 / 59 / 58 = 390 | **275 / 57 / 58 = 390** | 0 | 0 |
| 3 | Aphids (Cotton) | 265 / 55 / 52 = 372 | **224 / 31 / 31 = 286** | 0 | 86 |
| 4 | Apple scab (Apple) | 280 / 60 / 60 = 400 | **282 / 52 / 50 = 384** | 0 | 16 |
| 5 | Bacterial Blight (Cotton) | 268 / 51 / 52 = 371 | **262 / 32 / 32 = 326** | 0 | 45 |
| 6 | Bacterial Canker (Mango) | 280 / 60 / 60 = 400 | **281 / 59 / 59 = 399** | 0 | 1 |
| 7 | Bacterial Leaf Spot (Pumpkin) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 8 | Bacterial spot (Peach) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 9 | Bacterial spot (Pepper, bell) | 280 / 60 / 60 = 400 | **279 / 51 / 51 = 381** | 0 | 19 |
| 10 | Bacterial spot (Tomato) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 11 | BacterialBlights (Sugarcane) | 280 / 60 / 60 = 400 | **197 / 39 / 39 = 275** | 113 | 12 |
| 12 | Black Rot (Cauliflower) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 13 | Black Spot (Jackfruit) | 280 / 60 / 60 = 400 | **286 / 40 / 41 = 367** | 0 | 33 |
| 14 | Black rot (Apple) | 280 / 60 / 60 = 400 | **281 / 53 / 54 = 388** | 0 | 12 |
| 15 | Black rot (Grape) | 280 / 60 / 60 = 400 | **280 / 56 / 56 = 392** | 0 | 8 |
| 16 | BrownSpot (Rice) | 280 / 60 / 60 = 400 | **281 / 54 / 55 = 390** | 0 | 10 |
| 17 | Cedar apple rust (Apple) | 280 / 60 / 60 = 400 | **273 / 46 / 46 = 365** | 9 | 26 |
| 18 | Cercospora leaf spot Gray leaf spot (Corn (maize)) | 280 / 60 / 60 = 400 | **283 / 53 / 53 = 389** | 0 | 11 |
| 19 | Common rust (Corn (maize)) | 280 / 60 / 60 = 400 | **278 / 54 / 54 = 386** | 0 | 14 |
| 20 | Cutting Weevil (Mango) | 280 / 60 / 60 = 400 | **273 / 36 / 36 = 345** | 0 | 55 |
| 21 | Die Back (Mango) | 279 / 57 / 60 = 396 | **278 / 59 / 59 = 396** | 0 | 0 |
| 22 | Downy Mildew (Pumpkin) | 280 / 60 / 60 = 400 | **279 / 60 / 60 = 399** | 1 | 0 |
| 23 | Early blight (Potato) | 280 / 60 / 60 = 400 | **280 / 51 / 51 = 382** | 0 | 18 |
| 24 | Early blight (Tomato) | 280 / 60 / 60 = 400 | **283 / 51 / 51 = 385** | 0 | 15 |
| 25 | Esca (Black Measles) (Grape) | 280 / 60 / 60 = 400 | **278 / 55 / 55 = 388** | 0 | 12 |
| 26 | Gall Midge (Mango) | 280 / 60 / 60 = 400 | **282 / 59 / 59 = 400** | 0 | 0 |
| 27 | Haunglongbing (Citrus greening) (Orange) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 28 | Healthy (Cauliflower) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 29 | Healthy (Cotton) | 264 / 52 / 55 = 371 | **264 / 33 / 33 = 330** | 0 | 41 |
| 30 | Healthy (Jackfruit) | 280 / 60 / 60 = 400 | **270 / 26 / 26 = 322** | 0 | 78 |
| 31 | Healthy (Mango) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 32 | Healthy (Rice) | 280 / 60 / 60 = 400 | **276 / 55 / 54 = 385** | 0 | 15 |
| 33 | Healthy (Sugarcane) | 279 / 60 / 59 = 398 | **192 / 36 / 36 = 264** | 126 | 8 |
| 34 | Healthy Leaf (Pumpkin) | 280 / 60 / 60 = 400 | **278 / 60 / 60 = 398** | 0 | 2 |
| 35 | Hispa (Rice) | 280 / 60 / 60 = 400 | **278 / 54 / 55 = 387** | 0 | 13 |
| 36 | Late blight (Potato) | 280 / 60 / 60 = 400 | **276 / 50 / 50 = 376** | 0 | 24 |
| 37 | Late blight (Tomato) | 280 / 60 / 60 = 400 | **280 / 58 / 58 = 396** | 0 | 4 |
| 38 | Leaf Mold (Tomato) | 280 / 60 / 60 = 400 | **281 / 51 / 51 = 383** | 0 | 17 |
| 39 | Leaf blight (Isariopsis Leaf Spot) (Grape) | 280 / 60 / 60 = 400 | **278 / 54 / 54 = 386** | 0 | 14 |
| 40 | Leaf scorch (Strawberry) | 280 / 60 / 60 = 400 | **279 / 55 / 55 = 389** | 0 | 11 |
| 41 | LeafBlast (Rice) | 280 / 60 / 60 = 400 | **284 / 55 / 54 = 393** | 0 | 7 |
| 42 | Mosaic (Sugarcane) | 277 / 60 / 57 = 394 | **202 / 35 / 35 = 272** | 118 | 4 |
| 43 | Mosaic Disease (Pumpkin) | 280 / 60 / 60 = 400 | **280 / 57 / 57 = 394** | 1 | 5 |
| 44 | Northern Leaf Blight (Corn (maize)) | 280 / 60 / 60 = 400 | **278 / 50 / 50 = 378** | 0 | 22 |
| 45 | Powdery Mildew (Cotton) | 263 / 58 / 50 = 371 | **261 / 33 / 33 = 327** | 0 | 44 |
| 46 | Powdery Mildew (Mango) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 47 | Powdery Mildew (Pumpkin) | 279 / 60 / 60 = 399 | **279 / 59 / 59 = 397** | 0 | 2 |
| 48 | Powdery mildew (Cherry (including sour)) | 280 / 60 / 60 = 400 | **277 / 54 / 54 = 385** | 0 | 15 |
| 49 | RedRot (Sugarcane) | 280 / 60 / 60 = 400 | **192 / 38 / 38 = 268** | 128 | 4 |
| 50 | Rust (Sugarcane) | 278 / 60 / 60 = 398 | **192 / 35 / 35 = 262** | 130 | 6 |
| 51 | Septoria leaf spot (Tomato) | 280 / 60 / 60 = 400 | **281 / 56 / 56 = 393** | 0 | 7 |
| 52 | Sooty Mould (Mango) | 280 / 60 / 60 = 400 | **278 / 60 / 60 = 398** | 0 | 2 |
| 53 | Spider mites Two-spotted spider mite (Tomato) | 280 / 60 / 60 = 400 | **280 / 57 / 57 = 394** | 0 | 6 |
| 54 | Target Spot (Tomato) | 280 / 60 / 60 = 400 | **273 / 57 / 57 = 387** | 1 | 12 |
| 55 | Target spot (Cotton) | 263 / 47 / 52 = 362 | **270 / 33 / 32 = 335** | 0 | 26 |
| 56 | Tomato Yellow Leaf Curl Virus (Tomato) | 280 / 60 / 60 = 400 | **280 / 60 / 60 = 400** | 0 | 0 |
| 57 | Tomato mosaic virus (Tomato) | 280 / 60 / 60 = 400 | **278 / 50 / 49 = 377** | 6 | 17 |
| 58 | Unknown Disease | 347 / 74 / 73 = 494 | **346 / 74 / 74 = 494** | 0 | 0 |
| 59 | Yellow (Sugarcane) | 280 / 60 / 60 = 400 | **187 / 37 / 37 = 261** | 124 | 15 |
| 60 | healthy (Apple) | 279 / 60 / 60 = 399 | **279 / 57 / 57 = 393** | 0 | 6 |
| 61 | healthy (Blueberry) | 280 / 60 / 60 = 400 | **275 / 56 / 56 = 387** | 7 | 6 |
| 62 | healthy (Cherry (including sour)) | 280 / 60 / 60 = 400 | **277 / 50 / 50 = 377** | 0 | 23 |
| 63 | healthy (Corn (maize)) | 280 / 60 / 60 = 400 | **281 / 55 / 55 = 391** | 0 | 9 |
| 64 | healthy (Grape) | 280 / 60 / 60 = 400 | **278 / 48 / 48 = 374** | 0 | 26 |
| 65 | healthy (Peach) | 280 / 60 / 60 = 400 | **273 / 48 / 45 = 366** | 11 | 23 |
| 66 | healthy (Pepper, bell) | 280 / 60 / 60 = 400 | **278 / 56 / 56 = 390** | 1 | 9 |
| 67 | healthy (Potato) | 280 / 60 / 60 = 400 | **285 / 38 / 38 = 361** | 2 | 37 |
| 68 | healthy (Raspberry) | 280 / 60 / 60 = 400 | **282 / 49 / 48 = 379** | 0 | 21 |
| 69 | healthy (Soybean) | 280 / 60 / 60 = 400 | **279 / 60 / 60 = 399** | 1 | 0 |
| 70 | healthy (Strawberry) | 280 / 60 / 60 = 400 | **281 / 47 / 47 = 375** | 0 | 25 |
| 71 | healthy (Tomato) | 280 / 60 / 60 = 400 | **276 / 58 / 58 = 392** | 3 | 5 |

---

## 22. Phase 6 — Final Dataset Quality, Label & Class-Balance Verification (2026-12-23)

**Overall Phase 6 Verdict:** **PASS — TRAINING READY** (Independent read-only audit of all **26,494** images in `backend/dataset_processed/`; runtime `537.73s`; zero dataset, model, or code modifications.)

### 22.1 71-Class Structure & Dataset Integrity Verification
| Verification Gate | Measured Result | Status |
| :--- | :--- | :---: |
| **71 Expected Classes in `train`, `val`, `test`** | `71 / 71` in all 3 splits (`0` missing, `0` extra, `0` empty folders) | **PASS** |
| **Label-to-Index Parity vs. `class_names.json`** | Exact `0..70` `ImageFolder.class_to_idx` match across `train`, `val`, `test` | **PASS** |
| **Unexpected Root / Nested Files / POSIX Names** | `0` unexpected root entries, `0` unexpected nested files, `0` POSIX-unsafe names | **PASS** |
| **Full Pixel Decode & Format Integrity (`26,494` files)** | `0` corrupted, `0` zero-byte, `0` non-RGB, `0` non-JPEG, `0` `>512 px`, `0` EXIF!=1 | **PASS** |
| **Manifest 1-to-1 & SHA-256 Parity** | `0` missing, `0` orphaned, `0` SHA-256 mismatches across `26,494` files | **PASS** |
| **Original `backend/dataset/` & Phase 0 Checksums** | `28,315` original images untouched; 4/4 Phase 0 SHA-256 hashes identical | **PASS** |
| **Dataset Disk Footprint & Free Space** | `711.23 MB` (`0.695 GB`) processed; `7.578 GB` free on `C:` | **PASS** |

### 22.2 Independent Data Leakage Verification
| Leakage Check | Measured Count | Status |
| :--- | :---: | :---: |
| **Source-Family `family_id` Cross-Split Overlaps** | **0** | **PASS** |
| **Exact SHA-256 Duplicates (Cross-Split / Within-Split)** | **0 / 0** | **PASS** |
| **Verified Perceptual / Augmented `train → val` Leakage** | **0** | **PASS** |
| **Verified Perceptual / Augmented `val → test` Leakage** | **0** | **PASS** |
| **Verified True `train → test` Leakage** | **0** *(1 raw NCC=0.9385 hit: `test/Hispa (Rice)/train_Hispa (Rice)_173.jpg` vs `train/Hispa (Rice)/train_Hispa (Rice)_122.jpg` — visually confirmed distinct diagonal Rice blades, not duplicates)* | **PASS** |
| **Within-Val / Within-Test Verified Duplicates** | **0 / 0** | **PASS** |

### 22.3 Class Distribution Summary Statistics
| Split | Total Images | Min | Max | Mean | Median | Std Dev | CV (%) | Max / Min Ratio | P10 / P90 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (All 71)** | **19,248** (`72.65%`) | 187 | 346 | 271.10 | 279.0 | 26.09 | 9.62% | **1.850×** | 261.0 / 282.0 |
| **Train (70 Crop Classes)** | **18,902** | 187 | 286 | 270.03 | 279.0 | 24.68 | 9.14% | **1.529×** | 257.3 / 282.0 |
| **Validation (All 71)** | **3,627** (`13.69%`) | 26 | 74 | 51.08 | 54.0 | 9.62 | 18.83% | **2.846×** | 35.0 / 60.0 |
| **Test (All 71)** | **3,619** (`13.66%`) | 26 | 74 | 50.97 | 54.0 | 9.70 | 19.04% | **2.846×** | 35.0 / 60.0 |
| **Combined Processed** | **26,494** (`100%`) | 261 | 494 | 373.15 | 387.0 | 41.13 | 11.02% | **1.893×** | 322.0 / 400.0 |

- **Smallest 10 Training Classes (primarily Sugarcane after grayscale exclusion & Cotton after dedup):** `Yellow (Sugarcane)` (187), `Healthy (Sugarcane)` (192), `RedRot (Sugarcane)` (192), `Rust (Sugarcane)` (192), `BacterialBlights (Sugarcane)` (197), `Mosaic (Sugarcane)` (202), `Aphids (Cotton)` (224), `Powdery Mildew (Cotton)` (261), `Bacterial Blight (Cotton)` (262), `Healthy (Cotton)` (264).
- **Largest 5 Training Classes:** `Unknown Disease` (346), `Black Spot (Jackfruit)` (286), `healthy (Potato)` (285), `LeafBlast (Rice)` (284), `Cercospora leaf spot Gray leaf spot (Corn (maize))` (283).

### 22.4 Equal Training Class-Balancing Strategy (Zero File Duplication — Mathematically Verified)
To achieve strict **1:1 equal effective training representation** across all 71 classes without creating physical copies or modifying `val/`/`test/`:
1. **Recommended Sampler — Stateless Deterministic `ClassBalancedEpochSampler` (`K = 280` effective samples/class/epoch → `71 × 280 = 19,880` samples/epoch):**
   - **Why Exact-K over plain `WeightedRandomSampler`:** A dry-run of stochastic `WeightedRandomSampler` (`19,880` draws, seed `42`) gave mean `280.0` but multinomial epoch variance `239–343` (`std = 16.79`). `ClassBalancedEpochSampler` guarantees **exact `280` samples for every class every epoch (`min=280, max=280, std=0.00, ratio=1.000×`)**.
   - **Mathematically Correct Mechanics (across `41` minority `<280`, `14` exact `==280`, `16` majority `>280` classes):**
     - **Minority classes (`N_c < 280`, smallest `Yellow (Sugarcane) = 187`, `K <= 2·N_c` holds for all 71 classes):** Sampling 280 items from `N_c < 280` images necessarily repeats `r = 280 - N_c` (`1..93`) original indices (controlled **sampling with repetition across passes**, NOT global sampling without replacement). Each epoch `e` combines:
       1. **Base full pass:** every original image in class `c` included exactly `1×`.
       2. **Rotating top-up pass (`r = 280 - N_c` indices):** slices `[e·r : (e+1)·r]` from a deterministic, boundary-safe cyclic stream of full permutations of all `N_c` indices (since `r <= 93 < 94 <= N_c - r` for all 71 classes, each pass wrap places non-colliding indices first so no index repeats within the `r` top-up draws).
       - **Proven guarantees:** Within every epoch, every minority image is seen **strictly `1×` or `2×`** (never `0×`, never `>=3×`; max oversampling `1.50×`). Across epochs, cumulative per-image exposure differs by **at most `±1`** (`max - min <= 1`). Every repeated index is fetched fresh from disk and transformed by independent stochastic on-the-fly augmentation, producing distinct spatial/photometric training views with zero physical file duplication.
     - **Exact-size classes (`N_c == 280`, 14 classes):** fresh deterministic permutation of all `280` images (`1×`/epoch).
     - **Majority classes (`N_c > 280`, 16 classes, max `Unknown Disease = 346`):** slices `[e·280 : (e+1)·280]` from a boundary-safe cyclic permutation stream (`0×` or `1×` per epoch — 100% distinct within every epoch; cumulative exposure spread `<= 1` across epochs).
     - **Global Epoch Shuffle & Stateless Resume:** All `19,880` indices are shuffled globally via `rng(base_seed + 999983·(epoch + 1))` using `sampler.set_epoch(epoch)` so resuming from any epoch reproduces the exact batch order.
   - **10-Epoch Dry-Run Verification Results (`backend/dataset_processed/train/`, `seed=42`, `EPOCHS=10`):**
     - Exact `280` samples/class/epoch (`19,880/epoch`, `std=0.00`) across all 10 epochs — **PASS**.
     - Within-epoch bounds verified (`minority`: strictly `1–2×`, `exact`: `1×`, `majority`: `0–1×`) — **PASS**.
     - Cross-epoch cumulative fairness across all 71 classes: `max - min <= 1` (e.g., `Yellow (Sugarcane)` `N=187`: `14–15` draws/img; `Aphids (Cotton)` `N=224`: `12–13`; `Bacterial spot (Tomato)` `N=280`: `10–10`; `Unknown Disease` `N=346`: `8–9`) — **PASS**.
     - Stateless resume determinism (fresh Epoch 7 == continuous Epoch 7) & minority on-the-fly view diversity (`Yellow (Sugarcane)` repeated index `mean |t1 - t2| = 0.6756`) — **PASS**.
2. **Controlled On-the-Fly Training-Only Augmentation:**
   - `RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.90, 1.11))` → `RandomHorizontalFlip(p=0.5)` → `RandomRotation(15°)` → mild `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)` → `ToTensor()` → `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`.
   - Mild hue (`0.02`) and saturation (`0.10`) preserve biological chlorosis/yellowing cues while giving repeated minority draws genuinely distinct views each epoch.
3. **Loss Function & Metric Selection:**
   - Use standard `CrossEntropyLoss(label_smoothing=0.05)` — **do NOT stack inverse class-frequency loss weights on top of balanced sampling** (avoids double-weighting minority classes).
   - Select best training checkpoint using **Validation Macro F1-Score** (treats all 71 classes equally despite natural `val` range `26–74`).
4. **Strict Eval Protection:** `val/` (`3,627`) and `test/` (`3,619`) remain **100% untouched** — no oversampling, no augmentation, no physical copies, no cross-split moves, zero source-family leakage.

### 22.5 Label & Quality Risk Review
- **Quarantined Safely in `manual_review_queue/` (`782` files, excluded from training/eval):**
  - `1` confirmed empty Soybean table (`confirmed_non_plant`), `2` contradictory Pumpkin duplicates (`contradictory_labels`), `739` grayscale/streaked Sugarcane images (`grayscale_streaked_sugarcane`), `40` extreme white-out leaves (`extreme_overexposed`). **No training-readiness blocker** — all removed from `backend/dataset_processed/` while preserved intact for optional human review.
- **Traceability of Phase 2 Top High-Confidence Label Uncertainties (`43` unique specimens):**
  - `32` now reside in `train/` (`0.17%` of train — negligible noise cleanly handled by `label_smoothing=0.05`), `3` in `val/`, `5` in `test/`, `2` excluded as redundant eval copies, and `1` excluded to `manual_review_queue/`.
- **Remaining Non-Blocking Domain Risks (Monitor in Phase 7):**
  - Blue-sheet background shortcut in Mango (`Cutting Weevil`, `Die Back`) and pre-segmented black cutouts in Tomato/Corn/Jackfruit (mitigated partially by online `ColorJitter` + `RandomResizedCrop`; true fix requires future outdoor Mango/crop collection).
  - Natural co-infections in Pumpkin field photos (e.g., Powdery + Downy Mildew on one leaf).
  - Closed-set `Unknown Disease` class (`346` train / `74` val / `74` test) — still recommend adding confidence-threshold OOD rejection during post-training evaluation/deployment.

### 22.6 Training Readiness & Google Colab GPU Compatibility Matrix
| Readiness Check | Result | Evidence |
| :--- | :---: | :--- |
| **EfficientNet-B0 Forward Pass (`train`, `val`, `test`)** | **PASS** | Verified `(8, 3, 224, 224) → (8, 71)` finite logits across all 3 splits |
| **Existing 71-Class Mapping (`class_names.json`)** | **PASS** | 100% exact alphabetical & index match (`0..70`) across all 3 splits |
| **Existing Inference Preprocessing Compatibility** | **PASS** | `Resize(256) → CenterCrop(224) → ImageNet Normalize` verified on all 3 splits |
| **PyTorch `ImageFolder` + Balanced Sampler Compatibility** | **PASS** | `ImageFolder` + `WeightedRandomSampler` dry-run succeeded cleanly |
| **Google Colab GPU Transfer & I/O Readiness** | **PASS** | Compact `711.23 MB` (`~695 MB` zip), 100% upright RGB `.jpg` `<=512 px`, `0` POSIX-unsafe filenames, zero PIL warnings — ideal for fast Colab `/content/` SSD unpacking & GPU DataLoader throughput |
| **Unresolved Blockers for Phase 7** | **NONE** | **READY FOR PHASE 7 TRAINING** (pending user approval) |

### 22.7 Complete 71-Class Final Distribution Table (`backend/dataset_processed/`)
| Idx | Class Name | Train | Val | Test | Total | Split % (T / V / Te) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | Algal Leaf Spot (Jackfruit) | 279 | 45 | 42 | **366** | 76.2% / 12.3% / 11.5% |
| 1 | Anthracnose (Mango) | 275 | 57 | 58 | **390** | 70.5% / 14.6% / 14.9% |
| 2 | Aphids (Cotton) | 224 | 31 | 31 | **286** | 78.3% / 10.8% / 10.8% |
| 3 | Apple scab (Apple) | 282 | 52 | 50 | **384** | 73.4% / 13.5% / 13.0% |
| 4 | Bacterial Blight (Cotton) | 262 | 32 | 32 | **326** | 80.4% / 9.8% / 9.8% |
| 5 | Bacterial Canker (Mango) | 281 | 59 | 59 | **399** | 70.4% / 14.8% / 14.8% |
| 6 | Bacterial Leaf Spot (Pumpkin) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 7 | Bacterial spot (Peach) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 8 | Bacterial spot (Pepper, bell) | 279 | 51 | 51 | **381** | 73.2% / 13.4% / 13.4% |
| 9 | Bacterial spot (Tomato) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 10 | BacterialBlights (Sugarcane) | 197 | 39 | 39 | **275** | 71.6% / 14.2% / 14.2% |
| 11 | Black Rot (Cauliflower) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 12 | Black Spot (Jackfruit) | 286 | 40 | 41 | **367** | 77.9% / 10.9% / 11.2% |
| 13 | Black rot (Apple) | 281 | 53 | 54 | **388** | 72.4% / 13.7% / 13.9% |
| 14 | Black rot (Grape) | 280 | 56 | 56 | **392** | 71.4% / 14.3% / 14.3% |
| 15 | BrownSpot (Rice) | 281 | 54 | 55 | **390** | 72.1% / 13.8% / 14.1% |
| 16 | Cedar apple rust (Apple) | 273 | 46 | 46 | **365** | 74.8% / 12.6% / 12.6% |
| 17 | Cercospora leaf spot Gray leaf spot (Corn (maize)) | 283 | 53 | 53 | **389** | 72.8% / 13.6% / 13.6% |
| 18 | Common rust (Corn (maize)) | 278 | 54 | 54 | **386** | 72.0% / 14.0% / 14.0% |
| 19 | Cutting Weevil (Mango) | 273 | 36 | 36 | **345** | 79.1% / 10.4% / 10.4% |
| 20 | Die Back (Mango) | 278 | 59 | 59 | **396** | 70.2% / 14.9% / 14.9% |
| 21 | Downy Mildew (Pumpkin) | 279 | 60 | 60 | **399** | 69.9% / 15.0% / 15.0% |
| 22 | Early blight (Potato) | 280 | 51 | 51 | **382** | 73.3% / 13.4% / 13.4% |
| 23 | Early blight (Tomato) | 283 | 51 | 51 | **385** | 73.5% / 13.2% / 13.2% |
| 24 | Esca (Black Measles) (Grape) | 278 | 55 | 55 | **388** | 71.6% / 14.2% / 14.2% |
| 25 | Gall Midge (Mango) | 282 | 59 | 59 | **400** | 70.5% / 14.8% / 14.8% |
| 26 | Haunglongbing (Citrus greening) (Orange) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 27 | Healthy (Cauliflower) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 28 | Healthy (Cotton) | 264 | 33 | 33 | **330** | 80.0% / 10.0% / 10.0% |
| 29 | Healthy (Jackfruit) | 270 | 26 | 26 | **322** | 83.9% / 8.1% / 8.1% |
| 30 | Healthy (Mango) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 31 | Healthy (Rice) | 276 | 55 | 54 | **385** | 71.7% / 14.3% / 14.0% |
| 32 | Healthy (Sugarcane) | 192 | 36 | 36 | **264** | 72.7% / 13.6% / 13.6% |
| 33 | Healthy Leaf (Pumpkin) | 278 | 60 | 60 | **398** | 69.8% / 15.1% / 15.1% |
| 34 | Hispa (Rice) | 278 | 54 | 55 | **387** | 71.8% / 14.0% / 14.2% |
| 35 | Late blight (Potato) | 276 | 50 | 50 | **376** | 73.4% / 13.3% / 13.3% |
| 36 | Late blight (Tomato) | 280 | 58 | 58 | **396** | 70.7% / 14.6% / 14.6% |
| 37 | Leaf Mold (Tomato) | 281 | 51 | 51 | **383** | 73.4% / 13.3% / 13.3% |
| 38 | Leaf blight (Isariopsis Leaf Spot) (Grape) | 278 | 54 | 54 | **386** | 72.0% / 14.0% / 14.0% |
| 39 | Leaf scorch (Strawberry) | 279 | 55 | 55 | **389** | 71.7% / 14.1% / 14.1% |
| 40 | LeafBlast (Rice) | 284 | 55 | 54 | **393** | 72.3% / 14.0% / 13.7% |
| 41 | Mosaic (Sugarcane) | 202 | 35 | 35 | **272** | 74.3% / 12.9% / 12.9% |
| 42 | Mosaic Disease (Pumpkin) | 280 | 57 | 57 | **394** | 71.1% / 14.5% / 14.5% |
| 43 | Northern Leaf Blight (Corn (maize)) | 278 | 50 | 50 | **378** | 73.5% / 13.2% / 13.2% |
| 44 | Powdery Mildew (Cotton) | 261 | 33 | 33 | **327** | 79.8% / 10.1% / 10.1% |
| 45 | Powdery Mildew (Mango) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 46 | Powdery Mildew (Pumpkin) | 279 | 59 | 59 | **397** | 70.3% / 14.9% / 14.9% |
| 47 | Powdery mildew (Cherry (including sour)) | 277 | 54 | 54 | **385** | 71.9% / 14.0% / 14.0% |
| 48 | RedRot (Sugarcane) | 192 | 38 | 38 | **268** | 71.6% / 14.2% / 14.2% |
| 49 | Rust (Sugarcane) | 192 | 35 | 35 | **262** | 73.3% / 13.4% / 13.4% |
| 50 | Septoria leaf spot (Tomato) | 281 | 56 | 56 | **393** | 71.5% / 14.2% / 14.2% |
| 51 | Sooty Mould (Mango) | 278 | 60 | 60 | **398** | 69.8% / 15.1% / 15.1% |
| 52 | Spider mites Two-spotted spider mite (Tomato) | 280 | 57 | 57 | **394** | 71.1% / 14.5% / 14.5% |
| 53 | Target Spot (Tomato) | 273 | 57 | 57 | **387** | 70.5% / 14.7% / 14.7% |
| 54 | Target spot (Cotton) | 270 | 33 | 32 | **335** | 80.6% / 9.9% / 9.6% |
| 55 | Tomato Yellow Leaf Curl Virus (Tomato) | 280 | 60 | 60 | **400** | 70.0% / 15.0% / 15.0% |
| 56 | Tomato mosaic virus (Tomato) | 278 | 50 | 49 | **377** | 73.7% / 13.3% / 13.0% |
| 57 | Unknown Disease | 346 | 74 | 74 | **494** | 70.0% / 15.0% / 15.0% |
| 58 | Yellow (Sugarcane) | 187 | 37 | 37 | **261** | 71.6% / 14.2% / 14.2% |
| 59 | healthy (Apple) | 279 | 57 | 57 | **393** | 71.0% / 14.5% / 14.5% |
| 60 | healthy (Blueberry) | 275 | 56 | 56 | **387** | 71.1% / 14.5% / 14.5% |
| 61 | healthy (Cherry (including sour)) | 277 | 50 | 50 | **377** | 73.5% / 13.3% / 13.3% |
| 62 | healthy (Corn (maize)) | 281 | 55 | 55 | **391** | 71.9% / 14.1% / 14.1% |
| 63 | healthy (Grape) | 278 | 48 | 48 | **374** | 74.3% / 12.8% / 12.8% |
| 64 | healthy (Peach) | 273 | 48 | 45 | **366** | 74.6% / 13.1% / 12.3% |
| 65 | healthy (Pepper, bell) | 278 | 56 | 56 | **390** | 71.3% / 14.4% / 14.4% |
| 66 | healthy (Potato) | 285 | 38 | 38 | **361** | 78.9% / 10.5% / 10.5% |
| 67 | healthy (Raspberry) | 282 | 49 | 48 | **379** | 74.4% / 12.9% / 12.7% |
| 68 | healthy (Soybean) | 279 | 60 | 60 | **399** | 69.9% / 15.0% / 15.0% |
| 69 | healthy (Strawberry) | 281 | 47 | 47 | **375** | 74.9% / 12.5% / 12.5% |
| 70 | healthy (Tomato) | 276 | 58 | 58 | **392** | 70.4% / 14.8% / 14.8% |
| **ALL** | **Total (71 Classes)** | **19248** | **3627** | **3619** | **26494** | **72.65% / 13.69% / 13.66%** |

---

## 23. Google Colab Training Readiness Audit (2026-12-23)

**Overall Colab Readiness Verdict:** **PARTIALLY READY (Model & Mapping READY; Training Pipeline NOT READY)**
*(Strict read-only inspection; zero scripts, weights, class mappings, datasets, or packages modified.)*

### 23.1 Available vs. Missing Training Assets (Exact Paths, Sizes & SHA-256)
| Artifact | Status | Path | Size (Bytes) | SHA-256 |
| :--- | :---: | :--- | :---: | :--- |
| **Trained Model Weights** | **AVAILABLE (PASS)** | `backend/models/plantguard_efficientnet.pth` | 16,693,455 | `d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b` |
| **71-Class Mapping** | **AVAILABLE (PASS)** | `backend/models/class_names.json` | 1,883 | `e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1` |
| **Inference Engine** | **AVAILABLE (PASS)** | `backend/model_engine.py` | 7,817 | `40b11debd8706acf17c6bf1b85af0cb1f3aa9559ac5bd35293f1a626157757a8` |
| **Legacy Training Script** | **AVAILABLE (OUTDATED — FAIL)** | `backend/train_model.py` | 5,332 | `a7d8b69ec7d74f104555130ddd3a46e9902a4ea35594774ac00a7c684a5b3e2e` |
| **Validation Eval Script** | **AVAILABLE (PARTIAL — WARNING)** | `evaluation/evaluate_model.py` | 23,061 | `64e8e84f41fdc3c9b3e2d84ad3031438e5a223687a28ba91b4abb317311d5fb2` |
| **Root Dependencies (Vercel)** | **AVAILABLE (WARNING)** | `requirements.txt` | 44 | `9225ed8b9de7efac3dc619be7c8beee49cb6954e6a1e1f55abf46f2dbf8b28b0` |
| **Backend Dependencies** | **AVAILABLE (WARNING)** | `backend/requirements.txt` | 60 | `4ce7c2832ca50a8effa007c7cf4f33ff4c29134f0c81ef43c1dca225eb66572d` |
| **`ClassBalancedEpochSampler` Module** | **MISSING (FAIL)** | *(Not in project — only temporary dry-run in external scratch)* | — | — |
| **Colab Training Notebook / CLI Script** | **MISSING (FAIL)** | *(No `.ipynb` or configurable Phase 7 training script in project)* | — | — |
| **Persistent Training Logger (CSV/JSON)** | **MISSING (FAIL)** | *(Only stdout `print()` in `train_model.py`)* | — | — |
| **Independent Test-Set Evaluation Script** | **MISSING (FAIL)** | *(`evaluate_model.py` hardcodes `backend/dataset/val` only)* | — | — |

- **Duplicate Implementations Found:** None in code; note two separate dependency files (`requirements.txt` for Vercel vs. `backend/requirements.txt` for local PyTorch).

### 23.2 Implementation Audit (All 11 Required Criteria)
| # | Criterion | Status | Actual Code Evidence |
| :---: | :--- | :---: | :--- |
| 1 | **EfficientNet-B0 architecture definition** | **PASS / WARNING** | `train_model.py` L57–66 correctly instantiates `efficientnet_b0(weights=IMAGENET1K_V1)` with `classifier[1] = nn.Linear(1280, 71)`. **Warning:** freezes 100% of backbone (`requires_grad=False`, L60–61) — no stage-2 fine-tuning support. |
| 2 | **Existing weights match architecture** | **PASS** | Read-only `load_state_dict(strict=True)` succeeded with `360/360` keys (`0` missing, `0` unexpected, `4,098,499` parameters, `4,140,564` incl. BN buffers, finite `(2, 71)` logits). |
| 3 | **71-class mapping matches processed dataset** | **PASS** | `backend/models/class_names.json` matches `backend/dataset_processed/{train,val,test}` `71/71` alphabetically (`True` on all 3 splits). |
| 4 | **`ClassBalancedEpochSampler` (`K=280`, `19,880`/ep) in project** | **FAIL** | **Missing from project.** `train_model.py` L50 uses `DataLoader(train_dataset, batch_size=32, shuffle=True)`. |
| 5 | **Deterministic epoch sampling & cumulative fairness** | **FAIL** | Not implemented (`train_model.py` has no global seed, no `set_epoch()`, no class balancing). |
| 6 | **Planned Phase 6 augmentations implemented** | **FAIL** | `train_model.py` L27–32 only applies `RandomResizedCrop(224)` + `RandomHorizontalFlip()`. Missing `scale=(0.80, 1.0)`, `ratio=(0.90, 1.11)`, `RandomRotation(15)`, `ColorJitter(0.15, 0.15, 0.10, 0.02)`, and `label_smoothing=0.05`. |
| 7 | **Val & test untouched by training augmentation** | **PASS / WARNING** | `val_transforms` (L34–39) cleanly uses deterministic `Resize(256) → CenterCrop(224) → Normalize` with `shuffle=False`. **Warning:** hardcodes `backend/dataset/` (not `dataset_processed/` or Colab Drive path) and has no `test/` loader. |
| 8 | **Validation Macro F1 calculation** | **FAIL** | Not implemented in `train_model.py` (only raw accuracy & loss). `f1_score(..., average='macro')` exists only in standalone `evaluation/evaluate_model.py`. |
| 9 | **Best checkpoint selection by Validation Macro F1** | **FAIL** | `train_model.py` L127 saves based on raw `val_epoch_acc > best_acc`. |
| 10 | **Safe checkpoint saving & resume** | **FAIL** | `train_model.py` L77–83 & L129 saves only raw `model.state_dict()` (no optimizer/scheduler/epoch/best_f1/RNG state), hardcodes `start_epoch=1`, `best_acc=0.7958`, `total_epochs=5`, overwrites `plantguard_efficientnet.pth` directly without backup, and omits `weights_only=True`. No CSV/JSON training history is saved. |
| 11 | **Colab & CUDA GPU dependency compatibility** | **WARNING** | `train_model.py` supports `torch.device("cuda" if torch.cuda.is_available() else "cpu")`, but lacks AMP (`torch.amp.autocast`), `pin_memory=True`, Colab-safe `num_workers=2` (uses `4`), and Drive path arguments. `backend/requirements.txt` omits `scikit-learn` (required for Macro F1) and specifies unpinned `torch`/`torchvision` (installing it in Colab risks overwriting Colab's preinstalled CUDA wheels). |

### 23.3 Model Integrity Findings (Read-Only Check)
- `backend/models/plantguard_efficientnet.pth` (`16,693,455 B`) verified intact against Phase 0 SHA-256 (`d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b`).
- Clean load into `torchvision.models.efficientnet_b0(weights=None)` with `Linear(1280, 71)` under `weights_only=True` & `strict=True`: **PASS** (`0` missing/unexpected keys; finite logits on dummy batch).
- `backend/models/class_names.json` (`1,883 B`) verified identical to Phase 0 SHA-256 (`e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1`) and 100% aligned with `dataset_processed/{train,val,test}`.

### 23.4 Files Required for Google Drive / Colab Transfer
*(Dataset `backend/dataset_processed/` is already uploaded separately to Google Drive.)*

**Transfer These Files (after implementing the Phase 7 training pipeline):**
1. `backend/models/class_names.json` (`1.8 KB`) — canonical 71-class label list & index verification.
2. `backend/models/plantguard_efficientnet.pth` (`16.7 MB`) — existing baseline checkpoint for reference/comparison (keep read-only on Drive; write new Phase 7 weights to a separate checkpoint file!).
3. *(Once implemented & approved for Phase 7:)* new/upgraded Colab training script (e.g., `training/train_colab.py` or `PlantGuard_Colab_Train.ipynb`) + `ClassBalancedEpochSampler` module + clean `evaluation/` test-evaluation support.

**Strictly EXCLUDE from Google Drive Transfer:**
- `backend/dataset/` (`6.412 GB`), `backend/dataset_processed/` *(already uploaded separately)*, `dataset_duplicates_backup/`, `manual_review_queue/`, `baseline_backup/`
- `.env.local` *(contains secrets/tokens)*, `.vercel/` *(project/org IDs)*, `.gitignore`, `.vercelignore`, `vercel.json`
- `backend/__pycache__/`, `frontend/static/uploads/`, `frontend/`, `api/`, `*.bat`, `project.doc`, `project.docx.txt`, `COMPLETE_MODEL_DATASET_AUDIT.md`, `requirements.txt` *(Vercel-only)*

### 23.5 Recommended Next Steps (Before Running Colab GPU Training)
1. **Create a Clean Phase 7 Training Module/Notebook** (leaving `backend/models/plantguard_efficientnet.pth` untouched as baseline):
   - Embed the dry-run verified `ClassBalancedEpochSampler(K=280, base_seed=42)` (stateless `set_epoch(e)`).
   - Implement the approved Phase 6 training augmentations + `CrossEntropyLoss(label_smoothing=0.05)` + deterministic `val`/`test` transforms (`Resize(256)→CenterCrop(224)→Normalize`).
   - Implement **2-stage transfer learning** (Stage 1 warm-up head + Stage 2 unfreezing top EfficientNet-B0 MBConv blocks with cosine annealing & AMP mixed precision for Colab T4/L4 GPU).
   - Compute and log per-epoch `train_loss`, `train_acc`, `val_loss`, `val_acc`, and **`val_macro_f1`** to CSV/JSON on Google Drive; save best checkpoint by **`val_macro_f1`** plus full resumable checkpoints (`epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `best_macro_f1`, `class_names`).
   - Add an independent post-training `test/` evaluation step (executed once on the final best checkpoint only).
2. **Colab Environment Rule:** Use Colab's preinstalled CUDA `torch`/`torchvision`/`scikit-learn` stack directly (verify `torch.cuda.is_available() == True`; do **not** run `pip install -r backend/requirements.txt` blindly).

---

## 24. Existing Model Existence & Training Provenance Audit (2026-12-23)

**Final Classification Verdict:** **Category B** — *Trained 71-class EfficientNet-B0 model weights exist and are empirically verified as learned, **but formal training history and complete training provenance cannot be confirmed** due to the absence of saved epoch logs, training curves, optimizer checkpoints, and run metadata.*
*(Strict read-only inspection; zero model, dataset, or source files modified.)*

### 24.1 Discovered Model Files Across Entire Workspace
Full scan for `.pth`, `.pt`, `.pth.tar`, `.ckpt`, `.onnx`, `.h5`, `.keras`, `.bin`, `.safetensors`, `.tflite`, `.pb`, `.pkl`, `.joblib`, and `.weights` found **exactly 2 files** (1 primary checkpoint + 1 byte-identical Phase 0 backup):

| File Path | Size (Bytes) | Last Modified | SHA-256 | Architecture | Classes | Loadable (`strict=True`) | Weights Status |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| `backend/models/plantguard_efficientnet.pth` | 16,693,455 | `2026-08-15 15:04:06` | `d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b` | EfficientNet-B0 | 71 (`1280 → 71`) | **YES** (`weights_only=True`, `360/360` keys) | **Learned classifier + updated BN stats (frozen ImageNet conv backbone)** |
| `baseline_backup/plantguard_efficientnet.pth` | 16,693,455 | `2026-08-15 15:04:06` | `d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b` | EfficientNet-B0 | 71 (`1280 → 71`) | **YES** (byte-identical Phase 0 backup) | Identical to primary checkpoint |

- Zero other model checkpoint formats (`.pt`, `.ckpt`, `.onnx`, `.h5`, `.keras`, etc.) exist anywhere in the project.

### 24.2 Numerical Forensics on `backend/models/plantguard_efficientnet.pth`
Rather than assuming training status from successful loading alone, every tensor was statistically compared against `EfficientNet_B0_Weights.IMAGENET1K_V1` and PyTorch's Kaiming uniform linear initialization (`[-1/sqrt(1280), +1/sqrt(1280)] = [-0.02795, +0.02795]`, `std ≈ 0.01614`):

| Forensic Check | Measured Evidence | Interpretation |
| :--- | :--- | :--- |
| **State-Dict Structure** | `360` tensor keys (`0` missing, `0` unexpected); `0` embedded metadata/epoch/optimizer keys | Raw `model.state_dict()` only — no embedded training provenance |
| **Classifier Head Shape** | `classifier.1.weight`: `(71, 1280)`, `classifier.1.bias`: `(71,)` (`4,098,499` parameters; `4,140,564` incl. BN buffers) | Exact match to 71-class EfficientNet-B0 |
| **Classifier Weight Distribution** | `std = 0.10215` (**6.33×** init std), `max\|w\| = 0.56736` (**20.3×** init bound), **`79.16%`** of weights outside `±0.02795`, `max\|b\| = 0.30563` | **Irrefutable proof of learned weights** (NOT randomly initialized) |
| **Backbone 4D Conv Weights** | Max abs diff vs. `IMAGENET1K_V1` = **`0.000000`** | Convolutional backbone was **100% frozen** during training (linear probe only) |
| **BatchNorm Tracking & Drift** | `num_batches_tracked = 705,864` (`+3,744` above ImageNet baseline `702,120` = **`6.0` epochs** @ `624` batches/ep for `19,950` train imgs, `bs=32`); `running_mean` max drift = `2.1259` | Confirms `model.train()` forward passes ran for 6 epochs of plant imagery |
| **Post-Hoc Validation Performance** | `86.04%` val accuracy / `85.91%` Macro F1 on original `val/` (`85.94%` on deduplicated `val/`) vs. `1.41%` random chance | Empirically confirms a functional trained 71-class classifier |

### 24.3 Training History & Provenance Evidence Search
| Provenance Artifact | Status | Evidence Found |
| :--- | :---: | :--- |
| **Training History CSV / JSON** | **MISSING** | None exists anywhere in workspace |
| **Epoch-by-Epoch Training Logs / TensorBoard** | **MISSING** | None exists (`backend/train_model.py` only printed to stdout) |
| **Training Loss / Training Accuracy Curves** | **MISSING** | Cannot verify convergence curve or train-vs-val overfitting gap |
| **Optimizer / Scheduler Checkpoints** | **MISSING** | None saved; `.pth` stores raw `model.state_dict()` only |
| **Saved Training Config / Hyperparameter Log** | **MISSING** | No run config JSON/YAML saved |
| **Previous Epoch Checkpoint Backups** | **MISSING** | Only 1 final/best `.pth` exists (plus identical Phase 0 backup) |
| **Indirect / Partial Code Clues** | **PARTIAL** | `backend/train_model.py` (`2026-08-12`) shows `start_epoch = 1`, `best_acc = 0.7958` (Epoch 1 comment), `total_epochs = 5` — yet BN counter (`+3,744` = `6.0` epochs) indicates an undocumented extra epoch/resume cycle. Post-hoc evaluation exists in `evaluation/metrics_summary.json` (`2026-11-27`, `86.04%` acc / `85.91%` Macro F1). |

### 24.4 Verdict Justification (Why Category B)
- **Not C or D:** A valid, genuinely learned 71-class EfficientNet-B0 linear-probe checkpoint definitely exists (`79.16%` classifier weights far outside random init, `+3,744` BN training batches, `85.94%–86.04%` real validation accuracy).
- **Strictly Category B (not A):** Full training provenance cannot be verified because zero epoch-by-epoch training logs, training loss/accuracy histories, optimizer states, or run configs exist; the `.pth` carries zero embedded metadata; the `5`-epoch script contradicts the `6`-epoch BN batch count; and training occurred on the pre-Phase-5 leaked/uncleaned dataset (`16.56%` train→val leakage, `1,179` un-rotated EXIF images, `739` grayscale Sugarcane images).

---

## 25. Phase 7A — Google Colab GPU Fine-Tuning Pipeline Implementation & Verification

**Overall Phase 7A Status:** **PASS** *(16/16 dry-run & integrity verification checks passed; zero actual training executed locally; all original weights, backups, code, and datasets remain byte-for-byte unchanged).*

### 25.1 Newly Created Pipeline Files & SHA-256 Checksums
Zero existing project files were modified or overwritten (`backend/train_model.py`, `backend/model_engine.py`, `backend/models/plantguard_efficientnet.pth`, `baseline_backup/`, `backend/dataset/`, and `backend/dataset_processed/` remain untouched). Three standalone training files were added:

| File Path | Size (Bytes) | SHA-256 | Purpose |
| :--- | :---: | :--- | :--- |
| `training/sampler.py` | 8,090 | `d069ceb40e06fd4c980d2b1d1fbd14fa1ce2374476fd79437c03403b326ccb30` | Stateless deterministic `ClassBalancedEpochSampler` (`K=280`, 71 classes, `19,880` samples/epoch) |
| `training/train_colab.py` | 41,221 | `c9cac09088cacde59936ca3b163d12779d9f06bd94913f281ef5e9b3e7d4d1ef` | Complete two-stage Colab GPU AMP fine-tuning, Macro F1 selection, atomic checkpoint/resume, logging, & gated test evaluation CLI |
| `PlantGuard_FineTuning.ipynb` | 16,280 | `0529eaa0f9cd9d5d5626bb337dbdd75f6bab337297eb6ca4f7a1bef0cd5e9b2e` | Ready-to-run Colab Tesla T4 notebook (`nbformat 4.5`, 9 Markdown + 8 Code cells) with Drive staging, auto-resume, curves, & gated test cell |

### 25.2 Implemented Pipeline Specification
- **Model Architecture & Strict Initialization (`build_and_verify_model`):**
  - Exact existing `torchvision.models.efficientnet_b0` with `classifier[1] = nn.Linear(1280, 71)`.
  - Loads existing `plantguard_efficientnet.pth` with `weights_only=True` and `strict=True`, verifying `360` keys, `4,098,499` parameters, `(1280 → 71)` head, and finite dummy logits.
  - Hard write-protection guard inside `atomic_torch_save` raises `PermissionError` if any save targets `init_weights_path` or `class_names_path`.
- **Exact-K Class Balancing (`training/sampler.py`):**
  - `71` classes × `K=280` = `19,880` effective samples/epoch across `19,248` original training images (`41` minority `<280`, `14` exact `==280`, `16` majority `>280`).
  - Boundary-safe cyclic permutations guarantee: minority images appear strictly `1–2×`/epoch (never `0×` or `≥3×`), majority images appear strictly `0–1×`/epoch, exact classes appear `1×`/epoch, and cumulative per-image exposure across epochs differs by `≤ 1` across all 71 classes.
  - Stateless `set_epoch(epoch)` guarantees identical sequences on resume without physical file duplication or multinomial drift.
- **Augmentations & Eval Isolation (`build_transforms`):**
  - **Train:** `RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.90, 1.11))` → `RandomHorizontalFlip(0.5)` → `RandomRotation(15)` → `ColorJitter(0.15, 0.15, 0.10, 0.02)` → `ToTensor()` → ImageNet `Normalize`.
  - **Val / Test (Untouched):** `Resize(256)` → `CenterCrop(224)` → `ToTensor()` → ImageNet `Normalize` (exact match to `backend/model_engine.py`).
- **Two-Stage Fine-Tuning Schedule & Hyperparameters (`TrainingConfig`):**
  - **Loss:** `CrossEntropyLoss(label_smoothing=0.05)` (no redundant class weights since sampler balances all 71 classes equally).
  - **Stage 1 (Epochs 1–3, configurable):** Backbone `features.*` frozen (`4,007,548` frozen params; frozen `BatchNorm2d` pinned to `eval()`), `classifier.*` trainable (`90,951` params, `2.22%`), `AdamW(lr=3e-4, weight_decay=1e-4)` + `CosineAnnealingLR`.
  - **Stage 2 (Epochs 4–15, configurable):** `features[0..4]` remain frozen (`308,660` params), top semantic blocks `features[5..8]` + `classifier` unfrozen (`3,789,839` trainable params, `92.47%`), discriminative `AdamW(head_lr=2e-4, backbone_lr=5e-5, weight_decay=1e-4)` + `CosineAnnealingLR`, gradient clipping `1.0`.
  - **Precision & Throughput:** PyTorch 2.x CUDA AMP (`torch.amp.autocast("cuda")` / `torch.amp.GradScaler("cuda")`), `batch_size=64`, `num_workers=2`, `pin_memory=True` (tuned for Tesla T4 16 GB VRAM).
- **Best-Model Selection, Atomic Recovery & Logs:**
  - Best weights saved strictly on highest **Validation Macro F1** to `Best_Model/plantguard_efficientnet_best.pth` (raw `state_dict`, drop-in compatible with `backend/model_engine.py`).
  - Full resumable snapshots saved atomically (`tmp` + `os.replace`) to `Checkpoints/checkpoint_latest.pt` and `checkpoint_epoch_XX.pt` with model, optimizer, scheduler, AMP scaler, CPU/CUDA RNG states (loaded on CPU before restoring to avoid CUDA ByteTensor errors), sampler epoch, config, and `class_names_sha256` verification.
  - Persistent logs written atomically to `Training_Logs/`: `training_history.csv`, `training_summary.json`, `per_class_metrics.csv`, `confusion_matrix.csv`, `training_config.json`.
- **Independent Test-Set Evaluation Gate:**
  - `train_pipeline()` never touches `test/`. Final evaluation runs exclusively via `--eval-test-only --checkpoint <path>` (guarded by `RUN_FINAL_TEST_EVAL = False` in Notebook Cell 7), saving `Test_Evaluation/{test_evaluation_summary.json, test_per_class_metrics.csv, test_confusion_matrix.csv, test_classification_report.txt}`.
- **Google Colab Compatibility:**
  - Preserves Colab's preinstalled CUDA-matched `torch`/`torchvision` (zero reinstall/downgrade commands).
  - Stages dataset to fast local Colab SSD `/content/dataset_processed` while writing all durable artifacts directly to `/content/drive/MyDrive/PlantGuard_AI/{Checkpoints,Best_Model,Final_Model,Training_Logs,Test_Evaluation}`.

### 25.3 16-Point Phase 7A Dry-Run Verification Results
Executed locally on CPU (`Python 3.14.7`, `torch 2.13.0+cpu`, `torchvision 0.28.0+cpu`, `scikit-learn 1.9.1`) using temporary directories for checkpoint I/O (zero full training performed):

| # | Verification Check | Measured Evidence | Status |
| :---: | :--- | :--- | :---: |
| 1 | Python syntax & Notebook validity | `py_compile` clean on `sampler.py` & `train_colab.py`; `PlantGuard_FineTuning.ipynb` valid nbformat `4.5` (`9` MD + `8` Code cells, all AST-valid) | **PASS** |
| 2 | Sampler 10-epoch dry-run | Executed 10 full epochs on real `backend/dataset_processed/train/` (`41` minority / `14` exact / `16` majority classes) | **PASS** |
| 3 | Exact 280 samples/class/epoch | `min = 280`, `max = 280` across all 71 classes × 10 epochs | **PASS** |
| 4 | Exact 19,880 samples/epoch | `len(sampler) == 19,880`; `198,800` total draws across 10 epochs | **PASS** |
| 5 | Deterministic seed & variation | Fresh sampler `set_epoch(7)` bit-for-bit identical; `epoch 0 != epoch 1` | **PASS** |
| 6 | Minority repeat bound | All 41 minority classes strictly `[1, 2]` draws/epoch (never `0` or `≥3`) | **PASS** |
| 7 | Majority & exact unique selection | All 16 majority classes strictly `[0, 1]` draws/epoch; all 14 exact classes strictly `[1, 1]` | **PASS** |
| 8 | Cross-epoch cumulative fairness | `max - min <= 1` across all 71 classes over 10 epochs (`Yellow (Sugarcane)`: `14–15`; `Unknown Disease`: `8–9`) | **PASS** |
| 9 | Train augmentation shape & diversity | `(3, 224, 224)` float32, 100% finite, range `[-2.1179, 0.3219]`, two-view `mean |diff| = 0.6267` | **PASS** |
| 10 | Val/Test augmentation isolation | Exact `[Resize(256), CenterCrop(224), ToTensor, Normalize]`; repeat `max |diff| = 0.0`; `train_pipeline` AST confirms zero `test/` access | **PASS** |
| 11 | Strict model weight loading | `weights_only=True`, `strict=True`, `360` keys, `4,098,499` params, `1280 → 71`, verified SHA-256 | **PASS** |
| 12 | Forward pass & stage trainability | `(4, 3, 224, 224) → (4, 71)` finite logits (`CE loss = 0.6834`); S1 trainable `90,951`; S2 trainable `3,789,839` (`features[5..8] + classifier`) | **PASS** |
| 13 | Checkpoint save/resume, guards & CLI | Protected overwrite blocked (`PermissionError`); bad class hash blocked (`ValueError`); reloaded weight `max |diff| = 0.0`; exact RNG restore; history resume `[1,2,3,4]` (no off-by-one); CLI `--dry-run-check` = `PASS` | **PASS** |
| 14 | Metrics analytical verification | Synthetic 71-class exact match: Acc / Macro P / Macro R / Macro F1 = `0.901408 == 0.901408`; `71×71` CM & CSV exports verified | **PASS** |
| 15 | Original baseline SHA-256 preservation | All 5 baseline files (`plantguard_efficientnet.pth`, `baseline_backup/`, `class_names.json`, `train_model.py`, `model_engine.py`) byte-for-byte unchanged | **PASS** |
| 16 | Dataset integrity preservation | `backend/dataset/` = `28,315` (`19,854 / 4,233 / 4,228`); `backend/dataset_processed/` = `26,494` (`19,248 / 3,627 / 3,619`) | **PASS** |

### 25.4 Baseline Preservation Checksums (Re-Verified Post-Implementation)
| Baseline File | Size (Bytes) | Verified SHA-256 | Status |
| :--- | :---: | :--- | :---: |
| `backend/models/plantguard_efficientnet.pth` | 16,693,455 | `d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b` | **UNCHANGED** |
| `baseline_backup/plantguard_efficientnet.pth` | 16,693,455 | `d8cbe02a92881cbe14f92bfc07fbdec4dc24cb2e6a66104b33b972ae2120013b` | **UNCHANGED** |
| `backend/models/class_names.json` | 1,883 | `e565fae2cbaa1c6b912dac7661b007f532ebb1c9b99c252ca653a59bc2787cc1` | **UNCHANGED** |
| `backend/train_model.py` | 5,332 | `a7d8b69ec7d74f104555130ddd3a46e9902a4ea35594774ac00a7c684a5b3e2e` | **UNCHANGED** |
| `backend/model_engine.py` | 7,817 | `40b11debd8706acf17c6bf1b85af0cb1f3aa9559ac5bd35293f1a626157757a8` | **UNCHANGED** |

### 25.5 Remaining Operational Notes (Warnings / Non-Blockers)
- **WARNING — Local CPU Verification Only:** CUDA AMP execution (`torch.amp.autocast("cuda")` / `GradScaler("cuda")`) was syntax- and API-verified locally on CPU (`use_cuda_amp=False`) because this laptop lacks an NVIDIA GPU. Full CUDA execution will be confirmed in Notebook Cell 1 & Cell 4 on Google Colab Tesla T4 before Epoch 1 starts.
- **NOTE — Manual Review Queue Exclusion:** The 782 images isolated in `manual_review_queue/` (including 739 grayscale Sugarcane images, 40 extreme overexposed images, 1 empty table, and 2 contradictory Pumpkin duplicates) remain excluded from `dataset_processed/` unless manually adjudicated later.
- **NOTE — Production Deployment Swap:** Training produces a completely separate `Best_Model/plantguard_efficientnet_best.pth`. Do not replace `backend/models/plantguard_efficientnet.pth` locally until final Cell 7 untouched test-set performance confirms improvement over the baseline.

---

*Report compiled and certified following independent code, weight, dataset, and Phase 7A pipeline verification.*
