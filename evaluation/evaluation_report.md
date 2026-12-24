# Plant Disease Detection Model - Comprehensive Validation Evaluation Report

- **Generated On:** 2026-11-27 23:13:32
- **Evaluated Checkpoint:** `backend/models/plantguard_efficientnet.pth`
- **Model Architecture:** EfficientNet-B0 (Pretrained ImageNet-1K feature extractor with custom classifier)
- **Dataset Evaluated:** `backend/dataset/val`
- **Total Evaluated Validation Images:** 4275
- **Total Classes:** 71

## 1. Executive Summary & Core Metrics

| Metric | Value (Ratio) | Value (%) |
| :--- | :--- | :--- |
| **Validation Loss** | `0.4266` | - |
| **Validation Accuracy** | `0.8604` | **86.04%** |
| **Macro-Averaged Precision** | `0.8670` | **86.70%** |
| **Macro-Averaged Recall** | `0.8603` | **86.03%** |
| **Macro-Averaged F1-Score** | `0.8591` | **85.91%** |
| **Weighted Precision** | `0.8673` | **86.73%** |
| **Weighted Recall** | `0.8604` | **86.04%** |
| **Weighted F1-Score** | `0.8592` | **85.92%** |
| **Mean Prediction Confidence** | `0.8307` | **83.07%** |

## 2. Preprocessing & Consistency Verification

The evaluation strictly adhered to the exact pipeline established in `backend/train_model.py`:
- **Input Resize:** `Resize(256)`
- **Center Cropping:** `CenterCrop(224)`
- **Tensor Normalization:** Mean: `[0.485, 0.456, 0.406]`, Std: `[0.229, 0.224, 0.225]`
- **Weights:** Untouched checkpoint weights loaded directly into PyTorch `efficientnet_b0` classifier head with 71 output units.
- **Class Mapping:** 1-to-1 match against `backend/models/class_names.json`.

## 3. Class Imbalance Assessment

- **Sample Support Range:** Minimum `60` images, Maximum `75` images per class.
- **Mean Support:** `60.2` images (Std Dev: `1.77`).
- **Imbalance Impact:** **Negligible**. The dataset is virtually uniformly distributed (~60 samples per class with a few classes having 75 samples). Macro and weighted metrics are nearly identical (`Macro F1: 85.91%` vs `Weighted F1: 85.92%`), confirming that performance is not artificially inflated by a dominant majority class.

## 4. Best Performing Disease Classes (Top 10)

| Disease Class | Precision | Recall | F1-Score | Correct / Total |
| :--- | :--- | :--- | :--- | :--- |
| Cutting Weevil (Mango) | 100.00% | 100.00% | **100.00%** | 60 / 60 |
| Bacterial Canker (Mango) | 98.36% | 100.00% | **99.17%** | 60 / 60 |
| Die Back (Mango) | 100.00% | 98.33% | **99.16%** | 59 / 60 |
| Powdery Mildew (Mango) | 100.00% | 98.33% | **99.16%** | 59 / 60 |
| Sooty Mould (Mango) | 100.00% | 98.33% | **99.16%** | 59 / 60 |
| Powdery mildew (Cherry (including sour)) | 96.77% | 100.00% | **98.36%** | 60 / 60 |
| Healthy (Cotton) | 96.77% | 100.00% | **98.36%** | 60 / 60 |
| Gall Midge (Mango) | 96.77% | 100.00% | **98.36%** | 60 / 60 |
| Anthracnose (Mango) | 96.72% | 98.33% | **97.52%** | 59 / 60 |
| Powdery Mildew (Cotton) | 98.31% | 96.67% | **97.48%** | 58 / 60 |

## 5. Most Challenging / Struggling Classes (Bottom 10)

| Disease Class | Precision | Recall | F1-Score | Correct / Total |
| :--- | :--- | :--- | :--- | :--- |
| Hispa (Rice) | 68.18% | 50.00% | **57.69%** | 30 / 60 |
| Healthy (Rice) | 53.16% | 70.00% | **60.43%** | 42 / 60 |
| Yellow (Sugarcane) | 81.08% | 50.00% | **61.86%** | 30 / 60 |
| LeafBlast (Rice) | 68.52% | 61.67% | **64.91%** | 37 / 60 |
| Target Spot (Tomato) | 67.80% | 66.67% | **67.23%** | 40 / 60 |
| Mosaic (Sugarcane) | 73.08% | 63.33% | **67.86%** | 38 / 60 |
| Early blight (Tomato) | 78.26% | 60.00% | **67.92%** | 36 / 60 |
| Septoria leaf spot (Tomato) | 73.68% | 70.00% | **71.79%** | 42 / 60 |
| RedRot (Sugarcane) | 67.14% | 78.33% | **72.31%** | 47 / 60 |
| Healthy (Sugarcane) | 63.10% | 88.33% | **73.61%** | 53 / 60 |

## 6. Notable Misclassifications & Confusion Patterns

| True Class | Incorrectly Predicted As | Misclassified Count | Error Rate on True Class |
| :--- | :--- | :--- | :--- |
| Hispa (Rice) | Healthy (Rice) | 21 | 35.0% |
| Cercospora leaf spot Gray leaf spot (Corn (maize)) | Northern Leaf Blight (Corn (maize)) | 15 | 25.0% |
| Healthy (Cauliflower) | Black Rot (Cauliflower) | 13 | 21.7% |
| Bacterial Leaf Spot (Pumpkin) | Healthy Leaf (Pumpkin) | 12 | 20.0% |
| Yellow (Sugarcane) | Healthy (Sugarcane) | 12 | 20.0% |
| Mosaic (Sugarcane) | Healthy (Sugarcane) | 11 | 18.3% |
| Yellow (Sugarcane) | RedRot (Sugarcane) | 11 | 18.3% |
| LeafBlast (Rice) | Healthy (Rice) | 9 | 15.0% |
| Healthy (Rice) | LeafBlast (Rice) | 9 | 15.0% |
| Powdery Mildew (Pumpkin) | Bacterial Leaf Spot (Pumpkin) | 9 | 15.0% |
| Powdery Mildew (Pumpkin) | Downy Mildew (Pumpkin) | 9 | 15.0% |
| LeafBlast (Rice) | BrownSpot (Rice) | 9 | 15.0% |
| healthy (Soybean) | healthy (Pepper, bell) | 8 | 13.3% |
| Healthy (Rice) | Hispa (Rice) | 8 | 13.3% |
| Downy Mildew (Pumpkin) | Mosaic Disease (Pumpkin) | 7 | 11.7% |

## 7. Generated Visualizations

- `metrics_overview.png`: Global performance bars comparing accuracy, precision, recall, and F1.
- `top_bottom_classes.png`: Visual comparison of top 10 best vs bottom 10 struggling classes.
- `per_class_f1_scores.png`: Ranked horizontal bar chart covering all 71 classes.
- `confusion_matrix_normalized.png`: Full 71x71 class confusion matrix heatmap.
- `class_support_distribution.png`: Histogram displaying sample count per class.

## 8. Complete Per-Class Breakdown (All 71 Classes)

| # | Disease Class | Support | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | Algal Leaf Spot (Jackfruit) | 60 | 91.7% | 98.2% | 91.7% | 94.8% |
| 1 | Anthracnose (Mango) | 60 | 98.3% | 96.7% | 98.3% | 97.5% |
| 2 | Aphids (Cotton) | 60 | 96.7% | 96.7% | 96.7% | 96.7% |
| 3 | Apple scab (Apple) | 60 | 81.7% | 98.0% | 81.7% | 89.1% |
| 4 | Bacterial Blight (Cotton) | 60 | 91.7% | 88.7% | 91.7% | 90.2% |
| 5 | Bacterial Canker (Mango) | 60 | 100.0% | 98.4% | 100.0% | 99.2% |
| 6 | Bacterial Leaf Spot (Pumpkin) | 60 | 73.3% | 78.6% | 73.3% | 75.9% |
| 7 | Bacterial spot (Peach) | 60 | 83.3% | 94.3% | 83.3% | 88.5% |
| 8 | Bacterial spot (Pepper, bell) | 60 | 85.0% | 82.3% | 85.0% | 83.6% |
| 9 | Bacterial spot (Tomato) | 60 | 95.0% | 77.0% | 95.0% | 85.1% |
| 10 | BacterialBlights (Sugarcane) | 60 | 90.0% | 94.7% | 90.0% | 92.3% |
| 11 | Black Rot (Cauliflower) | 60 | 98.3% | 80.8% | 98.3% | 88.7% |
| 12 | Black Spot (Jackfruit) | 60 | 96.7% | 98.3% | 96.7% | 97.5% |
| 13 | Black rot (Apple) | 60 | 93.3% | 94.9% | 93.3% | 94.1% |
| 14 | Black rot (Grape) | 60 | 90.0% | 85.7% | 90.0% | 87.8% |
| 15 | BrownSpot (Rice) | 60 | 83.3% | 78.1% | 83.3% | 80.6% |
| 16 | Cedar apple rust (Apple) | 60 | 93.3% | 94.9% | 93.3% | 94.1% |
| 17 | Cercospora leaf spot Gray leaf spot (Corn (maize)) | 60 | 73.3% | 86.3% | 73.3% | 79.3% |
| 18 | Common rust (Corn (maize)) | 60 | 86.7% | 100.0% | 86.7% | 92.9% |
| 19 | Cutting Weevil (Mango) | 60 | 100.0% | 100.0% | 100.0% | 100.0% |
| 20 | Die Back (Mango) | 60 | 98.3% | 100.0% | 98.3% | 99.2% |
| 21 | Downy Mildew (Pumpkin) | 60 | 85.0% | 77.3% | 85.0% | 81.0% |
| 22 | Early blight (Potato) | 60 | 71.7% | 95.6% | 71.7% | 81.9% |
| 23 | Early blight (Tomato) | 60 | 60.0% | 78.3% | 60.0% | 67.9% |
| 24 | Esca (Black Measles) (Grape) | 60 | 78.3% | 97.9% | 78.3% | 87.0% |
| 25 | Gall Midge (Mango) | 60 | 100.0% | 96.8% | 100.0% | 98.4% |
| 26 | Haunglongbing (Citrus greening) (Orange) | 60 | 100.0% | 88.2% | 100.0% | 93.8% |
| 27 | Healthy (Cauliflower) | 60 | 78.3% | 97.9% | 78.3% | 87.0% |
| 28 | Healthy (Cotton) | 60 | 100.0% | 96.8% | 100.0% | 98.4% |
| 29 | Healthy (Jackfruit) | 60 | 95.0% | 82.6% | 95.0% | 88.4% |
| 30 | Healthy (Mango) | 60 | 100.0% | 90.9% | 100.0% | 95.2% |
| 31 | Healthy (Rice) | 60 | 70.0% | 53.2% | 70.0% | 60.4% |
| 32 | Healthy (Sugarcane) | 60 | 88.3% | 63.1% | 88.3% | 73.6% |
| 33 | Healthy Leaf (Pumpkin) | 60 | 95.0% | 80.3% | 95.0% | 87.0% |
| 34 | Hispa (Rice) | 60 | 50.0% | 68.2% | 50.0% | 57.7% |
| 35 | Late blight (Potato) | 60 | 81.7% | 84.5% | 81.7% | 83.1% |
| 36 | Late blight (Tomato) | 60 | 85.0% | 77.3% | 85.0% | 81.0% |
| 37 | Leaf Mold (Tomato) | 60 | 86.7% | 72.2% | 86.7% | 78.8% |
| 38 | Leaf blight (Isariopsis Leaf Spot) (Grape) | 60 | 91.7% | 100.0% | 91.7% | 95.7% |
| 39 | Leaf scorch (Strawberry) | 60 | 91.7% | 96.5% | 91.7% | 94.0% |
| 40 | LeafBlast (Rice) | 60 | 61.7% | 68.5% | 61.7% | 64.9% |
| 41 | Mosaic (Sugarcane) | 60 | 63.3% | 73.1% | 63.3% | 67.9% |
| 42 | Mosaic Disease (Pumpkin) | 60 | 90.0% | 84.4% | 90.0% | 87.1% |
| 43 | Northern Leaf Blight (Corn (maize)) | 60 | 91.7% | 73.3% | 91.7% | 81.5% |
| 44 | Powdery Mildew (Cotton) | 60 | 96.7% | 98.3% | 96.7% | 97.5% |
| 45 | Powdery Mildew (Mango) | 60 | 98.3% | 100.0% | 98.3% | 99.2% |
| 46 | Powdery Mildew (Pumpkin) | 60 | 65.0% | 88.6% | 65.0% | 75.0% |
| 47 | Powdery mildew (Cherry (including sour)) | 60 | 100.0% | 96.8% | 100.0% | 98.4% |
| 48 | RedRot (Sugarcane) | 60 | 78.3% | 67.1% | 78.3% | 72.3% |
| 49 | Rust (Sugarcane) | 60 | 85.0% | 75.0% | 85.0% | 79.7% |
| 50 | Septoria leaf spot (Tomato) | 60 | 70.0% | 73.7% | 70.0% | 71.8% |
| 51 | Sooty Mould (Mango) | 60 | 98.3% | 100.0% | 98.3% | 99.2% |
| 52 | Spider mites Two-spotted spider mite (Tomato) | 60 | 65.0% | 90.7% | 65.0% | 75.7% |
| 53 | Target Spot (Tomato) | 60 | 66.7% | 67.8% | 66.7% | 67.2% |
| 54 | Target spot (Cotton) | 60 | 90.0% | 88.5% | 90.0% | 89.3% |
| 55 | Tomato Yellow Leaf Curl Virus (Tomato) | 60 | 91.7% | 83.3% | 91.7% | 87.3% |
| 56 | Tomato mosaic virus (Tomato) | 60 | 85.0% | 85.0% | 85.0% | 85.0% |
| 57 | Unknown Disease | 75 | 86.7% | 94.2% | 86.7% | 90.3% |
| 58 | Yellow (Sugarcane) | 60 | 50.0% | 81.1% | 50.0% | 61.9% |
| 59 | healthy (Apple) | 60 | 88.3% | 94.6% | 88.3% | 91.4% |
| 60 | healthy (Blueberry) | 60 | 96.7% | 85.3% | 96.7% | 90.6% |
| 61 | healthy (Cherry (including sour)) | 60 | 98.3% | 88.1% | 98.3% | 92.9% |
| 62 | healthy (Corn (maize)) | 60 | 95.0% | 90.5% | 95.0% | 92.7% |
| 63 | healthy (Grape) | 60 | 95.0% | 91.9% | 95.0% | 93.4% |
| 64 | healthy (Peach) | 60 | 98.3% | 88.1% | 98.3% | 92.9% |
| 65 | healthy (Pepper, bell) | 60 | 98.3% | 69.4% | 98.3% | 81.4% |
| 66 | healthy (Potato) | 60 | 78.3% | 81.0% | 78.3% | 79.7% |
| 67 | healthy (Raspberry) | 60 | 91.7% | 96.5% | 91.7% | 94.0% |
| 68 | healthy (Soybean) | 60 | 75.0% | 91.8% | 75.0% | 82.6% |
| 69 | healthy (Strawberry) | 60 | 76.7% | 88.5% | 76.7% | 82.1% |
| 70 | healthy (Tomato) | 60 | 75.0% | 80.4% | 75.0% | 77.6% |

## 9. Full Scikit-Learn Classification Report

```
                                                    precision    recall  f1-score   support

                       Algal Leaf Spot (Jackfruit)     0.9821    0.9167    0.9483        60
                               Anthracnose (Mango)     0.9672    0.9833    0.9752        60
                                   Aphids (Cotton)     0.9667    0.9667    0.9667        60
                                Apple scab (Apple)     0.9800    0.8167    0.8909        60
                         Bacterial Blight (Cotton)     0.8871    0.9167    0.9016        60
                          Bacterial Canker (Mango)     0.9836    1.0000    0.9917        60
                     Bacterial Leaf Spot (Pumpkin)     0.7857    0.7333    0.7586        60
                            Bacterial spot (Peach)     0.9434    0.8333    0.8850        60
                     Bacterial spot (Pepper, bell)     0.8226    0.8500    0.8361        60
                           Bacterial spot (Tomato)     0.7703    0.9500    0.8507        60
                      BacterialBlights (Sugarcane)     0.9474    0.9000    0.9231        60
                           Black Rot (Cauliflower)     0.8082    0.9833    0.8872        60
                            Black Spot (Jackfruit)     0.9831    0.9667    0.9748        60
                                 Black rot (Apple)     0.9492    0.9333    0.9412        60
                                 Black rot (Grape)     0.8571    0.9000    0.8780        60
                                  BrownSpot (Rice)     0.7812    0.8333    0.8065        60
                          Cedar apple rust (Apple)     0.9492    0.9333    0.9412        60
Cercospora leaf spot Gray leaf spot (Corn (maize))     0.8627    0.7333    0.7928        60
                        Common rust (Corn (maize))     1.0000    0.8667    0.9286        60
                            Cutting Weevil (Mango)     1.0000    1.0000    1.0000        60
                                  Die Back (Mango)     1.0000    0.9833    0.9916        60
                            Downy Mildew (Pumpkin)     0.7727    0.8500    0.8095        60
                             Early blight (Potato)     0.9556    0.7167    0.8190        60
                             Early blight (Tomato)     0.7826    0.6000    0.6792        60
                      Esca (Black Measles) (Grape)     0.9792    0.7833    0.8704        60
                                Gall Midge (Mango)     0.9677    1.0000    0.9836        60
          Haunglongbing (Citrus greening) (Orange)     0.8824    1.0000    0.9375        60
                             Healthy (Cauliflower)     0.9792    0.7833    0.8704        60
                                  Healthy (Cotton)     0.9677    1.0000    0.9836        60
                               Healthy (Jackfruit)     0.8261    0.9500    0.8837        60
                                   Healthy (Mango)     0.9091    1.0000    0.9524        60
                                    Healthy (Rice)     0.5316    0.7000    0.6043        60
                               Healthy (Sugarcane)     0.6310    0.8833    0.7361        60
                            Healthy Leaf (Pumpkin)     0.8028    0.9500    0.8702        60
                                      Hispa (Rice)     0.6818    0.5000    0.5769        60
                              Late blight (Potato)     0.8448    0.8167    0.8305        60
                              Late blight (Tomato)     0.7727    0.8500    0.8095        60
                                Leaf Mold (Tomato)     0.7222    0.8667    0.7879        60
        Leaf blight (Isariopsis Leaf Spot) (Grape)     1.0000    0.9167    0.9565        60
                          Leaf scorch (Strawberry)     0.9649    0.9167    0.9402        60
                                  LeafBlast (Rice)     0.6852    0.6167    0.6491        60
                                Mosaic (Sugarcane)     0.7308    0.6333    0.6786        60
                          Mosaic Disease (Pumpkin)     0.8438    0.9000    0.8710        60
               Northern Leaf Blight (Corn (maize))     0.7333    0.9167    0.8148        60
                           Powdery Mildew (Cotton)     0.9831    0.9667    0.9748        60
                            Powdery Mildew (Mango)     1.0000    0.9833    0.9916        60
                          Powdery Mildew (Pumpkin)     0.8864    0.6500    0.7500        60
          Powdery mildew (Cherry (including sour))     0.9677    1.0000    0.9836        60
                                RedRot (Sugarcane)     0.6714    0.7833    0.7231        60
                                  Rust (Sugarcane)     0.7500    0.8500    0.7969        60
                       Septoria leaf spot (Tomato)     0.7368    0.7000    0.7179        60
                               Sooty Mould (Mango)     1.0000    0.9833    0.9916        60
     Spider mites Two-spotted spider mite (Tomato)     0.9070    0.6500    0.7573        60
                              Target Spot (Tomato)     0.6780    0.6667    0.6723        60
                              Target spot (Cotton)     0.8852    0.9000    0.8926        60
            Tomato Yellow Leaf Curl Virus (Tomato)     0.8333    0.9167    0.8730        60
                      Tomato mosaic virus (Tomato)     0.8500    0.8500    0.8500        60
                                   Unknown Disease     0.9420    0.8667    0.9028        75
                                Yellow (Sugarcane)     0.8108    0.5000    0.6186        60
                                   healthy (Apple)     0.9464    0.8833    0.9138        60
                               healthy (Blueberry)     0.8529    0.9667    0.9062        60
                 healthy (Cherry (including sour))     0.8806    0.9833    0.9291        60
                            healthy (Corn (maize))     0.9048    0.9500    0.9268        60
                                   healthy (Grape)     0.9194    0.9500    0.9344        60
                                   healthy (Peach)     0.8806    0.9833    0.9291        60
                            healthy (Pepper, bell)     0.6941    0.9833    0.8138        60
                                  healthy (Potato)     0.8103    0.7833    0.7966        60
                               healthy (Raspberry)     0.9649    0.9167    0.9402        60
                                 healthy (Soybean)     0.9184    0.7500    0.8257        60
                              healthy (Strawberry)     0.8846    0.7667    0.8214        60
                                  healthy (Tomato)     0.8036    0.7500    0.7759        60

                                          accuracy                         0.8604      4275
                                         macro avg     0.8670    0.8603    0.8591      4275
                                      weighted avg     0.8673    0.8604    0.8592      4275

```
