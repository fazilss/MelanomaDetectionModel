# 🩺 Melanoma Detection with Deep Learning

This project builds an end-to-end **deep learning system for melanoma detection** using dermoscopic images of skin lesions. It explores multiple CNN architectures (custom CNNs and transfer learning models) and focuses on **maximising recall for malignant cases** to reduce the risk of missed cancers. The final model is based on **InceptionV3**, exported to **TensorFlow Lite** for mobile (Android) deployment.

---

## Goal & Use Case

- **Goal:** Classify dermoscopic images as **benign** or **malignant (melanoma)**.
- **Priority:** High **recall for malignant cases** (catch as many true melanomas as possible), even if it means accepting a few more false positives.
- **Real-world use case:** A mobile-friendly AI assistant that can support dermatologists or act as a **pre-screening tool** for early melanoma detection.

Why it matters:

- Melanoma can be **up to 99% survivable when detected early**, but is deadly if missed.
- AI can help with early detection, especially in settings with limited specialist access.

---

## Dataset

- **Source:** Kaggle – Melanoma cancer dataset (Bhavesh Mittal).
- **Content:** Dermoscopic images of **benign** and **malignant** lesions.
- **Structure:**
  - `train/` – used for training + validation
  - `test/` – held-out test set for final evaluation
- The dataset is roughly **balanced** between benign and malignant images.

---

## Data Exploration & Preprocessing

Key steps:

- **Class distribution check:** Verified benign vs malignant counts and plotted a bar chart to confirm balance.
- **Sample inspection:** Displayed sample images from both classes to confirm label quality and variation.
- **Image integrity:** Checked dimensions and identified any corrupt images.

Preprocessing and augmentation:

- **Data augmentation** on training images:
  - Rotation  
  - Width/height shifts  
  - Zoom  
  - Shear transformation  
  - Horizontal flip  
- **Normalization:** Rescaled pixel values from `[0, 255]` to `[0, 1]`.
- **Splits:**
  - Training set: 80%  
  - Validation set: 20%  
  - Separate test set: only used at the end for final evaluation.

---

## Model Development

### 1. Baseline CNN

- Simple CNN with **3 convolutional layers**, max pooling, dropout.
- Good at feature extraction but limited depth and representation power.
- **Performance (approx.):**
  - Accuracy: ~87%
  - Malignant recall: ~80% (too many false negatives)
- Issue: High false negatives → not acceptable in a medical screening context.

---

### 2. Deeper CNN

To address the false negatives, a deeper custom CNN was built:

- Added more convolutional layers (including a 256-filter layer).
- Introduced **Batch Normalization** to stabilise training.
- Adjusted **dropout** (around 0.3) to reduce under/overfitting.
- Introduced **class weights** to emphasize malignant cases during training.

**Outcome (approx.):**

- Malignant recall improved from ~80% → ~91.6%  
- Overall accuracy dropped slightly (~87% → ~85%)  
- Precision for malignant cases decreased (more false positives)  
- F1-score stayed roughly stable  

This version clearly showed the **trade-off**: more sensitive to melanomas, but with more “false alarm” malignant predictions.

---

### 3. Transfer Learning Experiments

To improve performance further, multiple pre-trained ImageNet models were tried:

- **VGG16**
- **ResNet50**
- **InceptionV3**
- **Xception**
- **MobileNetV2**  

Adjustments made:

- **Class weighting:** Higher weight given to the malignant class (e.g. 1:3) to reduce false negatives.  
- **Decision threshold:** Lowered below 0.5 (e.g. 0.4) to increase sensitivity to malignant cases.  
- **Image augmentation:** More aggressive augmentation to encourage better generalisation.  
- **Fine-tuning:** Early layers frozen, later layers unfrozen and fine-tuned for melanoma-specific features.  

**Key Findings (first round):**

- InceptionV3 showed the best **recall** for malignant cases.
- Xception was close but had slightly more false negatives.
- MobileNetV2 was efficient and accurate but had lower recall.

---

### 4. Focused Training on Top 3 Models

The top-performing architectures **InceptionV3, Xception, and MobileNetV2** were trained more deeply:

- Adjusted **class weights** again (e.g. from (1.0, 3.0) to (1.2, 3.5)) to rebalance precision vs recall.
- Tweaked **decision thresholds** (e.g. around 0.35–0.4) to reduce false positives while maintaining high recall.
- Unfroze the last layers of each model to refine decision boundaries.

**Final outcome:**

- InceptionV3 emerged as the **best overall model**.
- It provided a strong balance of:
  - High overall accuracy  
  - Very high recall for malignant cases  
  - Reasonable precision  
  - Good ROC AUC  

Approximate final metrics (InceptionV3):

- **Accuracy:** ~92%  
- **Malignant recall:** ~94%  
- **Benign precision:** ~93%  
- **F1-scores:** ~92%  
- Confusion matrix showed **low false negatives** and controlled false positives, which is crucial for clinical use. 

---

## Hyperparameter Tuning & Fine-Tuning

### Keras Tuner (Random Search)

- Tuned:
  - Dense layer units  
  - Dropout rates  
  - Learning rates  
- Narrowed the search space intentionally to:
  - Avoid huge compute cost  
  - Prevent overfitting to the validation set  
  - Keep the pipeline realistic for deployment constraints

**Result:** The untuned InceptionV3 model actually performed **better** than the tuned version. Reasons considered:

- The original hyperparameters were already near-optimal.
- Some tuned configurations overfitted to validation data.
- Extra regularisation (e.g. higher dropout) may have removed useful signal.

### Manual Fine-Tuning

- Unfroze selected deeper layers of InceptionV3.
- Used **very low learning rate** and callbacks (EarlyStopping, ReduceLROnPlateau).
- Tried adjusted class weights and training for a few extra epochs.

Again, the manually fine-tuned model **did not outperform** the original InceptionV3 configuration, likely due to limited data and risk of overfitting.

---

## Deployment (Android + TFLite)

To make the solution practical for real-world use:

- The final **InceptionV3 model** was saved and converted to **TensorFlow Lite** (`.tflite`) for on-device inference.
- This enables **Android deployment**, allowing a mobile app to run melanoma predictions locally using the camera or gallery images.  

This aligns with the original motivation: a **mobile-friendly AI assistant** for skin cancer screening support.

---

## Tech Stack

- **Frameworks & Libraries**
  - TensorFlow / Keras (CNNs, transfer learning, TFLite)
  - Keras Tuner (hyperparameter tuning)
  - NumPy, Pandas (data handling)
  - Matplotlib, Seaborn (visualisation)
  - scikit-learn (metrics, classification report, confusion matrix)
- **Models**
  - Custom CNNs (baseline + deeper CNN)
  - Transfer learning: VGG16, ResNet50, InceptionV3, Xception, MobileNetV2
- **Deployment**
  - TensorFlow Lite for Android integration

---

## Future Work

- Use a **larger and more diverse dataset** to improve generalisation.
- Explore **ensembling** multiple models for more robust predictions.
- Add **uncertainty estimation** or explainability (e.g. Grad-CAM) to help clinicians trust model outputs.
- Integrate the TFLite model into a production-ready Android app with a clean UI.
- Further refine class weights and thresholds for different clinical settings.

---

## Author

**Fazila Bughari**  
https://www.linkedin.com/in/fazila-bughari-509792272/
