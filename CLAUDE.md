# Water Quality Classification Project - AIC380 Lab Assignment 3

## Project Context
This is **Week 1 of a 3-week research-to-production pipeline**:
- **Week 1 (Lab 3)**: Literature-backed baseline DL models + weight archiving + multi-metric benchmarking
- **Week 2 (Lab 4)**: Custom proposed architecture + ablation study
- **Week 3 (Terminal Project)**: Web interface integration + defense viva

This is an **individual lab assignment** for AIC380 course.

## Dataset Information
- **File**: `water_quality.csv`
- **Size**: ~19,000 samples
- **Task**: 5-class classification
  - Excellent
  - Good
  - Poor
  - Very Poor yet Drinkable
  - Unsuitable for Drinking

## Fixed Project Decisions

### Input Features (14 chemical parameters only)
Use ONLY these columns as input features:
- pH, EC, CO3, HCO3, Cl, SO4, NO3, TH, Ca, Mg, Na, K, F, TDS

**EXCLUDE from input:**
- WQI (Water Quality Index) - has mathematical relationship with target
- Location columns (Well_ID, State, District, Block, Village, Latitude, Longitude, Year)
- Target variable: "Water Quality Classification"

### Data Split
- **70% Training / 15% Validation / 15% Test**
- **Stratified split** (maintain class proportions across all splits)
- **Random seed: 42** (for reproducibility across Lab 3 and Lab 4)

### Models to Implement (4 baseline architectures)
1. **MLP** (Multi-Layer Perceptron) - Basic fully-connected feedforward network
2. **Residual MLP** - MLP with skip connections for better gradient flow
3. **1D-CNN** - Convolutional Neural Network for 1D tabular data
4. **TabNet** - Attention-based architecture specifically designed for tabular data

All models must be implemented in **PyTorch**.

### Out of Scope
- Bathing water quality assessment (not part of this assignment)
- Regression tasks (we're doing classification only)
- Traditional ML models (Random Forest, SVM, etc.) - only deep learning baselines
- External LLM API wrappers - must train real neural networks locally

## Project Structure (Assignment PDF Specification)

```
water-quality-analysis/
│
├── configs/
│   └── config.yaml                    # Random seed, split ratios, hyperparameters, paths
│
├── src/
│   ├── data_pipeline.py              # M1: Cleaning, leakage-free splits, saved preprocessors
│   ├── metrics.py                    # M3: Shared multi-metric evaluation module
│   └── baselines/
│       ├── mlp.py                    # Baseline 1: Standard MLP
│       ├── residual_mlp.py           # Baseline 2: Residual MLP
│       ├── cnn_1d.py                 # Baseline 3: 1D-CNN
│       ├── tabnet.py                 # Baseline 4: TabNet
│       └── train_baselines.py        # M2: Training script for all 4 baselines
│
├── saved_models/
│   ├── preprocessors/
│   │   ├── scaler.pkl                # StandardScaler fitted ONLY on train
│   │   ├── class_map.json            # Label encoding mapping
│   │   ├── class_weights.json        # Class weights for imbalanced dataset
│   │   └── split_indices.json        # Exact train/val/test indices for Lab 4 reuse
│   ├── baselines/
│   │   ├── mlp_best.pt               # Best MLP weights
│   │   ├── residual_mlp_best.pt      # Best Residual MLP weights
│   │   ├── cnn_1d_best.pt            # Best 1D-CNN weights
│   │   └── tabnet_best.pt            # Best TabNet weights
│   └── weights_manifest.json         # Metadata: file size, params, framework, best epoch
│
├── experiments/
│   ├── lab3_baselines_table.csv      # Multi-metric comparison table
│   ├── training_curves/              # Loss/accuracy plots per model
│   └── confusion_matrices/           # Confusion matrix per model
│
├── data/
│   ├── raw/
│   │   └── water_quality.csv         # Original dataset
│   └── processed/
│       ├── train.csv                 # 70% training split
│       ├── val.csv                   # 15% validation split
│       └── test.csv                  # 15% test split
│
├── literature/
│   └── literature_survey.md          # 4 papers (2024-2026) summary table
│
├── requirements.txt                  # Pinned dependencies
├── CLAUDE.md                        # This file - project documentation for Claude
├── README.md                        # Project overview
└── Lab3_Technical_Report.pdf        # Final 3-4 page report
```

## Implementation Guidelines

### Module 1: Leakage-Free Data Pipeline (src/data_pipeline.py)

**Critical Requirements:**

1. **Data Loading & Validation**
   - Load `water_quality.csv`
   - Verify 14 chemical features exist
   - Check basic statistics

2. **Data Cleaning (Assignment Requirement)**
   - **Remove duplicates**: `df.drop_duplicates()`
   - **Handle invalid values**:
     - Negative Fluoride (F < 0): Drop or set to 0
     - Extreme pH: Drop rows where pH < 0 or pH > 14
     - Extreme TDS: Drop rows where TDS < 0 or TDS > 50000
   - **Missing values**: Drop rows with NaN in 14 features or target

3. **Feature Selection**
   - Extract only 14 chemical parameters
   - Exclude WQI, location columns, and Year

4. **Stratified Split (70/15/15, seed=42)**
   - First split: 70% train, 30% temp (stratified by target)
   - Second split: 50-50 from temp = 15% val, 15% test (stratified)
   - **Save exact split indices** to `saved_models/preprocessors/split_indices.json`
   - This ensures Lab 4 uses identical test set

5. **Label Encoding**
   - Fit LabelEncoder **only on training data**
   - Transform val/test using same encoder
   - Save class mapping to `saved_models/preprocessors/class_map.json`

6. **Class Imbalance Handling**
   - Calculate class distribution in training set
   - Compute class weights using `sklearn.utils.class_weight.compute_class_weight`
   - Save to `saved_models/preprocessors/class_weights.json`
   - These weights will be used in CrossEntropyLoss

7. **Feature Scaling (LEAKAGE-FREE)**
   - Fit StandardScaler **only on training data**
   - Transform val/test using train statistics
   - Save scaler to `saved_models/preprocessors/scaler.pkl`
   - **Why critical?** Prevents data leakage - test data statistics must not influence training

8. **Save Processed Splits**
   - Save to `data/processed/train.csv`, `val.csv`, `test.csv`

**Viva Preparation - Data Pipeline:**

- **Q: Data leakage kya hai?**
  **A:** Jab test/validation data ki koi bhi information (mean, std, distribution) training mein accidentally use ho jaye. Ye cheating hai aur real-world performance overestimate hota hai.

- **Q: Stratified split kyun zaroori hai?**
  **A:** Class imbalance ke liye. Stratification se har split mein har class ka proportion equal rahega. Agar randomly split karein to kisi split mein minority class completely missing ho sakti hai.

- **Q: Split indices save kyun karte hain?**
  **A:** Lab 4 mein custom model ko bhi exact same test set par evaluate karna hai. Agar different test set use karein to baseline comparison fair nahi hoga.

- **Q: Class weights ka purpose?**
  **A:** Imbalanced dataset mein minority classes ko model ignore kar sakta hai. Class weights se minority classes ko loss mein zyada importance milti hai, model unhe bhi seekhne par forced hota hai.

---

### Module 2: Baseline Models (src/baselines/)

#### Baseline 1: Standard MLP (mlp.py)
**Architecture:**
```
Input (14) → Dense(128) → ReLU → Dropout(0.3)
          → Dense(64) → ReLU → Dropout(0.3)
          → Dense(32) → ReLU → Dropout(0.2)
          → Output(5)
```

**Key Points:**
- Simple fully-connected feedforward network
- Neurons decrease per layer (128 → 64 → 32)
- ReLU activation for non-linearity
- Dropout for regularization (prevent overfitting)
- Good baseline to compare against

**Viva:**
- **Q: MLP kya hai?**
  **A:** Multi-Layer Perceptron - basic neural network jisme har neuron next layer ke sab neurons se connected hai (fully connected).
- **Q: Dropout kyun use karte hain?**
  **A:** Training ke dauran randomly kuch neurons ko off kar dete hain taake model sab neurons par depend na kare. Overfitting kam hota hai.

#### Baseline 2: Residual MLP (residual_mlp.py)
**Architecture:**
```
Input (14) → [Dense(64) → ReLU → Dense(64)] + Input → ReLU
          → [Dense(64) → ReLU → Dense(64)] + Previous → ReLU
          → Dense(5)
                     ↑_______________|
                     (skip connection)
```

**Key Points:**
- MLP with skip/residual connections
- Input added to output of each block
- Inspired by ResNet (2015)
- Better gradient flow in deeper networks

**Viva:**
- **Q: Skip connection ka faida?**
  **A:** Deep networks mein vanishing gradient problem hoti hai. Skip connections se gradients directly flow karte hain, training stable rehti hai.
- **Q: Vanishing gradient kya hai?**
  **A:** Deep networks mein backpropagation ke dauran gradients chhote hote jate hain, initial layers ko update nahi hota. Skip connections se ye problem solve hota hai.

#### Baseline 3: 1D-CNN (cnn_1d.py)
**Architecture:**
```
Input (14, 1) → Conv1D(32, kernel=3) → ReLU → BatchNorm → MaxPool
              → Conv1D(64, kernel=3) → ReLU → BatchNorm → MaxPool
              → Flatten → Dense(64) → ReLU → Dropout(0.3)
              → Output(5)
```

**Key Points:**
- Treats 14 features as 1D sequence
- Conv1D filters learn local patterns (e.g., pH-TDS correlation)
- MaxPooling extracts important features
- BatchNorm stabilizes training
- Good for capturing feature interactions

**Viva:**
- **Q: CNN tabular data par kyun?**
  **A:** Features ke beech spatial/sequential relationships ho sakti hain. E.g., Ca aur Mg related minerals hain. CNN ye patterns automatically seekh leta hai.
- **Q: Kernel size 3 ka matlab?**
  **A:** 3 adjacent features dekhega at a time. Local relationships capture karne ke liye.
- **Q: MaxPooling kya karta hai?**
  **A:** Downsampling + most important features select karta hai. Noise reduce hota hai, computation bhi kam hota hai.

#### Baseline 4: TabNet (tabnet.py)
**Architecture:**
- Uses `pytorch-tabnet` library
- Attention-based sequential decision making
- Interpretable feature selection

**Key Parameters:**
```python
n_d=64,          # Width of decision prediction layer
n_a=64,          # Width of attention embedding  
n_steps=5,       # Number of sequential attention steps
gamma=1.5,       # Coefficient for feature reusability
n_independent=2, # Number of independent GLU layers
n_shared=2       # Number of shared GLU layers
```

**Key Points:**
- Specifically designed for tabular data
- Attention mechanism decides which features are important
- Sequential decision steps (like ensemble)
- Interpretable - can visualize which features were used
- Usually best performing but slower inference

**Viva:**
- **Q: TabNet ka main advantage?**
  **A:** Interpretability + performance. Attention weights dikha sakta hai, so we know kyun particular prediction kiya.
- **Q: n_steps kya hai?**
  **A:** Decision ko kitne sequential steps mein lena hai. Zyada steps = more complex reasoning but more parameters.
- **Q: Attention mechanism kya hai?**
  **A:** Har step par model decide karta hai kaunse features important hain current prediction ke liye. Human thinking ke tarah - sab features equally nahi dekhte, important ones par focus karte hain.

---

#### Training Script (train_baselines.py)

**Training Process:**
1. Load config from `configs/config.yaml`
2. Load preprocessed data and class weights
3. For each of 4 models:
   - Initialize model architecture
   - Setup loss function with class weights
   - Setup optimizer
   - Training loop with early stopping
   - Save best checkpoint based on validation loss

**Training Configuration (configs/config.yaml):**
```yaml
seed: 42

data:
  raw_path: "data/raw/water_quality.csv"
  processed_path: "data/processed/"
  features: [pH, EC, CO3, HCO3, Cl, SO4, NO3, TH, Ca, Mg, Na, K, F, TDS]
  target: "Water Quality Classification"

split:
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  stratify: true

training:
  batch_size: 32
  max_epochs: 100
  learning_rate: 0.001
  patience: 10  # Early stopping patience
  
paths:
  preprocessors: "saved_models/preprocessors/"
  baselines: "saved_models/baselines/"
  experiments: "experiments/"
```

**Key Training Details:**
- **Loss function**: `CrossEntropyLoss(weight=class_weights)` - handles class imbalance
- **Optimizer**: Adam (adaptive learning rate, works well for most tasks)
- **Learning rate**: 0.001 (standard starting point)
- **Batch size**: 32 (good balance between memory and convergence)
- **Max epochs**: 100 (with early stopping, usually stops before 100)
- **Early stopping patience**: 10 epochs (if validation loss doesn't improve for 10 consecutive epochs, stop training)
- **Checkpoint saving**: Save model when validation loss improves

**Viva - Training:**
- **Q: Early stopping kyun?**
  **A:** Overfitting rokne ke liye. Jab validation loss improve hona band ho jaye to training rok dete hain. Training loss kam ho raha hai par validation loss badh raha hai = overfitting.
  
- **Q: Patience 10 ka matlab?**
  **A:** 10 consecutive epochs tak validation loss improve nahi hui to stop. Agar 1-2 epochs bad performance ho to turant stop nahi karte, model ko recover karne ka chance dete hain.

- **Q: Best checkpoint save kyun?**
  **A:** Training ke dauran best performance wala model preserve karna chahte hain. Last epoch pe overfitting ho sakti hai, is liye lowest validation loss wala checkpoint use karte hain.

- **Q: Class weights kaise calculate hote hain?**
  **A:** Formula: `weight[c] = n_samples / (n_classes × n_samples_class[c])`. Jis class ke kam samples, uski zyada weight. Ye loss mein multiply hota hai, so minority class errors ko zyada penalty milti hai.

- **Q: Adam optimizer kyun?**
  **A:** Adam adaptive learning rate use karta hai - har parameter ke liye alag learning rate. SGD se better convergence, manual tuning kam chahiye. Industry standard hai for most tasks.

---

#### Weights Manifest (saved_models/weights_manifest.json)

**Purpose:** Track metadata for all saved model checkpoints for Lab 4 and Lab Terminal reuse.

**Format Template (PLACEHOLDER - Actual values will be filled after training):**
```json
{
  "mlp": {
    "filename": "mlp_best.pt",
    "file_size_mb": "PLACEHOLDER",
    "parameter_count": "PLACEHOLDER",
    "parameter_count_millions": "PLACEHOLDER",
    "framework": "pytorch",
    "best_epoch": "PLACEHOLDER",
    "best_val_loss": "PLACEHOLDER",
    "best_val_accuracy": "PLACEHOLDER"
  },
  "residual_mlp": {
    "filename": "residual_mlp_best.pt",
    "file_size_mb": "PLACEHOLDER",
    "parameter_count": "PLACEHOLDER",
    "parameter_count_millions": "PLACEHOLDER",
    "framework": "pytorch",
    "best_epoch": "PLACEHOLDER",
    "best_val_loss": "PLACEHOLDER",
    "best_val_accuracy": "PLACEHOLDER"
  },
  "cnn_1d": {
    "filename": "cnn_1d_best.pt",
    "file_size_mb": "PLACEHOLDER",
    "parameter_count": "PLACEHOLDER",
    "parameter_count_millions": "PLACEHOLDER",
    "framework": "pytorch",
    "best_epoch": "PLACEHOLDER",
    "best_val_loss": "PLACEHOLDER",
    "best_val_accuracy": "PLACEHOLDER"
  },
  "tabnet": {
    "filename": "tabnet_best.pt",
    "file_size_mb": "PLACEHOLDER",
    "parameter_count": "PLACEHOLDER",
    "parameter_count_millions": "PLACEHOLDER",
    "framework": "pytorch",
    "best_epoch": "PLACEHOLDER",
    "best_val_loss": "PLACEHOLDER",
    "best_val_accuracy": "PLACEHOLDER"
  }
}
```

**Viva:**
- **Q: Manifest file ka purpose?**
  **A:** Lab 4 aur Terminal Project mein ye weights load karenge. Manifest se pata chalta hai kaunsa model kitna heavy hai, kitne parameters hain, kaunse epoch par best performance mili.

- **Q: File size kyun important hai?**
  **A:** Deployment considerations ke liye. Agar model 100MB ka hai to mobile/edge devices par deploy karna mushkil hoga. Lab Terminal mein web interface banayenge - lightweight models better UX denge.

---

### Module 3: Multi-Metric Evaluation (src/metrics.py)

**Assignment Requirement: NO ACCURACY-ONLY REPORTING**

#### Metrics to Calculate (All models on test set)

**1. Classification Metrics:**
- **Accuracy**: Overall correct predictions percentage
- **Macro Precision**: Average precision across all classes (equal weight to each class)
- **Macro Recall**: Average recall across all classes
- **Macro F1-Score**: Harmonic mean of macro precision and recall
- **Weighted Precision**: Precision weighted by class support (number of samples)
- **Weighted Recall**: Recall weighted by class support
- **Weighted F1-Score**: Weighted harmonic mean

**2. ROC-AUC (One-vs-Rest):**
- For each class: Treat that class as positive, rest as negative
- Calculate AUC score
- Macro-average across all 5 classes

**3. Confusion Matrix:**
- 5×5 matrix showing predicted vs actual classes
- Visualize with heatmap (seaborn)

**4. Model Efficiency Metrics:**
- **Parameter Count (M)**: Total trainable parameters in millions
- **Inference Latency (ms/sample)**: Average time per single prediction
- **File Size (MB)**: Saved model checkpoint size

**Implementation Overview:**
```python
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix
)
import time

def evaluate_model(model, X_test, y_test):
    """
    Comprehensive evaluation of a trained model.
    Returns dictionary with all metrics.
    """
    
    # 1. Get predictions
    model.eval()
    with torch.no_grad():
        y_pred_proba = model(X_test)  # Probabilities for ROC-AUC
        y_pred = torch.argmax(y_pred_proba, dim=1)
    
    # 2. Classification metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro', zero_division=0
    )
    
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted', zero_division=0
    )
    
    # 3. ROC-AUC (One-vs-Rest)
    roc_auc_ovr = roc_auc_score(
        y_test, y_pred_proba.cpu().numpy(),
        multi_class='ovr',
        average='macro'
    )
    
    # 4. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # 5. Parameter count
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_count_millions = param_count / 1e6
    
    # 6. Inference latency (average over 100 runs)
    start_time = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = model(X_test[:1])  # Single sample
    end_time = time.time()
    latency_ms = ((end_time - start_time) / 100) * 1000
    
    return {
        'accuracy': accuracy,
        'macro_precision': precision_macro,
        'macro_recall': recall_macro,
        'macro_f1': f1_macro,
        'weighted_precision': precision_weighted,
        'weighted_recall': recall_weighted,
        'weighted_f1': f1_weighted,
        'roc_auc_ovr': roc_auc_ovr,
        'confusion_matrix': cm,
        'parameter_count_M': param_count_millions,
        'inference_latency_ms': latency_ms
    }
```

**Viva - Metrics:**

- **Q: Macro vs Weighted average ka difference?**
  **A:** 
  - **Macro**: Har class ka metric calculate karo aur simple average lo. Har class ko equal importance milti hai.
  - **Weighted**: Har class ka metric calculate karo aur uske support (number of samples) se multiply karke average lo. Jis class ke zyada samples, uski zyada importance.
  
  **Example:**
  - Class A: 100 samples, Precision = 0.9
  - Class B: 10 samples, Precision = 0.5
  - **Macro Precision** = (0.9 + 0.5) / 2 = 0.70
  - **Weighted Precision** = (0.9 × 100 + 0.5 × 10) / 110 = 0.86

- **Q: ROC-AUC One-vs-Rest (OvR) kya hai?**
  **A:** Multi-class problem ko multiple binary classification problems mein convert karte hain. Har class ke liye:
  - Us class = Positive
  - Baaki sab classes = Negative
  - AUC calculate karo (curve under area - probability ranking quality)
  - Sab classes ke AUCs ka average lo

- **Q: Inference latency kyun important hai?**
  **A:** Real-world deployment mein speed matters. Agar model accurate hai par 10 seconds leta hai to useless hai. Lab Terminal (Week 3) mein web interface banayenge - fast models better UX denge.

- **Q: Parameter count kyun track karein?**
  **A:** 
  - More parameters = More memory required
  - More parameters = Slower inference (usually)
  - More parameters = Overfitting risk (agar data kam hai)
  - Mobile/edge deployment ke liye lightweight models chahiye

---

#### Final Comparison Table (experiments/lab3_baselines_table.csv)

**Format Template (PLACEHOLDER - Actual values will be filled after evaluation):**
```csv
Model,Accuracy,Macro_Precision,Macro_Recall,Macro_F1,Weighted_Precision,Weighted_Recall,Weighted_F1,ROC_AUC_OvR,Parameters_M,Inference_Latency_ms,File_Size_MB
MLP,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER
Residual_MLP,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER
1D_CNN,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER
TabNet,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER,PLACEHOLDER
```

This table will be included in the Technical Report and used for comparison analysis.

---

#### Gap Analysis (Assignment Requirement)

**Purpose:** Identify specific failure modes in baseline models that Lab 4 custom architecture will address.

**6-Point Gap Analysis Template:**

**NOTE: "Observation" sections will be filled after training and evaluation. Only potential failure modes and solutions are listed here as template.**

**1. Minority Class Collapse:**
- **Observation**: [TO BE FILLED AFTER EVALUATION - Check confusion matrix for minority class performance]
- **Potential Why**: Despite class weights, minority classes may still be underrepresented.
- **Potential Lab 4 Solution**: Focal loss (focuses on hard examples) or SMOTE oversampling to balance classes better.

**2. Limited Feature Interaction Learning:**
- **Observation**: [TO BE FILLED AFTER EVALUATION - Analyze if MLP treats features independently]
- **Potential Why**: Simple dense layers don't explicitly model feature interactions.
- **Potential Lab 4 Solution**: Multi-head attention mechanism or feature interaction layers to capture complex non-linear relationships between chemical parameters.

**3. Overfitting Gap:**
- **Observation**: [TO BE FILLED AFTER TRAINING - Compare training vs validation accuracy]
- **Potential Why**: Models may memorize training patterns despite dropout and early stopping.
- **Potential Lab 4 Solution**: Stronger regularization (L2 weight decay, increased dropout), batch normalization, or data augmentation (feature noise injection).

**4. Inference Latency Trade-off:**
- **Observation**: [TO BE FILLED AFTER EVALUATION - Compare inference times across models]
- **Potential Why**: Attention mechanism and sequential decision steps add computational overhead.
- **Potential Lab 4 Solution**: Knowledge distillation - train TabNet as teacher, then distill into lightweight student model that balances accuracy and speed.

**5. Interpretability Limitation:**
- **Observation**: [TO BE FILLED AFTER EVALUATION - Check if models provide explanations]
- **Potential Why**: No built-in explainability mechanisms in MLP/CNN.
- **Potential Lab 4 Solution**: Integrated Gradients, SHAP values, or attention visualization for better explainability.

**6. Class Boundary Ambiguity:**
- **Observation**: [TO BE FILLED AFTER EVALUATION - Check confusion matrix for specific class pair confusions]
- **Potential Why**: Some classes may have overlapping WQI ranges, boundaries are fuzzy.
- **Potential Lab 4 Solution**: Ensemble approach or specialized architectures with class-specific branches to learn subtle differences.

**Dataset Limitation Acknowledgment:**

**WQI-Target Correlation:**
The Water Quality Index (WQI) is calculated using a weighted formula of the same 14 chemical parameters we use as input features. The target classification is derived from WQI thresholds:

- WQI < 50: Excellent
- 50-100: Good
- 100-200: Poor
- 200-300: Very Poor yet Drinkable
- WQI > 300: Unsuitable for Drinking

Since input features and target are mathematically related, the classification task is inherently easier than problems with truly independent features. High accuracy (>90%) is expected and does not necessarily indicate superior model design - it reflects the strong deterministic relationship in the data.

**This limitation will be acknowledged in the report** but does not diminish the value of:
1. Implementing leakage-free pipeline
2. Comparing multiple architectures
3. Multi-metric benchmarking
4. Identifying failure modes for improvement

**Viva:**
- **Q: Gap analysis ka purpose?**
  **A:** Baselines ki weaknesses identify karna taake Lab 4 mein custom architecture specifically in problems ko solve kare. Research mein ye "motivation" section hota hai - kyun existing solutions sufficient nahi hain.

- **Q: WQI limitation ka matlab?**
  **A:** WQI calculation mein chemical parameters ka weighted formula use hota hai jo water quality determine karta hai. Same parameters se classification bhi hota hai. To input aur output mathematically correlated hain. Is liye model ko "easy" problem mil raha hai compared to truly independent features. Academically ye acknowledge karna intellectual honesty hai.

---

## Git Commit Strategy (Assignment Requirement)

**Meaningful commits after each phase:**

```bash
# Phase 1: Initial setup
git init
git add .
git commit -m "feat: Initialize project structure with configs and folder hierarchy

- Created folder structure per assignment PDF specification
- Added configs/config.yaml with seed=42 and hyperparameters
- Added CLAUDE.md project documentation
- Added requirements.txt with pinned dependencies"

# Phase 2: Literature
git add literature/literature_survey.md
git commit -m "docs: Add literature survey table with 4 papers (2024-2026)

- Cited 4 peer-reviewed journal papers addressing water quality classification
- Mapped papers to baseline architectures (MLP, Residual MLP, CNN, TabNet)
- Summarized datasets, architectures, and evaluation metrics"

# Phase 3: Data pipeline
git add src/data_pipeline.py saved_models/preprocessors/
git commit -m "feat: Implement leakage-free data pipeline with stratified split

- Remove duplicates and handle invalid values (negative F, extreme pH/TDS)
- Stratified 70/15/15 split with seed=42
- Fit scaler ONLY on training data
- Save scaler, split indices, class weights, class map to preprocessors/
- Prevents data leakage for fair evaluation"

# Phase 4: Models
git add src/baselines/mlp.py src/baselines/residual_mlp.py src/baselines/cnn_1d.py src/baselines/tabnet.py
git commit -m "feat: Implement 4 baseline models (MLP, Residual MLP, 1D-CNN, TabNet)

- MLP: 3-layer feedforward with dropout
- Residual MLP: Skip connections for better gradient flow
- 1D-CNN: Conv layers for local pattern detection
- TabNet: Attention-based architecture for tabular data"

git add src/baselines/train_baselines.py
git commit -m "feat: Add training script with early stopping and class weights

- CrossEntropyLoss with class weights for imbalance
- Adam optimizer with lr=0.001
- Early stopping patience=10 epochs
- Save best checkpoint based on validation loss"

# Phase 5: Training
git add saved_models/baselines/ saved_models/weights_manifest.json
git commit -m "train: Train all 4 baselines and save best checkpoints

- Trained MLP, Residual MLP, 1D-CNN, TabNet to convergence
- Saved best weights based on validation loss
- Updated weights_manifest.json with metadata (params, file size, best epoch)"

# Phase 6: Evaluation
git add src/metrics.py
git commit -m "feat: Implement multi-metric evaluation in metrics.py

- Classification metrics: Accuracy, Macro/Weighted Precision-Recall-F1
- ROC-AUC (One-vs-Rest) for multi-class evaluation
- Confusion matrix visualization
- Efficiency metrics: Parameter count (M), inference latency (ms/sample)"

git add experiments/lab3_baselines_table.csv experiments/training_curves/ experiments/confusion_matrices/
git commit -m "results: Add baseline comparison table and visualizations

- Comprehensive metrics table for all 4 models
- Training curves (loss/accuracy over epochs)
- Confusion matrices showing class-wise performance"

# Phase 7: Analysis
git add literature/gap_analysis.md
git commit -m "docs: Add gap analysis identifying 6 failure modes for Lab 4

- Minority class collapse
- Limited feature interaction learning
- Overfitting gap
- Inference latency trade-off
- Interpretability limitation
- Class boundary ambiguity
- Acknowledged WQI-target correlation limitation"

# Phase 8: Final report
git add Lab3_Technical_Report.pdf README.md
git commit -m "docs: Complete Lab 3 Technical Report and README

- 3-4 page technical report with literature, results, gap analysis
- README with project overview and setup instructions"

# Tag for submission
git tag v1.0-lab3
git push origin main --tags
```

**Viva:**
- **Q: Git commits kyun important?**
  **A:** Industry mein version control essential hai. Har meaningful change ka record hota hai - kab kya kiya, kyun kiya. Team work mein har member ke contributions visible hain. Agar koi problem ho to previous working version par wapas ja sakte hain.

- **Q: Tag v1.0-lab3 ka purpose?**
  **A:** Assignment submission ke liye specific version mark karna. GitHub release banayenge is tag se. Instructor ye specific version evaluate karenge.

---

## Requirements.txt

```txt
# Core Deep Learning
torch
torchvision

# TabNet
pytorch-tabnet

# Data Processing
numpy
pandas
scikit-learn

# Visualization
matplotlib
seaborn

# Config Management
pyyaml

# Model Persistence
joblib

# Utilities
tqdm
```

**Note:** Version numbers are not pinned. The code will use whatever versions are already installed on the system. For reproducibility in team environments, consider pinning versions after confirming compatibility.

---

## Deliverables Checklist

### **A. GitHub Repository (tagged v1.0-lab3)** ✅
- [ ] configs/config.yaml with seed=42
- [ ] src/data_pipeline.py (leakage-free, cleaning, stratified split)
- [ ] src/metrics.py (multi-metric evaluation, NO accuracy-only)
- [ ] src/baselines/ (4 model files + train_baselines.py)
- [ ] saved_models/preprocessors/ (scaler, indices, class_weights, class_map)
- [ ] saved_models/baselines/ (4 .pt files)
- [ ] saved_models/weights_manifest.json
- [ ] experiments/ (CSV table, training curves, confusion matrices)
- [ ] literature/literature_survey.md (4 papers, 2024-2026)
- [ ] requirements.txt (pinned versions)
- [ ] Meaningful git commits after each phase

### **B. Lab 3 Technical Report (3-4 pages PDF)** ✅
- [ ] Literature table (4 papers, 2024-2026, mapped to baselines)
- [ ] Problem specification (input shape [14], output space [5 classes], loss function)
- [ ] Dataset split verification (class distribution table showing stratification)
- [ ] Data cleaning steps (duplicates removed, invalid values handled)
- [ ] 4-baseline multi-metric comparison table (all metrics, not just accuracy)
- [ ] Training curves (loss/accuracy plots for all models)
- [ ] Confusion matrices (all 4 models)
- [ ] Gap analysis (6 failure modes with Lab 4 solutions)
- [ ] WQI limitation acknowledgment

### **C. Live Verification (5-minute demo)** ✅
- [ ] Load saved scaler from saved_models/preprocessors/scaler.pkl
- [ ] Load split indices and show test set is locked
- [ ] Load best checkpoint for each model
- [ ] Run inference on test sample
- [ ] Show predictions
- [ ] Display metrics from experiments/lab3_baselines_table.csv

---

## Assessment Rubric Mapping (100 points)

| Criterion | Weight | Implementation | How to Demonstrate |
|-----------|--------|----------------|-------------------|
| **2024-2026 Literature Alignment** | 15% | 4 papers cited in literature/literature_survey.md, directly mapped to baselines (MLP, Residual MLP, CNN, TabNet) | Show table in report + citations |
| **Modular Data Pipeline & Integrity** | 20% | src/data_pipeline.py with duplicate removal, invalid value handling, leakage-free split, saved artifacts, clean repo | Run data_pipeline.py, show saved_models/preprocessors/ files, verify split_indices.json |
| **4 Baseline DL Models & Weights** | 35% | All 4 models converge cleanly, best weights saved in saved_models/baselines/, weights_manifest.json updated | Load each model, verify convergence in training curves, show manifest |
| **Multi-Metric Benchmark & Gap Analysis** | 30% | src/metrics.py (accuracy + precision/recall/F1 + ROC-AUC + latency + params), plots, 6-point gap analysis | Show lab3_baselines_table.csv, confusion matrices, gap analysis in report |
| **Individual Contribution** | - | Verified via Git commits | Show git log with commit history |
| **Total** | 100% | | |

---

## Development Workflow (Step-by-Step)

**Week 1 Sprint Timeline:**

1. ✅ **Day 1**: Project setup and planning
   - Create folder structure
   - Write configs/config.yaml
   - Setup requirements.txt
   - Git initialization

2. ✅ **Day 1-2**: Literature survey
   - Find 4 papers (2024-2026)
   - Create literature_survey.md table
   - Map papers to baseline architectures

3. ✅ **Day 2-3**: Data pipeline
   - Implement data_pipeline.py
   - Handle duplicates and invalid values
   - Stratified split with seed=42
   - Save preprocessors (scaler, indices, weights, class_map)
   - Git commit

4. ✅ **Day 3-4**: Implement models
   - Write mlp.py, residual_mlp.py, cnn_1d.py, tabnet.py
   - Write train_baselines.py
   - Git commit for models, commit for training script

5. ✅ **Day 4-5**: Train all models
   - Run train_baselines.py for all 4 models
   - Save best checkpoints
   - Update weights_manifest.json
   - Git commit

6. ✅ **Day 5-6**: Evaluation
   - Implement metrics.py
   - Evaluate all models on test set
   - Generate comparison table CSV
   - Create training curves plots
   - Create confusion matrices
   - Git commits

7. ✅ **Day 6**: Gap analysis
   - Analyze baseline failures
   - Write 6-point gap analysis
   - Acknowledge WQI limitation
   - Git commit

8. ✅ **Day 7**: Report writing
   - Write 3-4 page technical report
   - Include all tables, plots, analysis
   - Create README.md
   - Git commit, tag v1.0-lab3

9. ✅ **Day 7**: Live verification preparation
   - Test loading preprocessors
   - Test loading model checkpoints
   - Test inference pipeline
   - Prepare 5-minute demo

---

## Notes for Claude (AI Assistant Instructions)

- User is a **beginner** in deep learning
- Explain each step in **simple Roman Urdu** for viva preparation
- Code should be **well-commented** and **modular** (separate .py files, no monolithic notebooks)
- Focus on **clarity over complexity** - avoid advanced techniques not in scope
- Always use **seed=42** for reproducibility across all random operations
- When creating code, follow the **exact folder structure** specified in this document
- **PyTorch is mandatory** (no TensorFlow/Keras)
- **Assignment PDF structure is authoritative** - configs/config.yaml, src/data_pipeline.py, src/metrics.py, src/baselines/, saved_models/preprocessors/, saved_models/baselines/, weights_manifest.json
- Implement **data cleaning** (duplicates, invalid values) as per assignment requirement
- Use **class weights in CrossEntropyLoss** for imbalanced dataset
- **NO accuracy-only reporting** - must include Macro/Weighted Precision-Recall-F1, ROC-AUC, latency, parameter count
- Save **split indices** for Lab 4 reproducibility
- Create **meaningful git commits** after each phase
- Acknowledge **WQI limitation** in report (mathematical relationship between input and target)
- Gap analysis must identify **specific, addressable failure modes** for Lab 4
