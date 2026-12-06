# AIC380 Lab Assignment 3 - Water Quality Classification

This project implements baseline deep learning models for 5-class water quality classification as part of AIC380 Lab Assignment 3 (Week 1 of 3-week sprint).

## Project Status
- ✅ Phase 1: Project setup and configuration
- ✅ Phase 2: Leakage-free data pipeline implementation
- ⏳ Phase 3: Baseline models implementation (pending)
- ⏳ Phase 4: Training and evaluation (pending)

## Dataset
- **Source**: `water_quality.csv` (~19,000 samples)
- **Input**: 14 chemical parameters (pH, EC, CO3, HCO3, Cl, SO4, NO3, TH, Ca, Mg, Na, K, F, TDS)
- **Target**: 5-class water quality classification
  - Excellent
  - Good
  - Poor
  - Very Poor yet Drinkable
  - Unsuitable for Drinking

## Project Structure
```
water-quality-analysis/
├── configs/
│   └── config.yaml                    # Configuration (seed=42, paths, hyperparameters)
├── src/
│   ├── data_pipeline.py              # ✅ Leakage-free preprocessing
│   └── baselines/                    # (pending)
├── saved_models/
│   └── preprocessors/                # ✅ Scaler, class weights, split indices
├── data/
│   ├── raw/                          # Original dataset
│   └── processed/                    # ✅ Train/val/test splits (70/15/15)
└── experiments/                      # (pending)
```

## Completed Work

### Data Pipeline (src/data_pipeline.py)
- ✅ Data cleaning (removed 8 problematic rows: 7 duplicates + 1 negative F)
- ✅ Stratified train/val/test split (70/15/15, seed=42)
- ✅ Label encoding (5 classes → 0-4)
- ✅ Class weights computation (handles imbalance)
- ✅ Feature scaling with StandardScaler (leakage-free: fit only on train)
- ✅ Saved preprocessing artifacts for Lab 4 reproducibility

### Key Statistics
- **Final dataset**: 19,021 samples (after cleaning)
- **Train set**: 13,314 samples (70%)
- **Validation set**: 2,853 samples (15%)
- **Test set**: 2,854 samples (15%)
- **Class distribution**: Stratified across all splits

## Setup Instructions

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run Data Pipeline
```bash
python src/data_pipeline.py
```

## Next Steps
1. Implement 4 baseline models (MLP, Residual MLP, 1D-CNN, TabNet)
2. Implement training script with early stopping
3. Implement metrics.py for evaluation
4. Train all models and compare performance

## Author
Shanza RQ - AIC380 Lab Assignment 3 (Individual Project)

## Documentation
See `CLAUDE.md` for detailed project documentation and viva preparation notes.
