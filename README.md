# AIC380 Lab 3: Baseline Deep-Learning Models for Groundwater Quality Classification

Five-class drinking-water quality classification (Excellent, Good, Poor, Very Poor yet Drinkable,
Unsuitable for Drinking) from 14 chemical measurements of CPCB India groundwater data (19,029 records).
Four baseline deep-learning models are trained under identical conditions and benchmarked with several metrics.

Team: Shanza Razzaq (013), Sadia Akhtar (027), Umme Romana (030), Alisha Adil (048).

| Member | Reg. No. | Owned part |
|---|---|---|
| Shanza Razzaq | 013 | Data pipeline, split verification, literature survey, release |
| Sadia Akhtar | 027 | MLP and Residual MLP baselines |
| Umme Romana | 030 | 1D-CNN and TabNet baselines, training script, saved weights |
| Alisha Adil | 048 | Metrics, evaluation, plots, demo, gap analysis |

Report: `Lab3_Technical_Report.pdf` | Literature: `literature/literature_survey.md` | Gap analysis: `literature/gap_analysis.md`

## Results (held-out test set, 2,854 samples)

| Model | Accuracy | Macro-F1 | ROC-AUC (OvR) | Params (M) | Latency (ms/sample) |
|---|---|---|---|---|---|
| MLP | 0.9888 | 0.9848 | 0.9998 | 0.0124 | 0.031 |
| Residual MLP | 0.9685 | 0.9559 | 0.9992 | 0.0186 | 0.066 |
| 1D-CNN | 0.9299 | 0.9165 | 0.9960 | 0.0192 | 0.063 |
| TabNet | 0.8872 | 0.7964 | 0.9944 | 0.0223 | 0.829 |

Full table: `experiments/lab3_baselines_table.csv`. Important limitation: the label is a deterministic function of the
inputs (a linear regression on the 14 features predicts WQI with R2 = 1.0), so high accuracy mainly shows how well a model recovers that formula.

## Repository layout

```
configs/config.yaml            seed, split ratios, hyper-parameters, paths
src/data_pipeline.py           cleaning, stratified 70/15/15 split, scaler (train only), saved artifacts
src/metrics.py                 accuracy, macro/weighted P-R-F1, ROC-AUC, confusion matrix, latency
src/baselines/                 mlp.py, residual_mlp.py, cnn_1d.py, tabnet.py, registry.py, loader.py,
                               train_baselines.py, report_models/ (architectures used to reload the saved weights)
src/evaluate_baselines.py      reloads saved weights, evaluates on the test set, writes tables and plots
src/demo_reload.py             live-verification demo (reload scaler + all four models)
src/build_report.py            builds the PDF report from the saved results
saved_models/preprocessors/    scaler.pkl, class_map.json, class_weights.json, split_indices.json
saved_models/baselines/        mlp_best.pt, residual_mlp_best.pt, cnn_1d_best.pt, tabnet_best.zip
saved_models/weights_manifest.json   file size, parameters, framework, best epoch, SHA-256
experiments/                   results table, per-class metrics, confusion matrices, training curves
```

## How to reproduce

```bash
pip install -r requirements.txt
python src/data_pipeline.py                 # cleaning, split, scaler, class weights
python -m src.baselines.train_baselines     # optional: retraining overwrites the saved weights
python -m src.evaluate_baselines            # test-set metrics (writes a separate *_rerun.csv)
python -m src.demo_reload                   # reload everything from disk and verify
```

The raw CSV `data/raw/water_quality.csv` is the CPCB groundwater dataset distributed in
github.com/ruthuraraj-ml/deep-learning-for-groundwater-quality-assessment (used as a data source only; no code was reused).

## Method notes

- Inputs: only the 14 chemical features; WQI and location columns are excluded.
- Leakage control: scaler and label encoder are fitted on the training split only; split indices are saved so Lab 4 uses the same test set.
- Training: class-weighted cross-entropy, Adam, early stopping (patience 10) on validation loss, best checkpoint saved.
- The Residual MLP uses LayerNorm instead of BatchNorm because BatchNorm was unstable on the heavy-tailed features.
- TabNet (pytorch-tabnet) stores its weights as a `.zip` archive rather than a `.pt` file.
- Bathing-water suitability is out of scope (no microbial data in the dataset).

## Lab 4 (v2.0-lab4): proposed model, ablation, comparison, inference

| Step | Command | Output |
|---|---|---|
| Train proposed OSR-MLP (seed 42) | `python src/train_proposed.py` | `saved_models/proposed/best_model.pt`, manifest entry `proposed` |
| Ablation (6 variants x 5 seeds) | `python src/ablation_study.py` | `saved_models/ablations/`, `experiments/lab4_ablation_table.csv`, delta plot |
| Master comparison + 5-case error audit | `python src/compare_models.py` | `experiments/lab4_master_comparison.csv`, confusion matrix, ROC/PR, `lab4_failure_audit.csv` |
| Figures (architecture, SHAP) | `python src/make_figures.py` | `experiments/lab4_*.png` |
| Standalone inference (weights + preprocessors only) | `python src/inference.py` | prediction, confidence, latency_ms, SHAP explanation |
| Report | `python src/build_lab4_report.py` | `Lab4_Experiment_Report.pdf` |

Model choices (dual-view asinh stem, SE blocks, ReZero residuals, LR scheduler) were fixed on the validation set; the test set is only read to produce the reported tables.
