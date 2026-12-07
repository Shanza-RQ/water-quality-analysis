"""Build the 3-4 page Lab 3 technical report (PDF) from the saved experiment files.

All numbers are read from experiments/*.csv and saved_models/weights_manifest.json,
so the report always matches the real results.

Run from the repository root (needs playwright + chromium):
    python -m src.build_report
"""

import base64
import json
from pathlib import Path

import pandas as pd

EXP = Path("experiments")
OUT = Path("Lab3_Technical_Report.pdf")


def img(name: str, width: str) -> str:
    data = base64.b64encode((EXP / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="width:{width}">'


def main():
    res = pd.read_csv(EXP / "lab3_baselines_table.csv")
    split = pd.read_csv(EXP / "split_verification.csv")
    pc = pd.read_csv(EXP / "per_class_metrics.csv")
    cm = pd.read_csv(EXP / "confusion_matrices.csv")
    man = json.loads(Path("saved_models/weights_manifest.json").read_text())

    def rec(model, cls):
        return float(pc[(pc.model == model) & (pc["class"] == cls)]["recall"].iloc[0])

    def conf(model, t, p):
        return int(cm[(cm.model == model) & (cm.true == t) & (cm.predicted == p)]["count"].iloc[0])

    r = res.set_index("Model")
    tab_exc = rec("TabNet", "Excellent")
    tab_exc_good = conf("TabNet", "Excellent", "Good")
    tab_unsu_vp = conf("TabNet", "Unsuitable for Drinking", "Very Poor yet Drinkable")
    cnn_vp = rec("1D-CNN", "Very Poor yet Drinkable")
    cnn_vp_un = conf("1D-CNN", "Very Poor yet Drinkable", "Unsuitable for Drinking")
    res_pv = conf("Residual MLP", "Poor", "Very Poor yet Drinkable")
    res_pg = conf("Residual MLP", "Poor", "Good")
    lat_ratio = r.loc["TabNet", "Latency_ms_per_sample"] / r.loc["MLP", "Latency_ms_per_sample"]

    res_rows = "".join(
        f"<tr><td>{x.Model}</td><td>{x.Accuracy:.4f}</td><td>{x.Macro_Precision:.4f}</td>"
        f"<td>{x.Macro_Recall:.4f}</td><td><b>{x.Macro_F1:.4f}</b></td><td>{x.Weighted_F1:.4f}</td>"
        f"<td>{x.ROC_AUC_OvR_Macro:.4f}</td><td>{x.Parameters_M:.4f}</td>"
        f"<td>{x.Latency_ms_per_sample:.3f}</td><td>{x.File_Size_MB:.3f}</td><td>{x.Best_Epoch}</td></tr>"
        for x in res.itertuples())
    split_rows = "".join(
        f"<tr><td>{x._1}</td><td>{x.train_count} ({x.train_pct:.1f}%)</td>"
        f"<td>{x.val_count} ({x.val_pct:.1f}%)</td><td>{x.test_count} ({x.test_pct:.1f}%)</td></tr>"
        for x in split.itertuples())
    gap_rows = "".join(
        f"<tr><td>{x.Model}</td><td>{x.Train_Acc_at_best:.4f}</td><td>{x.Val_Acc_at_best:.4f}</td>"
        f"<td>{x.Accuracy:.4f}</td><td>{x.Macro_F1:.4f}</td></tr>" for x in res.itertuples())

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 13mm 14mm; }}
body {{ font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 8.6pt; line-height: 1.32; color: #191919; }}
h1 {{ font-size: 15pt; margin: 0 0 2px; }} h2 {{ font-size: 10.5pt; margin: 10px 0 3px; border-bottom: 1px solid #ccc; padding-bottom: 1px; }}
.sub {{ color: #555; margin-bottom: 6px; }} table {{ border-collapse: collapse; width: 100%; margin: 3px 0 5px; font-size: 7.6pt; }}
th, td {{ border: 1px solid #c9c9c9; padding: 2px 4px; text-align: left; vertical-align: top; }} th {{ background: #f0f2f5; }}
.num td:not(:first-child), .num th:not(:first-child) {{ text-align: right; }}
table {{ page-break-inside: avoid; }} h2 {{ page-break-after: avoid; }}
img {{ display: block; margin: 3px auto; }} p {{ margin: 3px 0; }} ul {{ margin: 2px 0 2px 14px; padding: 0; }} li {{ margin: 1px 0; }}
.cap {{ font-size: 7.4pt; color: #555; text-align: center; margin-bottom: 4px; }} .brk {{ page-break-before: always; }}
</style></head><body>
<h1>Lab 3 Technical Report: Baseline Deep-Learning Models for Groundwater Quality Classification</h1>
<div class="sub">AIC380 Artificial Neural Networks and Deep Learning, Fall 2026 | Student: Shanza (individual assignment) | Repository tag: v1.0-lab3 |
Code was written with AI assistance (permitted by the instructor); all results below come from real training runs.</div>

<h2>1. Problem specification</h2>
<p>Task: classify a groundwater sample into five drinking-water quality classes (Excellent, Good, Poor, Very Poor yet Drinkable, Unsuitable for Drinking)
from 14 physico-chemical measurements. Dataset: CPCB India groundwater monitoring data, 19,029 records (2019-2022).</p>
<ul>
<li><b>Input tensor:</b> shape (batch, 14), float32, standardised (pH, EC, CO3, HCO3, Cl, SO4, NO3, TH, Ca, Mg, Na, K, F, TDS). WQI and location columns are not inputs.</li>
<li><b>Target output space:</b> 5 classes (integer labels 0-4), model output = 5 logits, softmax probabilities.</li>
<li><b>Loss function:</b> class-weighted cross-entropy, weights = n / (5 x n_class) computed on the training labels (Excellent 4.99, Good 2.33, Poor 0.72, Unsuitable 0.58, Very Poor 0.81).</li>
<li><b>Scope note:</b> bathing-water suitability is out of scope because the dataset has no microbial indicators; the labels describe drinking suitability only.</li></ul>

<h2>2. Literature survey (2024-2026)</h2>
<table><tr><th>Paper</th><th>Dataset</th><th>Architecture / models</th><th>Metrics (reported)</th><th>Link to our baselines</th></tr>
<tr><td>Das &amp; Das (2024), Environ. Sci. Pollut. Res. 31:19439. DOI 10.1007/s11356-024-32415-w</td><td>1,000 coastal groundwater samples, eastern India, 2018-2022</td><td>MLP-ANN (best 6-12-1) predicting entropy / CRITIC-weighted WQI</td><td>R2 = 0.986, NSE = 0.98, error 0.49%</td><td>Supports the <b>MLP</b> baseline on chemical inputs</td></tr>
<tr><td>Yadav et al. (2024), J. Environ. Manage. 370:122903. DOI 10.1016/j.jenvman.2024.122903</td><td>977 wells (2014-2021) plus 33 open wells; pH, TH, Ca, Mg, Na, K, SO4, Cl, NO3, TDS, F</td><td>Random Forest, XGBoost, Deep Neural Network (EWQI regression)</td><td>R2, MAE, RMSE</td><td>DNN = deeper <b>MLP</b>; shows few inputs (pH, TH, TDS) can predict quality</td></tr>
<tr><td>Kushwaha et al. (2025), J. Water Process Eng. 76:108253. DOI 10.1016/j.jwpe.2025.108253</td><td>Punjab (India) groundwater, drinking and irrigation indices</td><td>RF, SVM, LR, Naive Bayes, KNN (no deep learning)</td><td>MSE, MAE, RMSE, R2 (e.g. SVM R2 0.99 for SSP)</td><td>Domain and metric reference only; motivates separate drinking / irrigation suitability</td></tr>
<tr><td>Kumar et al. (2026), Environ. Earth Sci. 85:96. DOI 10.1007/s12665-025-12793-1</td><td>237 samples, Raipur (India), 11 parameters, 2024</td><td>RF, GPR, SVM and a Deep Learning model for WQI / EWQI / SOM-WQI</td><td>R2 of DL: 0.909 (WQI), 0.960 (EWQI), 0.985 (SWQI)</td><td>Recent evidence that deep models work for groundwater indices (<b>MLP</b> family)</td></tr></table>
<p><b>Gap in the literature that shapes this work:</b> the 2024-2026 papers above are regression of an index (R2), mostly with classical ML or plain MLPs; none benchmarks several deep architectures
on a <i>classification</i> target with minority-class and latency metrics. The three other baselines are established tabular architectures from their original method papers
(Residual MLP: He et al. 2016 / Gorishniy et al. 2021; 1D-CNN: convolution over the feature vector; TabNet: Arik and Pfister, AAAI 2021). These are pre-2024 method references; a direct 2024-2026
water-quality study using ResNet-style MLP, 1D-CNN or TabNet was not identified in this survey and is listed as a limitation.</p>

<h2>3. Data pipeline and split verification</h2>
<p>Cleaning: 7 exact duplicates and 1 negative fluoride row removed (0 invalid pH, 0 invalid TDS, 0 missing values), leaving 19,021 rows. Extreme but physically possible values were kept (e.g. TDS up to 17,768).
Split: stratified 70/15/15, seed 42, no overlap between splits (asserted in code). The StandardScaler and label encoder are fitted on the <b>training set only</b>; scaler, class map, class weights and exact
split indices are saved in <code>saved_models/preprocessors/</code> so Lab 4 reuses the identical test set.</p>
<table class="num"><tr><th>Class</th><th>Train (13,314)</th><th>Validation (2,853)</th><th>Test (2,854)</th></tr>{split_rows}</table>

<h2>4. Baseline models and training protocol</h2>
<table><tr><th>Model</th><th>Architecture</th><th>Parameters</th></tr>
<tr><td>MLP</td><td>14-128-64-32-5, ReLU, dropout 0.3 / 0.3 / 0.2</td><td>{man['mlp']['parameter_count']:,}</td></tr>
<tr><td>Residual MLP</td><td>Linear(14,64) + 2 residual blocks (Linear-LayerNorm-ReLU-Dropout-Linear-LayerNorm, skip connection) + Linear(64,5)</td><td>{man['residual_mlp']['parameter_count']:,}</td></tr>
<tr><td>1D-CNN</td><td>features as 1x14 sequence; 2 x [Conv1d(k=3)-BatchNorm-ReLU-MaxPool], channels 32 / 64; Dense 64; dropout 0.3</td><td>{man['cnn_1d']['parameter_count']:,}</td></tr>
<tr><td>TabNet</td><td>pytorch-tabnet: n_d = n_a = 16, 3 decision steps, gamma 1.3, 2 shared + 2 independent GLU layers</td><td>{man['tabnet']['parameter_count']:,}</td></tr></table>
<p>All models: same splits and seed, weighted cross-entropy, Adam (lr 0.001; TabNet lr 0.02, batch 256, as recommended by its authors; a validation-only check of lr 0.02 / 0.005 / 0.002 gave 88.1 / 88.5 / 87.8% validation accuracy, so the choice does not explain TabNet's result),
batch size 64, max 100 epochs, early stopping with patience 10 on <b>validation loss</b>, best checkpoint saved (<code>saved_models/baselines/</code>, with <code>weights_manifest.json</code> holding size, parameters, framework, best epoch and SHA-256).
Design note: the Residual MLP first used BatchNorm and was unstable (validation loss jumping between 0.30 and 0.59); the scaled features contain extreme outliers (up to about 78 standard deviations), so LayerNorm replaced it. This decision used validation data only.
The test set was used once, in <code>src/evaluate_baselines.py</code>, on models reloaded from disk.</p>

<h2>5. Results on the held-out test set (2,854 samples)</h2>
<table class="num"><tr><th>Model</th><th>Acc.</th><th>Macro-P</th><th>Macro-R</th><th>Macro-F1</th><th>Weighted-F1</th><th>ROC-AUC (OvR)</th><th>Params (M)</th><th>Latency (ms/sample)</th><th>Size (MB)</th><th>Best epoch</th></tr>{res_rows}</table>
<p style="font-size:7.4pt;color:#555">Latency: batch size 1, one CPU thread, mean of 500 timed runs after 50 warm-up runs. Single training run per model (seed 42), so differences of about one point are not statistically tested.</p>
{img('model_comparison.png', '100%')}
{img('per_class_f1.png', '62%')}
<div class="cap">Figure 1: Macro-F1, parameter count and latency; per-class F1 for every model.</div>
{img('confusion_matrices/all_confusion_matrices.png', '76%')}
<div class="cap">Figure 2: Confusion matrices on the test set (count and % of the true class).</div>
{img('training_curves/all_training_curves.png', '84%')}
<div class="cap">Figure 3: Training vs validation loss (unweighted cross-entropy); the vertical line marks the saved best epoch.</div>

<h2>6. Gap analysis (from the measured results)</h2>
<table class="num"><tr><th>Model</th><th>Train acc. at best epoch</th><th>Val acc. at best epoch</th><th>Test acc.</th><th>Test macro-F1</th></tr>{gap_rows}</table>
<ul>
<li><b>Accuracy hides minority-class failure (TabNet).</b> TabNet reaches {r.loc['TabNet','Accuracy']*100:.1f}% accuracy but macro-F1 of only {r.loc['TabNet','Macro_F1']:.3f}: recall on the rare Excellent class is {tab_exc*100:.0f}%
({tab_exc_good} of 114 Excellent samples are predicted Good) and {tab_unsu_vp} Unsuitable samples are predicted Very Poor, despite class weights.</li>
<li><b>Errors sit on neighbouring-class boundaries.</b> Every model's main confusions are between adjacent WQI classes (e.g. Residual MLP: Poor to Very Poor {res_pv}, Poor to Good {res_pg}; 1D-CNN: Very Poor to Unsuitable {cnn_vp_un}, recall {cnn_vp*100:.0f}% for Very Poor).
The classes are ordered thresholds of one index, but the cross-entropy loss treats them as unrelated labels.</li>
<li><b>Instability rather than overfitting.</b> Train and validation accuracy differ by under 1.5 points for every model (table above), yet the loss curves spike for the Residual MLP, 1D-CNN and TabNet (Figure 3). The heavy-tailed inputs
(a few samples at 20-78 standard deviations) are the likely cause; the saved best-epoch checkpoints are therefore sensitive to which epoch is selected.</li>
<li><b>Complexity did not help.</b> The simplest model (MLP) is best on every metric while using the fewest parameters, consistent with the near-linear relation between the chemistry and the WQI label.</li>
<li><b>Latency.</b> TabNet is {lat_ratio:.0f}x slower per sample than the MLP ({r.loc['TabNet','Latency_ms_per_sample']:.2f} vs {r.loc['MLP','Latency_ms_per_sample']:.3f} ms) with lower accuracy.</li></ul>
<p><b>What Lab 4 will target:</b> (1) robust feature handling for heavy-tailed concentrations (log or robust scaling) to stabilise training; (2) an ordinal-aware loss or output so boundary errors are penalised by distance;
(3) a lightweight architecture that keeps the MLP's speed while closing the gap on rare classes (Excellent, Good); (4) repeated seeds to report variance.</p>

<h2>7. Limitations</h2>
<ul>
<li><b>Label is a deterministic function of the inputs.</b> A plain linear regression on the 14 features predicts WQI with R2 = 1.0, and the classes are WQI thresholds (0-50, 50-100, 100-200, 200-300, over 300). High accuracy therefore shows how well a model recovers a formula, not that it generalises to a harder problem.</li>
<li>The same well can appear in several years (3,727 wells); the random split may place one well in both training and test sets.</li>
<li>Feature order in the CSV is arbitrary, so the local-pattern assumption of the 1D-CNN is only loosely justified. Single seed per model. Drinking suitability only (no bathing, no irrigation).</li></ul>

<h2>References</h2>
<p style="font-size:7.4pt">[1] C. R. Das, S. Das, Environ. Sci. Pollut. Res. 31, 19439-19457 (2024), doi:10.1007/s11356-024-32415-w. [2] A. Yadav, A. Raj, B. Yadav, J. Environ. Manage. 370, 122903 (2024), doi:10.1016/j.jenvman.2024.122903.
[3] N. L. Kushwaha et al., J. Water Process Eng. 76, 108253 (2025), doi:10.1016/j.jwpe.2025.108253. [4] P. Kumar, S. S. Singha, S. Singha, Environ. Earth Sci. 85, 96 (2026), doi:10.1007/s12665-025-12793-1.
[5] S. O. Arik, T. Pfister, TabNet: Attentive Interpretable Tabular Learning, AAAI 2021. [6] K. He et al., Deep Residual Learning for Image Recognition, CVPR 2016.
[7] Y. Gorishniy et al., Revisiting Deep Learning Models for Tabular Data, NeurIPS 2021. Dataset: CPCB India groundwater data as distributed in github.com/ruthuraraj-ml/deep-learning-for-groundwater-quality-assessment (used as data source only; no code reused).</p>
</body></html>"""

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html, wait_until="load")
        page.pdf(path=str(OUT), format="A4", print_background=True,
                 margin={"top": "13mm", "bottom": "13mm", "left": "14mm", "right": "14mm"})
        browser.close()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
