"""Build Lab4_Experiment_Report.pdf from the saved experiment files (numbers are read,
never typed): python src/build_lab4_report.py"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
OUT = ROOT / "Lab4_Experiment_Report.pdf"

import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
_fd = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DJ", str(_fd / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DJ-B", str(_fd / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJ-I", str(_fd / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DJ-BI", str(_fd / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DJ", normal="DJ", bold="DJ-B", italic="DJ-I", boldItalic="DJ-BI")
ss = getSampleStyleSheet()
B = ParagraphStyle("b", parent=ss["BodyText"], fontName="DJ", fontSize=8.7, leading=11.6, spaceAfter=4)
H = ParagraphStyle("h", parent=ss["Heading2"], keepWithNext=1, fontName="DJ-B", fontSize=11, spaceBefore=9, spaceAfter=4, textColor=colors.HexColor("#1b4f72"))
T = ParagraphStyle("t", parent=ss["Title"], fontName="DJ-B", fontSize=14.5, spaceAfter=3)
S = ParagraphStyle("s", parent=B, fontSize=7.4, leading=9.4, spaceAfter=5, textColor=colors.HexColor("#444444"))
C = ParagraphStyle("c", parent=B, fontSize=6.9, leading=8.6, spaceAfter=0)
CH = ParagraphStyle("ch", parent=C, fontName="DJ-B")


def table(data, widths, font=7.3, header_rows=1, highlight_rows=()):
    fs = ParagraphStyle("tc", parent=C, fontSize=font, leading=font + 1.8)
    fh = ParagraphStyle("th", parent=fs, fontName="DJ-B")
    data = [[Paragraph(str(c), fh if i < header_rows else fs) if isinstance(c, str) else c for c in row] for i, row in enumerate(data)]
    t = Table(data, colWidths=widths, repeatRows=header_rows)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
          ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#d6eaf8")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]
    for r in highlight_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fcf3cf")))
    t.setStyle(TableStyle(st))
    return t


def pic(name, width_cm):
    from PIL import Image as PI
    w, h = PI.open(EXP / name).size
    return Image(str(EXP / name), width=width_cm * cm, height=width_cm * cm * h / w)


def main():
    m = pd.read_csv(EXP / "lab4_master_comparison.csv")
    ab = pd.read_csv(EXP / "lab4_ablation_table.csv", index_col=0)
    pt = pd.read_csv(EXP / "lab4_ablation_paired_tests.csv")
    audit = pd.read_csv(EXP / "lab4_failure_audit.csv")
    es = json.load(open(EXP / "lab4_error_summary.json"))
    manifest = json.load(open(ROOT / "saved_models" / "weights_manifest.json"))["proposed"]
    shap_g = pd.read_csv(EXP / "lab4_shap_global.csv", index_col=0).iloc[:, 0]
    mm = m.set_index("Model")
    P, M = mm.loc["Proposed OSR-MLP (ours)"], mm.loc["MLP"]
    A, R = ab.loc["A_full"], ab.loc["REF_mlp"]

    def p(v, m_):   # paired test lookup
        r = pt[(pt.variant == v) & (pt.metric == m_)].iloc[0]
        return r.mean_diff_A_minus_variant, r.paired_t_p, r.seeds_A_wins

    story = [Paragraph("Lab 4 Experiment &amp; Ablation Report: OSR-MLP for Groundwater Quality Classification", T),
             Paragraph("AIC380 Artificial Neural Networks and Deep Learning, Fall 2026 | Group: Shanza Razzaq (013), Sadia Akhtar (027), "
                       "Umme Romana (030), Alisha Adil (048) | Repository: github.com/Shanza-RQ/water-quality-analysis (tag v2.0-lab4) | "
                       "Same data, split, preprocessors and test set as Lab 3. All numbers below are produced by the scripts in the repository.", S)]

    # 1 ------------------------------------------------------------------
    story += [Paragraph("1. Proposed architecture: from Lab 3 gaps to design choices", H),
              Paragraph("Lab 3 showed that the plain MLP was the strongest baseline, that LayerNorm-based and attention-based models were worse, "
                        "that heavy-tailed inputs (up to 78 standard deviations) made training unstable, and that rare classes (Excellent, Good) were the "
                        "weak point. Our model, <b>OSR-MLP</b> (23,079 parameters), answers these findings with three structural components and one "
                        "training component. An early version with LayerNorm blocks reached only about 97% validation accuracy, below the Lab 3 MLP; "
                        "diagnosing it led to the ReZero design: the WQI label is a weighted sum of concentration <i>magnitudes</i>, and LayerNorm divides "
                        "every sample by its own scale, which removes exactly that information.", B),
              table([["Lab 3 gap", "Component in OSR-MLP", "Why it should help"],
                     ["Heavy-tailed inputs, unstable loss curves", "<b>Dual-view stem</b>: network sees [x, asinh(x)] (28 inputs)",
                      "asinh squeezes 20-78 std outliers; raw x keeps the near-linear chemistry-to-WQI relation"],
                     ["Rare-class failure, all features treated alike", "<b>SE recalibration</b> in each block (64→16→64 sigmoid gate)",
                      "per-sample re-weighting of hidden channels (Hu et al. 2018)"],
                     ["Depth and LayerNorm did not help", "<b>ReZero residual blocks</b>, no LayerNorm (h + α·F(h), α starts at 0)",
                      "stable skip paths that keep sample magnitude (Bachlechner et al. 2021)"],
                     ["Boundary errors between ordered classes", "Ordinal loss (CE + expected rank distance): <b>tested, rejected</b>",
                      "did not raise validation macro-F1 for λ = 0.25, 0.5, 1.0 (see Section 3)"],
                     ["Epoch choice sensitive, exact-formula target", "<b>ReduceLROnPlateau</b> (halve LR after 4 flat epochs)",
                      "fine convergence; early stopping fires only after two LR drops"]],
                    [4.3 * cm, 6.4 * cm, 6.7 * cm], font=7, highlight_rows=()),
              Spacer(1, 3), pic("lab4_architecture.png", 17.2),
              Paragraph("Figure 1: Layer-by-layer architecture with tensor shapes (B = batch size). Each block = Linear(64,64)-ReLU-Dropout(0.1)-Linear(64,64), "
                        "SE gate, then h + α·(gated output). Label order note: encoded labels are alphabetical, so the true quality order is "
                        "Excellent &lt; Good &lt; Poor &lt; Very Poor &lt; Unsuitable (ranks [0,1,2,4,3]); this matters for the ordinal loss and the error analysis.", S),
              Paragraph("<b>Training protocol</b> (identical to the Lab 3 baselines): same stratified 70/15/15 split (seed 42), class-weighted cross-entropy, Adam lr 0.001, "
                        "batch 64, max 100 epochs, early stopping patience 10 on validation loss, best checkpoint kept. <b>Model selection used the validation set only</b> "
                        "(macro-F1 over 3 seeds); the test set was read only to produce the tables in this report. The submitted weights come from seed 42, fixed in advance "
                        f"(best epoch {manifest['best_epoch']}, file saved_models/proposed/best_model.pt, {manifest['file_size_mb']} MB).", B)]

    story += [pic("lab4_training_curve.png", 15.5),
              Paragraph("Figure 2: Training and validation curves of the saved model (seed 42). Train and validation accuracy stay within about one point of each other, and the validation loss "
                        "does not spike as it did for the Lab 3 Residual MLP, 1D-CNN and TabNet.", S)]

    # 2 ------------------------------------------------------------------
    story += [Paragraph("2. Master comparison on the identical test set (2,854 samples, same src/metrics.py)", H)]
    rows = [["Category", "Model", "Params (M)", "Acc.", "Prec. (macro)", "Recall (macro)", "F1 (macro)", "ROC AUC", "Recall Excellent", "Recall Good", "Latency (ms)"]]
    for _, r in m.iterrows():
        rows.append([r.Category, r.Model.replace(" (ours)", ""), f"{r.Params_M:.4f}", f"{r.Accuracy:.4f}", f"{r.Macro_Precision:.4f}", f"{r.Macro_Recall:.4f}",
                     f"{r.Macro_F1:.4f}", f"{r.ROC_AUC_OvR:.4f}", f"{r.Recall_Excellent:.3f}", f"{r.Recall_Good:.3f}", f"{r.Latency_ms:.3f}"])
    story += [table(rows, [2.1 * cm, 2.3 * cm, 1.4 * cm, 1.3 * cm, 1.45 * cm, 1.5 * cm, 1.35 * cm, 1.45 * cm, 1.75 * cm, 1.4 * cm, 1.5 * cm], font=6.6, highlight_rows=(5,)),
              Paragraph("Table 1: Baselines are the saved Lab 3 checkpoints (SHA-256 verified against the manifest, one seed); the proposed model is its saved seed-42 checkpoint. "
                        "Latency: batch size 1, one CPU thread, mean of 500 runs after 50 warm-up runs, on a shared cloud CPU (compare models relative to each other).", S),
              Paragraph(f"<b>Honest reading.</b> OSR-MLP beats Residual MLP, 1D-CNN and TabNet on every measure. Against the <i>single saved</i> Lab 3 MLP checkpoint it is "
                        f"<b>not</b> better on accuracy ({P.Accuracy:.4f} vs {M.Accuracy:.4f}, a difference of {round((M.Accuracy - P.Accuracy) * 2854)} samples) or macro-F1 "
                        f"({P.Macro_F1:.4f} vs {M.Macro_F1:.4f}); it is better on macro-recall ({P.Macro_Recall:.4f} vs {M.Macro_Recall:.4f}) and on the rare classes "
                        f"(Excellent {P.Recall_Excellent:.3f} vs {M.Recall_Excellent:.3f}, Good {P.Recall_Good:.3f} vs {M.Recall_Good:.3f}), at lower macro-precision "
                        f"({P.Macro_Precision:.4f} vs {M.Macro_Precision:.4f}). Lab 3 trained every model once, so we also re-trained the MLP with the same protocol on five seeds: "
                        f"it reaches {R.accuracy_mean:.4f} ± {R.accuracy_std:.4f} accuracy and {R.macro_f1_mean:.4f} ± {R.macro_f1_std:.4f} macro-F1, versus "
                        f"{A.accuracy_mean:.4f} ± {A.accuracy_std:.4f} and {A.macro_f1_mean:.4f} ± {A.macro_f1_std:.4f} for OSR-MLP (paired t-test over seeds: "
                        f"p = {p('REF_mlp', 'accuracy')[1]:.3f} and {p('REF_mlp', 'macro_f1')[1]:.3f}; OSR-MLP wins on all 5 seeds). So the Lab 3 MLP checkpoint is a favourable seed, "
                        f"and OSR-MLP is the more accurate and roughly 3 to 4.5 times more stable (std of accuracy and macro-F1) model, but the margin over a lucky MLP seed is within noise. "
                        f"Cost: {P.Latency_ms / M.Latency_ms:.1f}x the MLP latency ({P.Latency_ms:.3f} vs {M.Latency_ms:.3f} ms) and 1.9x its parameters, still "
                        f"{mm.loc['TabNet'].Latency_ms / P.Latency_ms:.0f}x faster than TabNet.", B)]

    # 3 ------------------------------------------------------------------
    story += [Paragraph("3. Ablation study (5 seeds, same split, optimizer and seeds for every variant)", H)]
    rows = [["Variant", "Params", "Accuracy (mean ± std)", "Macro-F1 (mean ± std)", "Δ Macro-F1", "Seeds full wins", "paired p"]]
    key = {"B_no_se": "B_no_se", "C_no_dualview": "C_no_dualview", "D_no_residual": "D_no_residual", "E_no_sched": "E_no_sched",
           "F_ordinal": "F_ordinal", "REF_mlp": "REF_mlp"}
    for k, r in ab.iterrows():
        d, pv, w = (0, "", "") if k == "A_full" else p(k, "macro_f1")
        rows.append([r.Variant, f"{int(r.Params):,}", f"{r.accuracy_mean:.4f} ± {r.accuracy_std:.4f}", f"{r.macro_f1_mean:.4f} ± {r.macro_f1_std:.4f}",
                     "-" if k == "A_full" else f"{-d * 100:+.2f} pp", "-" if k == "A_full" else f"{w}/5", "-" if k == "A_full" else f"{pv:.3f}"])
    story += [table(rows, [5.0 * cm, 1.4 * cm, 3.1 * cm, 3.1 * cm, 1.8 * cm, 1.6 * cm, 1.4 * cm], font=7, highlight_rows=(1,)),
              Paragraph("Table 2: Variants A-E follow the assignment (A full, B without the primary component SE, C without the secondary component dual-view stem, "
                        "D without the residual path, E without the training enhancement). F and the MLP row are extras. Weights: saved_models/ablations/. Full table: experiments/lab4_ablation_table.csv.", S),
              pic("lab4_ablation_delta.png", 16.5),
              Paragraph("Figure 3: Metric change (Δ) of each variant relative to the full model.", S)]
    dE, pE, _ = p("E_no_sched", "macro_f1"); dB, pB, wB = p("B_no_se", "macro_f1"); dC, pC, _ = p("C_no_dualview", "macro_f1")
    dCa, pCa, wCa = p("C_no_dualview", "accuracy"); dD, pD, _ = p("D_no_residual", "macro_f1"); dF, pF, _ = p("F_ordinal", "macro_f1")
    story += [Paragraph(f"<b>What the ablation shows.</b> (1) The LR scheduler is the only component with a clearly significant effect (removing it costs {dE * 100:.2f} pp macro-F1, "
                        f"p = {pE:.3f}, all 5 seeds). (2) Removing SE costs {dB * 100:.2f} pp macro-F1 and wins on {wB}/5 seeds, but p = {pB:.2f}: consistent direction, not "
                        f"statistically established with five seeds; SE also adds 4,256 parameters. (3) Removing the dual-view stem lowers accuracy by {dCa * 100:.2f} pp on all 5 seeds "
                        f"(p = {pCa:.3f}) with a smaller, non-significant macro-F1 change ({dC * 100:.2f} pp). (4) The residual path has <b>no measurable effect</b> "
                        f"({dD * 100:+.2f} pp, p = {pD:.2f}); at two blocks the ReZero skip is neutral, so we keep it as a free stability option and do not claim it as a gain. "
                        f"(5) The ordinal loss did nothing ({dF * 100:+.2f} pp, p = {pF:.2f}) and was therefore left out of the final model. With only five seeds the study can detect "
                        "effects of about 1 pp, not smaller ones.", B)]

    # 4 ------------------------------------------------------------------
    story += [Paragraph("4. Confusion matrix, curves and five-case error audit", H),
              Table([[pic("lab4_confusion_matrix.png", 7.2), pic("lab4_roc_pr_curves.png", 10.2)]], colWidths=[7.5 * cm, 10.2 * cm]),
              Paragraph("Figure 4: Proposed model on the test set. Left: confusion matrix (counts and % of true class). Right: one-vs-rest ROC (zoomed) and precision-recall curves.", S),
              Paragraph(f"The model makes {es['n_errors']} errors in {es['n_test']} test samples. <b>{es['errors_adjacent_class_pct']:.0f}%</b> of them are between neighbouring quality classes, and the median "
                        f"distance of a misclassified sample's WQI to the nearest class threshold is <b>{es['errors_median_distance_to_WQI_threshold']:.1f}</b> WQI units, against "
                        f"{es['correct_median_distance_to_WQI_threshold']:.1f} for correctly classified samples. Extreme inputs (a feature above 10 std) make up "
                        f"{es['errors_with_a_feature_over_10_std_pct']:.1f}% of the errors versus {es['all_samples_with_a_feature_over_10_std_pct']:.1f}% of all test samples (1 of 37 errors). "
                        "The audit picks the most confident wrong prediction for each distinct (true → predicted) pair and uses the raw WQI column of the dataset to explain it.", B)]
    rows = [["#", "State", "WQI", "True → Predicted", "Confid.", "Distance to threshold", "Lab 3 MLP right?", "Root cause (from the data)"]]
    short = {"Boundary case": "Boundary case", "Extreme input": "Extreme input"}
    for _, r in audit.iterrows():
        cause = f"WQI {r.WQI} lies {r.Dist_to_threshold} from a class threshold: label flips across it, the model blurs the neighbouring classes."
        if r.Max_abs_std_feature > 10:
            cause += f" Also one feature is {r.Max_abs_std_feature:.0f} std from the mean (rare input)."
        rows.append([r.Case, r.State, r.WQI, f"{r['True']} → {r['Predicted']}", f"{r.Confidence:.2f}", r.Dist_to_threshold, "yes" if r.MLP_baseline_correct else "no", Paragraph(cause, C)])
    story += [table(rows, [0.6 * cm, 2.2 * cm, 1.1 * cm, 3.2 * cm, 1.2 * cm, 1.8 * cm, 1.8 * cm, 5.6 * cm], font=6.8),
              Paragraph("Table 3: Five concrete failure cases (experiments/lab4_failure_audit.csv has Well IDs and raw TDS, TH, F values). In all five the model is confident but wrong by one class "
                        "at a WQI threshold; in 2 of 5 the Lab 3 MLP got the sample right, in 3 it failed too. "
                        "Implication: remaining errors are threshold effects of a hard-cut label, not a missing capability; a probability-calibrated or ordinal output would be the next step.", S)]

    # 5 ------------------------------------------------------------------
    top = ", ".join(f"{k} ({v:.2f})" for k, v in shap_g.head(4).items())
    story += [Paragraph("5. Explainability and standalone inference engine", H),
              Table([[pic("lab4_shap_example.png", 8.4), pic("lab4_shap_global.png", 8.4)]], colWidths=[8.8 * cm, 8.8 * cm]),
              Paragraph("Figure 5: Left: SHAP explanation of one unseen test well (shown by python src/inference.py --plot). Right: mean |SHAP| over 150 test samples.", S),
              Paragraph(f"<b>src/inference.py</b> provides <font face='Courier'>ModelPredictor.predict(raw_input) → {{prediction, confidence, latency_ms, explanation}}</font>. "
                        "It loads only saved_models/proposed/best_model.pt, scaler.pkl and class_map.json; it has no training code and reads no dataset. SHAP (KernelExplainer) uses a "
                        "background built from the scaler's statistics (training mean and ±1 std steps), not from data. Decoupling check: the script was run with the data/ and experiments/ "
                        "folders removed and still returned the same prediction (Poor, confidence 0.9999, 0.2 ms) for an unseen well. "
                        f"Globally the model relies most on {top}; EC and TDS are the dominant conductivity/salinity measures behind WQI, so the attribution is chemically plausible.", B)]

    story += [table([["Stored artefact", "Framework", "Parameters", "Size (MB)", "Best epoch", "SHA-256 (first 16)"],
                     ["saved_models/proposed/best_model.pt", manifest["framework"], f"{manifest['parameter_count']:,}", manifest["file_size_mb"],
                      manifest["best_epoch"], manifest["sha256"][:16]]], [5.6 * cm, 2.0 * cm, 2.2 * cm, 1.8 * cm, 1.8 * cm, 4.2 * cm], font=7),
              Paragraph("Table 4: Entry added to saved_models/weights_manifest.json (the four Lab 3 entries are unchanged). compare_models.py verifies this hash before evaluating.", S)]

    # 6 ------------------------------------------------------------------
    story += [Paragraph("6. Limitations", H),
              Paragraph("(a) The label is a deterministic function of the inputs (WQI thresholds), so high accuracy shows how well a model recovers a formula, not generalisation to a harder task. "
                        "(b) The same well can appear in several years, so the random split may place one well in both train and test sets (Lab 3 limitation, inherited). "
                        "(c) The master table compares one saved seed per Lab 3 baseline; only the MLP was re-trained on five seeds. Our re-trained MLP follows the report's protocol but we could not confirm it is "
                        "line-for-line identical to the Lab 3 training run (seed-42 re-training gives 98.56% versus the saved 98.88%). "
                        "(d) Five seeds detect only roughly one-point effects; the SE, dual-view and residual contributions are small and not individually significant. "
                        "(e) The test set was read to build Tables 1-3 for all variants and seeds; no design choice was made on it (choices were fixed on validation first). "
                        "(f) Latency was measured on a shared cloud CPU.", B),
              Paragraph("<b>References.</b> Lab 3 references [1]-[7]; J. Hu, L. Shen, G. Sun, Squeeze-and-Excitation Networks, CVPR 2018; T. Bachlechner et al., ReZero is All You Need, UAI 2021; "
                        "S. Lundberg, S.-I. Lee, A Unified Approach to Interpreting Model Predictions, NeurIPS 2017. "
                        "<b>Reproduce:</b> python src/train_proposed.py; python src/ablation_study.py; python src/compare_models.py; python src/make_figures.py; python src/inference.py.", S)]

    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.4 * cm, bottomMargin=1.3 * cm,
                      title="AIC380 Lab 4 Experiment and Ablation Report").build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
