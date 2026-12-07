# Gap Analysis — Lab 3 Baselines (AIC380)

All numbers below are from the held-out test set (2,854 samples) and the saved best-epoch
checkpoints, as reported in the Lab 3 Technical Report (Sections 5–6). Regenerate
`experiments/lab3_baselines_table.csv` with `python src/evaluate_baselines.py` and re-check
these numbers if any model is retrained.

## Summary table

| Model | Train acc. (best epoch) | Val acc. (best epoch) | Test acc. | Test macro-F1 | Latency (ms/sample) |
|---|---|---|---|---|---|
| MLP | 0.9911 | 0.9874 | 0.9888 | 0.9848 | 0.031 |
| Residual MLP | 0.9766 | 0.9744 | 0.9685 | 0.9559 | 0.066 |
| 1D-CNN | 0.9381 | 0.9348 | 0.9299 | 0.9165 | 0.063 |
| TabNet | 0.8829 | 0.8808 | 0.8872 | 0.7964 | 0.829 |

## Failure modes found

### 1. Accuracy hides minority-class failure (TabNet)
TabNet reaches 88.7% accuracy but only 0.796 macro-F1. Recall on the rare *Excellent* class is
35%: 74 of 114 Excellent samples are predicted *Good*. 117 *Unsuitable* samples are predicted
*Very Poor*, even with class-weighted loss.
**Why it matters:** this is why accuracy-only reporting is not allowed.
**Lab 4 target:** a lightweight model that keeps the MLP's speed while closing the gap on
rare classes (Excellent, Good).

### 2. Errors sit on neighbouring-class boundaries
Every model's main confusions are between adjacent WQI classes (Residual MLP: Poor→Very Poor 36,
Poor→Good 20; 1D-CNN: Very Poor→Unsuitable 84, Very Poor recall 86%). The classes are ordered
thresholds of one index, but cross-entropy treats them as unrelated labels.
**Lab 4 target:** an ordinal-aware loss or output head so boundary errors are penalised by
distance.

### 3. Instability, not overfitting
Train and validation accuracy differ by less than 1.5 points for every model, so classic overfitting
is not the problem. However, validation-loss curves spike for Residual MLP, 1D-CNN and TabNet
(Figure 3). The heavy-tailed inputs (a few samples at 20–78 standard deviations after
standardisation) are the likely cause, which makes the saved best-epoch checkpoint sensitive to
which epoch is selected.
**Lab 4 target:** robust feature handling for heavy-tailed concentrations (log or robust scaling).

### 4. Complexity did not help
The simplest model (MLP, 12,421 parameters) is best on every metric. This fits the near-linear
relation between the chemistry and the WQI label.
**Lab 4 target:** do not add depth for its own sake; justify each added component with an ablation.

### 5. Latency
TabNet is about 27× slower per sample than the MLP (0.83 vs 0.031 ms) while being less accurate.
**Lab 4 target:** keep inference close to MLP latency.

### 6. Statistical confidence
Each model was trained once (seed 42), so differences of about one point are not statistically
tested.
**Lab 4 target:** repeated seeds and reported variance.

## What Lab 4 will target (from the report)
1. Robust feature handling for heavy-tailed concentrations (log or robust scaling).
2. An ordinal-aware loss or output so boundary errors are penalised by distance.
3. A lightweight architecture that keeps the MLP's speed while improving rare-class
   (Excellent, Good) performance.
4. Repeated seeds to report variance.

## Dataset limitations (acknowledged)
- **Label is a deterministic function of the inputs.** A plain linear regression on the 14
  features predicts WQI with R² = 1.0, and the classes are WQI thresholds (0–50, 50–100,
  100–200, 200–300, over 300). High accuracy shows how well a model recovers a formula, not how
  well it generalises to a harder problem.
- The same well can appear in several years (3,727 wells), so the random split may place one well
  in both train and test sets.
- Feature order in the CSV is arbitrary, so the local-pattern assumption of the 1D-CNN is only
  loosely justified.
- Single seed per model. Drinking suitability only (no bathing, no irrigation).

---

## Viva quick notes (Roman Urdu)

- **Q: Accuracy akeli kyun kaafi nahi?**
  A: TabNet ki accuracy 88.7% hai lekin macro-F1 sirf 0.796. Excellent class ka recall 35% hai,
  yani rare class ko model miss kar raha hai. Accuracy majority classes ki wajah se acchi dikhti hai.
- **Q: Macro vs weighted F1?**
  A: Macro har class ko barabar weight deta hai, is liye minority class ki kharabi pakad leta hai.
  Weighted samples ki tadaad ke hisab se average karta hai, is liye majority class hawi rehti hai.
- **Q: Overfitting kyun nahi kaha?**
  A: Train aur val accuracy ka farq 1.5 point se kam hai. Masla instability ka hai: loss curves
  spike karte hain, shayad heavy-tailed outliers ki wajah se.
- **Q: Sab se simple model sab se acha kyun?**
  A: Label WQI formula se banta hai jo inputs ka (lagbhag) linear function hai. Simple MLP isay
  asani se seekh leta hai; complex architecture ka koi faida nahi.
- **Q: Test set kab use hua?**
  A: Sirf ek baar, `evaluate_baselines.py` mein, disk se reload kiye hue models par. Model
  selection validation set par hui.
