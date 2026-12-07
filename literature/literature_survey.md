# Literature survey (2024-2026)

| # | Paper | Dataset | Architecture / models | Reported metrics | Relevance to our baselines |
|---|---|---|---|---|---|
| 1 | Das & Das (2024), Environ. Sci. Pollut. Res. 31:19439-19457, doi:10.1007/s11356-024-32415-w | 1,000 coastal groundwater samples, eastern India, 2018-2022 | MLP-ANN (best 6-12-1) for entropy / CRITIC-weighted WQI | R2 = 0.986, NSE = 0.98, error 0.49% | MLP baseline |
| 2 | Yadav et al. (2024), J. Environ. Manage. 370:122903, doi:10.1016/j.jenvman.2024.122903 | 977 wells (2014-2021) + 33 open wells; pH, TH, Ca, Mg, Na, K, SO4, Cl, NO3, TDS, F | RF, XGBoost, Deep Neural Network (EWQI) | R2, MAE, RMSE | DNN = deeper MLP; few inputs (pH, TH, TDS) can predict quality |
| 3 | Kushwaha et al. (2025), J. Water Process Eng. 76:108253, doi:10.1016/j.jwpe.2025.108253 | Punjab, India groundwater (drinking + irrigation indices) | RF, SVM, LR, Naive Bayes, KNN (no deep learning) | MSE, MAE, RMSE, R2 | Domain and metric reference only |
| 4 | Kumar et al. (2026), Environ. Earth Sci. 85:96, doi:10.1007/s12665-025-12793-1 | 237 samples, Raipur, India, 11 parameters, 2024 | RF, GPR, SVM, Deep Learning for WQI / EWQI / SOM-WQI | DL R2 = 0.909 / 0.960 / 0.985 | Deep models work for groundwater indices (MLP family) |

Facts above were checked against the abstracts of the four papers. Papers 3 and 4 are not classification studies and only
paper 1, 2 and 4 involve neural networks.

## Honest gap in this survey
No 2024-2026 water-quality paper using a ResNet-style MLP, a 1D-CNN or TabNet was identified, so those three baselines are
justified by their original method papers (He et al. 2016; Gorishniy et al. 2021; Arik and Pfister, AAAI 2021), which pre-date 2024.
**TODO before final submission, if time allows:** find 2-3 peer-reviewed 2024-2026 papers (Springer, Elsevier, MDPI, IEEE) that apply
CNN, residual or TabNet-style models to water quality or comparable tabular environmental data, verify them by DOI, and add them here.
