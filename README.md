# Interpretability versus Accuracy in Neuro-Fuzzy Diabetes Prediction

NEFCLASS, ANFIS and a multilayer perceptron (MLP) compared on the Pima Indians Diabetes data, with logistic regression and a decision tree as baselines.

Course project for BIL577 Fuzzy Neural Networks, Eskişehir Technical University (Emirhan Hasırcı).

## Main result

Held-out test results, mean ± std over five stratified 80/20 splits (seeds 42-46). Precision, Recall and F1 are reported for the positive class "diabetes" (binary averaging).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| NEFCLASS (2 rules) | 0.740 ± 0.026 | 0.605 ± 0.027 | 0.744 ± 0.051 | 0.667 ± 0.037 | 0.810 ± 0.029 |
| ANFIS | 0.760 ± 0.025 | 0.622 ± 0.027 | 0.804 ± 0.066 | 0.700 ± 0.036 | 0.830 ± 0.035 |
| MLP | 0.756 ± 0.035 | 0.629 ± 0.048 | 0.752 ± 0.017 | 0.684 ± 0.034 | 0.829 ± 0.030 |
| Logistic regression | 0.758 ± 0.036 | 0.641 ± 0.048 | 0.711 ± 0.053 | 0.674 ± 0.046 | 0.844 ± 0.025 |
| Decision tree | 0.753 ± 0.024 | 0.622 ± 0.018 | 0.752 ± 0.110 | 0.678 ± 0.053 | 0.803 ± 0.024 |

None of the F1 differences to NEFCLASS is statistically significant (paired t-test over the five splits, p ≥ 0.15). NEFCLASS reaches this with two readable rules, for example:

```
R1: IF Pregnancies is small AND Glucose is small THEN no diabetes
R2: IF Glucose is large AND BMI is large THEN diabetes
```

## Repository structure

```
Source_Code/
  data.py               data loading, zero-as-missing recoding, splits, preprocessing
  nefclass.py           NEFCLASS implementation (NumPy): rule learning, fuzzy set learning, pruning
  neural_models.py      ANFIS (first-order Takagi-Sugeno) and MLP in PyTorch, shared training loop
  run_experiments.py    main experiment: CV tuning on the training part, held-out test evaluation
  ablation_nefclass.py  ablation of class weighting and partition type for NEFCLASS
  statistical_tests.py  paired t-tests of every model against NEFCLASS
  make_figures.py       all figures of the report
  data/diabetes.csv     Pima Indians Diabetes data (768 x 9)
Experimental_Results/   all outputs of the scripts above (CSV, JSON, trained models, figures)
report/Project_Report.pdf   project report (IEEE conference format)
requirements.txt
```

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/EmirhanHasirci11/neuro-fuzzy-pima-diabetes.git
cd neuro-fuzzy-pima-diabetes
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The results were produced with Python 3.13, numpy 2.5, pandas 3.0, scikit-learn 1.9, scipy 1.18, matplotlib 3.11, torch 2.15 (CPU) and joblib 1.6. A CPU is enough; no GPU is used.

## Reproducing the results

Run the scripts from inside `Source_Code/`, in this order:

```bash
cd Source_Code
python3 run_experiments.py | tee ../Experimental_Results/run_log.txt   # about 3 min
python3 ablation_nefclass.py                                           # about 1 min
python3 statistical_tests.py                                           # a few seconds
python3 make_figures.py                                                # under a minute
```

All random seeds are fixed, so a rerun reproduces the numbers in `Experimental_Results/` and in the report exactly (verified with a clean rerun on CPU).

| Script | Main outputs in `Experimental_Results/` |
|---|---|
| `run_experiments.py` | `summary_mean_std.csv`, `test_metrics_per_seed.csv`, `test_predictions.csv`, `cv_scores.csv`, `best_params.json`, `curves/`, `models/` (NEFCLASS rule bases as text) |
| `ablation_nefclass.py` | `ablation_nefclass.csv`, `ablation_nefclass_summary.csv` |
| `statistical_tests.py` | `paired_ttests.csv` |
| `make_figures.py` | `figures/*.png`, `model_complexity.csv` |

## Experimental protocol

- **Data.** 768 patients, 8 clinical features, 268 positive (34.9 %). Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are physiologically impossible and are treated as missing values.
- **Splits.** Five stratified 80/20 train/test splits (seeds 42, 43, 44, 45, 46). The test part of a split is used once, for the final evaluation only.
- **Tuning.** Hyperparameters are chosen by 5-fold stratified cross-validation on the training part only, using the F1-score of the positive class. Search grids are in `GRIDS` in `run_experiments.py`.
- **Preprocessing.** Median imputation and standardisation are fitted on the training part only. NEFCLASS works on the raw values and handles missing values itself (a missing input does not constrain a rule).
- **Early stopping.** ANFIS and the MLP hold back 15 % of the training part for early stopping (patience 60 epochs).
- **Reporting.** Accuracy, precision, recall, F1 (binary, positive class), macro-F1, specificity and ROC-AUC, as mean ± standard deviation over the five splits.

## Models

- **NEFCLASS.** A three-layer fuzzy perceptron with min-max inference and shared triangular fuzzy sets. It learns rules with a modified Wang-Mendel procedure, tunes the fuzzy sets with a heuristic, and prunes the rule base. Two adaptations are tuned as hyperparameters: class weighting, and quantile-based initial partitions.
- **ANFIS.** A first-order Takagi-Sugeno system with Gaussian membership functions. Rule centres are initialised by k-means, and the whole model is trained end to end with Adam and binary cross-entropy.
- **MLP.** One hidden ReLU layer, trained with the same loop and early stopping as ANFIS.
- **Baselines.** L2-regularised logistic regression and a CART decision tree (scikit-learn).

## Data source

Pima Indians Diabetes Database, National Institute of Diabetes and Digestive and Kidney Diseases. See J. W. Smith et al., "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus," *Proc. Annu. Symp. Comput. Appl. Med. Care*, 1988.
