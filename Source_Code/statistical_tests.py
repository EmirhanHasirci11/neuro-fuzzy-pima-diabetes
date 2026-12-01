"""Paired t-tests of the held-out test scores across the 5 splits (every model vs NEFCLASS).

Run after run_experiments.py:  python3 statistical_tests.py
Output: ../Experimental_Results/paired_ttests.csv
"""
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_rel

OUT = Path(__file__).resolve().parent.parent / "Experimental_Results"
t = pd.read_csv(OUT / "test_metrics_per_seed.csv")
ref = "NEFCLASS"
rows = []
for metric in ["f1", "accuracy", "recall", "roc_auc"]:
    a = t[t.model == ref].sort_values("seed")[metric].to_numpy()
    for m in ["ANFIS", "MLP", "LogisticRegression", "DecisionTree"]:
        b = t[t.model == m].sort_values("seed")[metric].to_numpy()
        res = ttest_rel(b, a)
        rows.append(dict(metric=metric, model=m, reference=ref, mean_difference=round(float((b - a).mean()), 4),
                         t_statistic=round(float(res.statistic), 3), p_value=round(float(res.pvalue), 3)))
df = pd.DataFrame(rows)
df.to_csv(OUT / "paired_ttests.csv", index=False)
print(df.to_string(index=False))
