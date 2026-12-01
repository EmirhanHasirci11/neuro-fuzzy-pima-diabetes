"""Ablation of the two NEFCLASS adaptations (class weighting, quantile partition).

For every combination of partition in {range, quantile} and class_weight in {None, balanced},
n_sets and max_rules are chosen by the 5-fold CV scores already stored in cv_scores.csv
(training part only), the model is refitted on the training part and evaluated once on the
held-out test part. Same 5 seeds as the main experiment.
Run after run_experiments.py:  python3 ablation_nefclass.py
Output: ../Experimental_Results/ablation_nefclass.csv and ablation_nefclass_summary.csv
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data
from run_experiments import fit_predict, metrics, OUT

cv = pd.read_csv(OUT / "cv_scores.csv")
cv = cv[cv.model == "NEFCLASS"].copy()
cv["p"] = cv.params.apply(json.loads)
cv["partition"] = cv.p.apply(lambda d: d["partition"])
cv["class_weight"] = cv.p.apply(lambda d: str(d["class_weight"]))

X, y = data.load()
rows = []
for seed in data.SEEDS:
    Xtr, Xte, ytr, yte = data.split(X, y, seed)
    for part in ["range", "quantile"]:
        for cw in ["None", "balanced"]:
            sub = cv[(cv.seed == seed) & (cv.partition == part) & (cv.class_weight == cw)]
            best = sub.loc[sub.cv_f1_mean.idxmax(), "p"]
            _, pred, score = fit_predict("NEFCLASS", best, seed, Xtr, ytr, Xte)
            m = metrics(yte, pred, score)
            m.update(seed=seed, partition=part, class_weight=cw, n_sets=best["n_sets"],
                     max_rules=best["max_rules"], pred_positive_rate=float((pred == 1).mean()))
            rows.append(m)
            print(seed, part, cw, round(m["f1"], 3), round(m["recall"], 3))

df = pd.DataFrame(rows)
df.to_csv(OUT / "ablation_nefclass.csv", index=False)
cols = ["accuracy", "recall", "specificity", "f1", "macro_f1", "pred_positive_rate"]
g = df.groupby(["partition", "class_weight"])[cols]
summ = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).round(3).astype(str)
summ.to_csv(OUT / "ablation_nefclass_summary.csv")
print(summ.to_string())
