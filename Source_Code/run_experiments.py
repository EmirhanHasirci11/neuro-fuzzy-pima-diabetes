"""Main experiment: NEFCLASS vs ANFIS vs MLP (+ logistic regression, decision tree)
on Pima Indians Diabetes.

Protocol (repeated for 5 seeds):
  1. stratified 80/20 split -> train / held-out test
  2. hyperparameters chosen by 5-fold stratified CV on the TRAINING part only
     (selection metric: F1 of the positive class "diabetes")
  3. best configuration refitted on the whole training part
     (ANFIS/MLP: 15 % of it held back for early stopping)
  4. evaluated once on the held-out test part
Outputs go to ../Experimental_Results/.
Run:  python3 run_experiments.py
"""
import itertools, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent))
import data
from nefclass import NEFCLASS
from neural_models import TorchClassifier
import torch
torch.set_num_threads(1)

OUT = Path(__file__).resolve().parent.parent / "Experimental_Results"
(OUT / "curves").mkdir(parents=True, exist_ok=True)
(OUT / "models").mkdir(parents=True, exist_ok=True)

GRIDS = {
    "NEFCLASS": dict(n_sets=[2, 3], max_rules=[2, 4, 8], partition=["range", "quantile"],
                     class_weight=[None, "balanced"]),
    "ANFIS": dict(n_rules=[2, 3, 4, 6, 8], weight_decay=[1e-4, 1e-3], pos_weight=[1.0, "balanced"]),
    "MLP": dict(hidden=[4, 8, 16, 32], weight_decay=[1e-4, 1e-3], pos_weight=[1.0, "balanced"]),
    "LogisticRegression": dict(C=[0.01, 0.1, 1, 10], class_weight=[None, "balanced"]),
    "DecisionTree": dict(max_depth=[2, 3, 4, 5, 6, None], class_weight=[None, "balanced"]),
}


def build(name, params, seed):
    if name == "NEFCLASS":
        return NEFCLASS(**params, random_state=seed)
    if name == "ANFIS":
        return TorchClassifier("anfis", seed=seed, **params)
    if name == "MLP":
        return TorchClassifier("mlp", seed=seed, **params)
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, **params)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=seed, **params)


def uses_raw(name):            # NEFCLASS works on raw values with NaN; the rest on imputed + scaled data
    return name == "NEFCLASS"


def fit_predict(name, params, seed, Xtr, ytr, Xte):
    if uses_raw(name):
        A, B = Xtr, Xte
    else:
        pp = data.Preprocessor().fit(Xtr); A, B = pp.transform(Xtr), pp.transform(Xte)
    m = build(name, params, seed).fit(A, ytr)
    pred = m.predict(B)
    pred = np.where(pred < 0, 0, pred) if name != "NEFCLASS" else pred
    if name == "NEFCLASS":
        score = m.decision_score(B)
    elif name in ("ANFIS", "MLP"):
        score = m.predict_proba1(B)
    else:
        score = m.predict_proba(B)[:, 1]
    return m, pred, score


def cv_score(name, params, seed, X, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    f1s = []
    for tr, va in skf.split(X, y):
        _, p, _ = fit_predict(name, params, seed, X[tr], y[tr], X[va])
        p = np.where(p < 0, 1 - y[va], p)          # "not classified" counts as an error
        f1s.append(f1_score(y[va], p))
    return float(np.mean(f1s)), float(np.std(f1s, ddof=1))


def metrics(y, pred, score):
    p = np.where(pred < 0, 1 - y, pred)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p), f1=f1_score(y, p), macro_f1=f1_score(y, p, average="macro"),
                specificity=tn / (tn + fp), roc_auc=roc_auc_score(y, score),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), not_classified=int((pred < 0).sum()))


def main():
    X, y = data.load()
    rows_cv, rows_test, rows_pred, best_all = [], [], [], {}
    t_all = time.time()
    for seed in data.SEEDS:
        Xtr, Xte, ytr, yte = data.split(X, y, seed)
        best_all[seed] = {}
        for name, grid in GRIDS.items():
            t0 = time.time()
            combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
            scores = Parallel(n_jobs=2)(delayed(cv_score)(name, c, seed, Xtr, ytr) for c in combos)
            for c, (m_, s_) in zip(combos, scores):
                rows_cv.append(dict(seed=seed, model=name, params=json.dumps(c), cv_f1_mean=m_, cv_f1_std=s_))
            bi = int(np.argmax([s[0] for s in scores]))
            best = combos[bi]
            model, pred, score = fit_predict(name, best, seed, Xtr, ytr, Xte)
            met = metrics(yte, pred, score)
            n_rules = model.n_rules_ if hasattr(model, "n_rules_") and model.n_rules_ is not None else ""
            if name == "DecisionTree":
                n_rules = int(model.get_n_leaves())
            met.update(seed=seed, model=name, n_rules=n_rules, cv_f1=scores[bi][0],
                       fit_seconds=round(time.time() - t0, 1))
            rows_test.append(met)
            best_all[seed][name] = best
            for i, (t, p, s) in enumerate(zip(yte, pred, score)):
                rows_pred.append(dict(seed=seed, model=name, test_index=i, y_true=int(t), y_pred=int(p), score=float(s)))
            if name in ("ANFIS", "MLP"):
                pd.DataFrame(model.curve_).to_csv(OUT / "curves" / f"{name}_seed{seed}.csv", index=False)
            if name == "NEFCLASS":   # diagnostic refit with a 15 % validation split, only for the learning curve
                from sklearn.model_selection import train_test_split
                a, b, ya, yb = train_test_split(Xtr, ytr, test_size=0.15, stratify=ytr, random_state=seed)
                diag = NEFCLASS(**best, random_state=seed).fit(a, ya, b, yb)
                pd.DataFrame(diag.curve_).to_csv(OUT / "curves" / f"NEFCLASS_seed{seed}.csv", index=False)
                (OUT / "models" / f"NEFCLASS_rules_seed{seed}.txt").write_text(
                    "\n".join(model.rules_as_text(data.FEATURES, ["no diabetes", "diabetes"])))
                np.savez(OUT / "models" / f"NEFCLASS_seed{seed}.npz", A=model.A_, B=model.B_, C=model.C_,
                         A0=model.init_params_[0], B0=model.init_params_[1], C0=model.init_params_[2],
                         ant=model.ant_, con=model.con_, n_sets=model.n_sets)
            if name == "ANFIS":
                pp = data.Preprocessor().fit(Xtr)
                torch.save({"state": model.net.state_dict(), "mean": pp.sc.mean_, "scale": pp.sc.scale_,
                            "n_rules": model.n_rules}, OUT / "models" / f"ANFIS_seed{seed}.pt")
            print(f"seed {seed} {name:18s} best={best} cvF1={scores[bi][0]:.3f} "
                  f"test acc={met['accuracy']:.3f} F1={met['f1']:.3f} AUC={met['roc_auc']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows_cv).to_csv(OUT / "cv_scores.csv", index=False)
    test = pd.DataFrame(rows_test); test.to_csv(OUT / "test_metrics_per_seed.csv", index=False)
    pd.DataFrame(rows_pred).to_csv(OUT / "test_predictions.csv", index=False)
    (OUT / "best_params.json").write_text(json.dumps(best_all, indent=2, default=str))
    cols = ["accuracy", "precision", "recall", "f1", "macro_f1", "specificity", "roc_auc"]
    summ = test.groupby("model")[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(OUT / "summary_mean_std.csv")
    print(summ.round(3).to_string())
    print(f"total {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
