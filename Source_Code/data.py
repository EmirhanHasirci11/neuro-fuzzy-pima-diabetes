"""Pima Indians Diabetes: loading, missing-value handling and splits.

Dataset: 768 women of Pima Indian heritage, 8 numeric features, binary target
(Outcome = 1: diabetes within five years). Source: UCI ML Repository, file
`data/diabetes.csv` (identical copy of the classic `pima-indians-diabetes.data`).

A value of 0 is physiologically impossible for Glucose, BloodPressure,
SkinThickness, Insulin and BMI, so these zeros are treated as missing (NaN).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data" / "diabetes.csv"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
TARGET = "Outcome"
SEEDS = [42, 43, 44, 45, 46]          # one held-out split per seed
TEST_SIZE = 0.20


def load():
    df = pd.read_csv(DATA)
    df[ZERO_IS_MISSING] = df[ZERO_IS_MISSING].replace(0, np.nan)
    X = df[FEATURES].to_numpy(float)
    y = df[TARGET].to_numpy(int)
    return X, y


def split(X, y, seed):
    """Stratified 80/20 split; the test part is never used for any choice."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)


class Preprocessor:
    """Median imputation + standardisation, fitted on training data only.
    NEFCLASS does not use it: it handles missing values natively (membership 1)
    and works on the original measurement scale."""

    def fit(self, X):
        self.imp = SimpleImputer(strategy="median").fit(X)
        self.sc = StandardScaler().fit(self.imp.transform(X))
        return self

    def transform(self, X):
        return self.sc.transform(self.imp.transform(X))

    def fit_transform(self, X):
        return self.fit(X).transform(X)
