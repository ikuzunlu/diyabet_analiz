"""Diyabet Risk Tahmini – ön işleme modülü.

Modelleme notebook'u bu dosyayı içe aktarır:
    from preprocessing import load_split, build_pipeline

Tüm dönüşümler bir imblearn Pipeline içinde tanımlıdır. Böylece çapraz
doğrulamada kırpma sınırları, ölçekleme ve dengeleme her katta yalnızca o
katın eğitim kısmından öğrenilir (veri sızıntısı olmaz).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import RandomUnderSampler

TARGET = "Diabetes_binary"
RANDOM_STATE = 42
PROCESSED = Path("data/processed")

BINARY = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
          "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
          "NoDocbcCost", "DiffWalk", "Sex"]
ORDINAL = ["GenHlth", "Age", "Education", "Income"]
NUMERIC = ["BMI", "MentHlth", "PhysHlth"]
FEATURES = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
            "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
            "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"]

# Özellik mühendisliği ile eklenen değişkenler (yalnızca ablasyon testinde)
ENGINEERED = ["ComorbidityCount", "FrequentMentalDistress", "FrequentPhysicalDistress"]


# ---------------------------------------------------------------- veri
def load_split(scenario="A", with_5050=False):
    """Kaydedilmiş eğitim/test setlerini döndürür: X_train, X_test, y_train, y_test.

    scenario: "A" = tüm satırlar (ana), "B" = tekrar eden satırlar silinmiş.
    with_5050=True: eğitim seti olarak test satırlarından arındırılmış 50/50 dosyası döner
    (yalnızca A senaryosu; test seti A'nınkiyle aynı).
    """
    test = pd.read_parquet(PROCESSED / f"test_{scenario}.parquet")
    train_name = "train_5050_clean.parquet" if with_5050 else f"train_{scenario}.parquet"
    train = pd.read_parquet(PROCESSED / train_name)
    return train[FEATURES], test[FEATURES], train[TARGET].astype(int), test[TARGET].astype(int)


# ---------------------------------------------------------------- dönüştürücüler
class BMIClipper(BaseEstimator, TransformerMixin):
    """BMI'yi eğitim verisinin alt/üst yüzdeliklerinde kırpar (winsorize)."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        self.low_, self.high_ = X["BMI"].quantile([self.lower, self.upper]).tolist()
        return self

    def transform(self, X):
        X = X.copy()
        X["BMI"] = X["BMI"].clip(self.low_, self.high_)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Satır içi türetilmiş değişkenleri ekler; hedefi kullanmaz.

    ComorbidityCount         = HighBP + HighChol + Stroke + HeartDiseaseorAttack (0–4)
    FrequentMentalDistress   = MentHlth >= 14 (CDC 'frequent mental distress' tanımı)
    FrequentPhysicalDistress = PhysHlth >= 14 (CDC 'frequent physical distress' tanımı)
    Dengelemeden SONRA çalışır, böylece sentetik örneklerde de tutarlı hesaplanır.
    """

    def __init__(self, active=True):
        self.active = active

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not self.active:
            return X
        X = X.copy()
        X["ComorbidityCount"] = X[["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack"]].sum(axis=1)
        X["FrequentMentalDistress"] = (X["MentHlth"] >= 14).astype(float)
        X["FrequentPhysicalDistress"] = (X["PhysHlth"] >= 14).astype(float)
        return X


def add_engineered(df):
    """FeatureEngineer'ın pipeline dışında kullanılan hali (EDA / raporlama için)."""
    return FeatureEngineer(active=True).transform(df)


# ---------------------------------------------------------------- dengeleme
def make_sampler(balancing):
    """'none' | 'weight' | 'smotenc' | 'under'  ('weight' modelin kendi parametresidir)."""
    if balancing in ("none", "weight"):
        return "passthrough"
    if balancing == "smotenc":
        # İkili ve sıralı sütunlar kategorik sayılır: sentetik örnekte HighBP=0,37 gibi değer oluşmaz.
        cat = [FEATURES.index(c) for c in BINARY + ORDINAL]
        return SMOTENC(categorical_features=cat, k_neighbors=5, random_state=RANDOM_STATE)
    if balancing == "under":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    raise ValueError(balancing)


# ---------------------------------------------------------------- pipeline
def build_pipeline(model, balancing="none", scale=False, engineer=False, onehot_age=False):
    """Kırpma → dengeleme → özellik mühendisliği → (Age one-hot) → (ölçekleme) → model.

    scale=True       : LR, KNN, yapay sinir ağı için StandardScaler
    onehot_age=True  : yalnızca LR için; Age ile risk ilişkisi doğrusal değil (80+ grubunda düşüş)
    engineer=True    : ablasyon testi için 3 türetilmiş değişken
    balancing='weight' seçilirse model class_weight='balanced' / scale_pos_weight ile kurulmalıdır.
    """
    steps = [("bmi_clip", BMIClipper()),
             ("sampler", make_sampler(balancing)),
             ("features", FeatureEngineer(active=engineer))]
    if onehot_age or scale:
        enc = [("age", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Age"])] if onehot_age else []
        ct = ColumnTransformer(enc, remainder=StandardScaler() if scale else "passthrough",
                               verbose_feature_names_out=False)
        steps.append(("encode_scale", ct))
    steps.append(("model", model))
    return Pipeline(steps)
