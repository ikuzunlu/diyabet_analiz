"""Diyabet Risk Tahmini – modelleme yardımcıları (04_modeling.ipynb kullanır)."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, recall_score, precision_score,
                             f1_score, balanced_accuracy_score, accuracy_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from preprocessing import RANDOM_STATE, BMIClipper, make_sampler, build_pipeline

# Model adı -> (Türkçe ad, ölçekleme gerekir mi?)
MODEL_INFO = {
    "LR":   ("Lojistik Regresyon", True),
    "DT":   ("Karar Ağacı", False),
    "RF":   ("Random Forest", False),
    "XGB":  ("XGBoost", False),
    "LGBM": ("LightGBM", False),
    "NB":   ("Naive Bayes", False),
    "KNN":  ("KNN", True),
}
BALANCING_NAMES = {"none": "Dengeleme yok", "weight": "Sınıf ağırlığı",
                   "smotenc": "SMOTENC", "under": "Undersampling"}


def make_model(name, weight=False, pos_ratio=None):
    """Başlangıç (ayarsız) modelleri. weight=True: azınlık sınıfına yüksek ağırlık."""
    cw = "balanced" if weight else None
    if name == "LR":
        return LogisticRegression(max_iter=2000, class_weight=cw)
    if name == "DT":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight=cw, random_state=RANDOM_STATE)
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight=cw,
                                      n_jobs=2, random_state=RANDOM_STATE)
    if name == "XGB":
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, tree_method="hist",
                             scale_pos_weight=pos_ratio if weight else 1.0,
                             n_jobs=2, random_state=RANDOM_STATE, verbosity=0)
    if name == "LGBM":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight=cw,
                              n_jobs=2, random_state=RANDOM_STATE, verbose=-1)
    if name == "NB":
        return GaussianNB()           # sınıf ağırlığı parametresi yok
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=50, n_jobs=2)   # sınıf ağırlığı parametresi yok
    raise ValueError(name)


def supports_weight(name):
    return name not in ("NB", "KNN")


def scores(y_true, proba, threshold=0.5):
    """Eşikten bağımsız (ROC-AUC, PR-AUC) ve 0,5 eşiğindeki metrikler."""
    pred = (proba >= threshold).astype(int)
    return {"ROC-AUC": roc_auc_score(y_true, proba),
            "PR-AUC": average_precision_score(y_true, proba),
            "Recall": recall_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred),
            "Balanced Acc": balanced_accuracy_score(y_true, pred),
            "Accuracy": accuracy_score(y_true, pred)}


def cv_grid(X, y, models, balancings, n_splits=5, engineer=False, log=print):
    """Model × dengeleme ızgarasını tabakalı k katlı CV ile değerlendirir.

    Sızıntısız ve hızlı olması için her katta:
      1) BMI kırpma sınırları yalnızca katın eğitim kısmından öğrenilir,
      2) dengeleme (SMOTENC / undersampling) katın eğitim kısmına BİR KEZ uygulanır,
      3) aynı dengelenmiş veri tüm modellerde ortak kullanılır,
      4) doğrulama kısmı hiç dengelenmez; gerçek %14'lük dağılımıyla ölçülür.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        Xtr, ytr, Xva, yva = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
        clip = BMIClipper().fit(Xtr)
        Xtr_c, Xva_c = clip.transform(Xtr), clip.transform(Xva)
        pos_ratio = (ytr == 0).sum() / (ytr == 1).sum()
        for bal in balancings:
            t0 = time.time()
            sampler = make_sampler(bal)
            Xb, yb = (Xtr_c, ytr) if sampler == "passthrough" else sampler.fit_resample(Xtr_c, ytr)
            t_bal = time.time() - t0
            for name in models:
                if bal == "weight" and not supports_weight(name):
                    continue
                t1 = time.time()
                model = make_model(name, weight=(bal == "weight"), pos_ratio=pos_ratio)
                # Kırpma ve dengeleme yukarıda yapıldı; burada yalnızca özellik müh. + ölçekleme + model
                pipe = build_pipeline(model, balancing="none", scale=MODEL_INFO[name][1], engineer=engineer)
                pipe.steps.pop(0)          # bmi_clip adımını çıkar (zaten uygulandı)
                pipe.fit(Xb, yb)
                proba = pipe.predict_proba(Xva_c)[:, 1]
                rows.append({"fold": fold, "model": name, "balancing": bal, **scores(yva, proba),
                             "train_rows": len(yb), "seconds": time.time() - t1})
            log(f"kat {fold} | {bal:8s} | dengeleme {t_bal:5.1f}s | tamam")
    return pd.DataFrame(rows)


def summarize(cv_df, metrics=("ROC-AUC", "PR-AUC", "Recall", "Precision", "F1", "Balanced Acc")):
    g = cv_df.groupby(["model", "balancing"])
    out = g[list(metrics)].mean()
    out[[m + " sd" for m in metrics]] = g[list(metrics)].std().values
    return out.reset_index()


# ---------------------------------------------------------------- hiperparametre arama uzayları
from scipy.stats import loguniform, randint, uniform

SEARCH_SPACES = {
    "LGBM": {
        "model__n_estimators": randint(200, 1001),
        "model__learning_rate": loguniform(0.01, 0.1),
        "model__num_leaves": [15, 31, 63, 127],
        "model__min_child_samples": [20, 50, 100, 200, 400],
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(1e-3, 10),
    },
    "XGB": {
        "model__n_estimators": randint(200, 1001),
        "model__learning_rate": loguniform(0.01, 0.1),
        "model__max_depth": randint(3, 9),
        "model__min_child_weight": randint(1, 21),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(1e-3, 10),
        "model__gamma": uniform(0, 2),
    },
}


def tuned_base(name, pos_ratio):
    """Arama için temel model (sınıf ağırlıklı)."""
    m = make_model(name, weight=True, pos_ratio=pos_ratio)
    if name == "LGBM":
        m.set_params(subsample_freq=1)   # subsample'ın etkili olması için
    return m
