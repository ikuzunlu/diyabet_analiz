"""Final modeli (sınıf ağırlıklı, ayarlı LightGBM) eğitip uygulama için kaydeder.

Çalıştırma (proje klasöründe, data/processed/ hazırken):
    python train_model.py
Çıktılar: model.joblib, model_info.json
"""
import json

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from preprocessing import load_split, build_pipeline, RANDOM_STATE

# 04_modeling.ipynb 2. aşamada bulunan en iyi ayarlar
BEST_PARAMS = {"colsample_bytree": 0.6258911479126821, "learning_rate": 0.031423062259089654,
               "min_child_samples": 20, "n_estimators": 812, "num_leaves": 15,
               "reg_lambda": 9.794041506463566, "subsample": 0.706712405710114}

X_train, X_test, y_train, y_test = load_split("A")
model = LGBMClassifier(class_weight="balanced", subsample_freq=1, n_jobs=2, random_state=RANDOM_STATE,
                       verbose=-1, **BEST_PARAMS)
pipe = build_pipeline(model, balancing="weight").fit(X_train, y_train)

proba = pipe.predict_proba(X_test)[:, 1]
y = y_test.values
thresholds = []
for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
    flag = proba >= t
    thresholds.append({"esik": float(t),
                       "teste_yonlendirilen": float(flag.mean()),
                       "recall": float((flag & (y == 1)).sum() / (y == 1).sum()),
                       "precision": float((flag & (y == 1)).sum() / max(flag.sum(), 1))})

info = {"model": "LightGBM (sınıf ağırlıklı, ayarlı)", "egitim_satiri": int(len(y_train)),
        "test_satiri": int(len(y)), "test_roc_auc": float(roc_auc_score(y, proba)),
        "genel_diyabet_orani": float(y.mean()), "esik_tablosu": thresholds}
joblib.dump(pipe, "model.joblib")
json.dump(info, open("model_info.json", "w"), ensure_ascii=False, indent=1)
print(f"Kaydedildi: model.joblib · test ROC-AUC {info['test_roc_auc']:.4f}")
