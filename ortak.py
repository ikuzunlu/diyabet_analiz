"""kendi_diyabet – notebook'ların ve uygulamanın ortak kullandığı parçalar.

Neden ayrı bir dosya? Değişken listesini, BMI kırpıcıyı ve pipeline kurucuyu her
notebook'ta yeniden yazmak yerine bir kez burada tanımlıyoruz. Böylece 03'te CV ile
denenen pipeline ile 05'te kaydedilip uygulamada kullanılan pipeline birebir aynı oluyor.

Zeynep'in projesinden fark: 21 değişkenden 5'i modelden çıkarıldı (16 değişken kaldı).
- Education: gereksiz (bilgisi gelirde ve diğer değişkenlerde zaten var)
- HvyAlcoholConsump, CholCheck, MentHlth, AnyHealthcare: anket yanlılığı yüzünden modelde
  tıbben ters yönde çalışıyorlardı (ör. ağır içiciye ve kontrole gitmeyene "risk düşük").
Kanıtlar 03_modelleme.ipynb, Adım 4'te.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier

# ------------------------------------------------------------------ klasörler
KOK = Path(__file__).resolve().parent
VERI = KOK / "data"
ISLENMIS = VERI / "islenmis"
SONUC = KOK / "sonuclar"
SEKIL = KOK / "sekiller"
APP = KOK / "app"

RANDOM_STATE = 42          # her yerde aynı sayı: sonuçlar her çalıştırmada aynı çıkar
HEDEF = "Diabetes_binary"  # 1 = diyabet, 0 = diyabet yok (prediyabetliler 0'da)

# ------------------------------------------------------------------ değişkenler
TUM_DEGISKENLER = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
                   "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
                   "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth", "MentHlth",
                   "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"]
CIKARILAN_GEREKSIZ = ["Education"]                                            # bilgisi başka değişkenlerde var
CIKARILAN_YANILTICI = ["HvyAlcoholConsump", "CholCheck", "MentHlth", "AnyHealthcare"]  # ters yönde çalışıyor
CIKARILAN = CIKARILAN_GEREKSIZ + CIKARILAN_YANILTICI
DEGISKENLER = [c for c in TUM_DEGISKENLER if c not in CIKARILAN]   # modelin kullandığı 16 değişken

# Tıbbi beklenti: değişkenin değeri arttıkça diyabet riski artmalı mı (+1), azalmalı mı (-1),
# yoksa değişken bir sağlık durumu değil de ölçüm/erişim bilgisi mi (0, riski belirgin değiştirmemeli)?
TIBBI_BEKLENTI = {"HighBP": 1, "HighChol": 1, "CholCheck": 0, "BMI": 1, "Smoker": 1, "Stroke": 1,
                  "HeartDiseaseorAttack": 1, "PhysActivity": -1, "Fruits": -1, "Veggies": -1,
                  "HvyAlcoholConsump": 1, "AnyHealthcare": 0, "NoDocbcCost": 1, "GenHlth": 1,
                  "MentHlth": 1, "PhysHlth": 1, "DiffWalk": 1, "Sex": 1, "Age": 1, "Education": -1,
                  "Income": -1}

IKILI = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
         "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
         "NoDocbcCost", "DiffWalk", "Sex"]
SIRALI = ["GenHlth", "Age", "Income"]          # Education çıkarıldı
SAYISAL = ["BMI", "MentHlth", "PhysHlth"]

TURKCE = {"HighBP": "Yüksek tansiyon", "HighChol": "Yüksek kolesterol",
          "CholCheck": "Kolesterol ölçümü", "BMI": "BMI", "Smoker": "Sigara",
          "Stroke": "İnme", "HeartDiseaseorAttack": "Kalp hastalığı",
          "PhysActivity": "Fiziksel aktivite", "Fruits": "Meyve", "Veggies": "Sebze",
          "HvyAlcoholConsump": "Ağır alkol", "AnyHealthcare": "Sağlık sigortası",
          "NoDocbcCost": "Maliyetten doktora gidememe", "GenHlth": "Genel sağlık (kötü)",
          "MentHlth": "Ruh sağlığı kötü gün", "PhysHlth": "Fiziksel sağlık kötü gün",
          "DiffWalk": "Yürüme zorluğu", "Sex": "Cinsiyet (erkek)", "Age": "Yaş",
          "Education": "Eğitim", "Income": "Gelir"}

MODELLER = {"LR": "Lojistik Regresyon", "DT": "Karar Ağacı", "RF": "Random Forest",
            "XGB": "XGBoost", "LGBM": "LightGBM", "NB": "Naive Bayes", "KNN": "KNN"}
OLCEKLENEN = {"LR", "KNN"}       # mesafe ve katsayı kullanan modeller ölçeklemeye ihtiyaç duyar
AGIRLIKSIZ = {"NB", "KNN"}       # sınıf ağırlığı parametresi olmayan modeller

# Zeynep'in projesinde Randomized Search (25 deneme × 5 kat) ile bulunan en iyi LightGBM ayarları.
# 03 notebook'unda AYAR_ARA = True yaparak bunları baştan arayabilirsin.
LGBM_AYAR = {"n_estimators": 812, "learning_rate": 0.031423062259089654, "num_leaves": 15,
             "min_child_samples": 20, "reg_lambda": 9.794041506463566,
             "subsample": 0.706712405710114, "subsample_freq": 1,
             "colsample_bytree": 0.6258911479126821}


# ------------------------------------------------------------------ veri
def veri_oku():
    """Ham veri dosyasını okur (253.680 satır, 22 sütun)."""
    return pd.read_csv(VERI / "diabetes_binary_health_indicators_BRFSS2015.csv")


def bolunmus_veri(degiskenler=None):
    """02'de kaydedilen eğitim ve test setlerini döndürür: X_egitim, X_test, y_egitim, y_test."""
    degiskenler = degiskenler or DEGISKENLER
    egitim = pd.read_parquet(ISLENMIS / "egitim.parquet")
    test = pd.read_parquet(ISLENMIS / "test.parquet")
    return (egitim[degiskenler], test[degiskenler],
            egitim[HEDEF].astype(int), test[HEDEF].astype(int))


# ------------------------------------------------------------------ dönüştürücü
class BMIKirpici(BaseEstimator, TransformerMixin):
    """BMI'yi eğitim verisinin %1 ve %99'luk değerlerinde kırpar (winsorize).

    Sınırlar fit() sırasında yalnızca eğitim verisinden öğrenilir; test verisi
    bu sınırlarla kırpılır ama sınırların belirlenmesine katılmaz.
    """

    def __init__(self, alt=0.01, ust=0.99):
        self.alt, self.ust = alt, ust

    def fit(self, X, y=None):
        self.alt_sinir_, self.ust_sinir_ = X["BMI"].quantile([self.alt, self.ust]).tolist()
        return self

    def transform(self, X):
        X = X.copy()
        X["BMI"] = X["BMI"].clip(self.alt_sinir_, self.ust_sinir_)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


# ------------------------------------------------------------------ dengeleme ve modeller
def dengeleyici(dengeleme, degiskenler=None):
    """'yok' | 'agirlik' | 'alt_ornekleme' | 'smotenc'. 'agirlik' modelin kendi parametresidir."""
    degiskenler = degiskenler or DEGISKENLER
    if dengeleme in ("yok", "agirlik"):
        return "passthrough"
    if dengeleme == "alt_ornekleme":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    if dengeleme == "smotenc":
        kategorik = [i for i, c in enumerate(degiskenler) if c in IKILI + SIRALI + ["Education"]]
        return SMOTENC(categorical_features=kategorik, k_neighbors=5, random_state=RANDOM_STATE)
    raise ValueError(dengeleme)


def model_olustur(ad, agirlik=False, pozitif_orani=6.18):
    """Ayarsız (varsayılan) modeller. agirlik=True: hasta sınıfına yüksek ağırlık verir."""
    cw = "balanced" if agirlik else None
    if ad == "LR":
        return LogisticRegression(max_iter=2000, class_weight=cw)
    if ad == "DT":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight=cw,
                                      random_state=RANDOM_STATE)
    if ad == "RF":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight=cw,
                                      n_jobs=-1, random_state=RANDOM_STATE)
    if ad == "XGB":
        from xgboost import XGBClassifier   # sadece 03'te gerekiyor; uygulama xgboost'suz da açılsın
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, tree_method="hist",
                             scale_pos_weight=pozitif_orani if agirlik else 1.0,
                             n_jobs=-1, random_state=RANDOM_STATE, verbosity=0)
    if ad == "LGBM":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight=cw,
                              n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    if ad == "NB":
        return GaussianNB()
    if ad == "KNN":
        return KNeighborsClassifier(n_neighbors=50, n_jobs=-1)
    raise ValueError(ad)


def pipeline_kur(model, dengeleme="yok", olcekle=False, degiskenler=None):
    """BMI kırpma → (dengeleme) → (ölçekleme) → model.

    Hepsi tek bir imblearn Pipeline içinde: çapraz doğrulamada her katta kırpma sınırları,
    dengeleme ve ölçekleme yalnızca o katın eğitim kısmından yeniden öğrenilir.
    Dengeleme adımı yalnızca fit() sırasında çalışır; tahmin yaparken devreye girmez.
    """
    adimlar = [("bmi_kirp", BMIKirpici()), ("dengele", dengeleyici(dengeleme, degiskenler))]
    if olcekle:
        adimlar.append(("olcekle", StandardScaler()))
    adimlar.append(("model", model))
    return Pipeline(adimlar)


def standart_pipeline(ad, dengeleme, pozitif_orani=6.18, degiskenler=None):
    """Bir model adı ve dengeleme yöntemiyle hazır pipeline kurar."""
    model = model_olustur(ad, agirlik=(dengeleme == "agirlik"), pozitif_orani=pozitif_orani)
    return pipeline_kur(model, dengeleme, olcekle=(ad in OLCEKLENEN), degiskenler=degiskenler)


def yon_kurali(degiskenler):
    """Her değişken için LightGBM'in monoton kısıtı: +1 değer arttıkça risk düşemez,
    -1 değer arttıkça risk artamaz, 0 serbest. Tıbbi beklentiden gelir; cinsiyet serbest."""
    return [0 if c == "Sex" else TIBBI_BEKLENTI[c] for c in degiskenler]


def final_model(degiskenler=None, ayar=None, yon=False):
    """Final model: sınıf ağırlıklı, ayarlı LightGBM.

    yon=True: yön kuralı (monotone_constraints). Bir değişken tıbben kötü yöne gittiğinde
    model hiçbir kişide riski düşüremez (04, Adım 2).
    """
    ayar = dict(ayar or LGBM_AYAR)
    if yon:
        ayar.update(monotone_constraints=yon_kurali(degiskenler or DEGISKENLER),
                    monotone_constraints_method="advanced")
    model = LGBMClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE,
                           verbose=-1, **ayar)
    return pipeline_kur(model, "agirlik", degiskenler=degiskenler)


# ------------------------------------------------------------------ ölçüm ve grafik
def skorlar(y, olasilik, esik=0.5):
    """Eşikten bağımsız (ROC-AUC, PR-AUC) ve verilen eşikteki karar metrikleri."""
    tahmin = (olasilik >= esik).astype(int)
    return {"ROC-AUC": roc_auc_score(y, olasilik),
            "PR-AUC": average_precision_score(y, olasilik),
            "Recall": recall_score(y, tahmin),
            "Precision": precision_score(y, tahmin, zero_division=0),
            "F1": f1_score(y, tahmin),
            "Balanced Acc": balanced_accuracy_score(y, tahmin),
            "Accuracy": accuracy_score(y, tahmin),
            "Teste giden": float(tahmin.mean())}


MAVI, TURUNCU, YESIL, SARI, GRI = "#257de0", "#e8590c", "#00a37a", "#f2a600", "#8a8a8a"


def grafik_ayarla():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 110,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "axes.axisbelow": True,
        "savefig.dpi": 160, "savefig.bbox": "tight"})


def yuzde(x, basamak=1):
    """0,1234 → '%12,3' (Türkçe ondalık)."""
    return f"%{x * 100:.{basamak}f}".replace(".", ",")


# ------------------------------------------------------------------ değişken denetimi
ETKI_ESIGI = 0.05   # log-odds; bunun altındaki ters etkiler pratikte ihmal edilebilir


def grupla(c, v):
    """Sayısal değişkenleri gruplara ayırır; diğerlerini tam sayı olarak bırakır."""
    if c == "BMI":
        return pd.cut(v, [0, 25, 30, 35, 40, 100], right=False, labels=["<25", "25–30", "30–35", "35–40", "≥40"])
    if c in ("MentHlth", "PhysHlth"):
        return pd.cut(v, [-1, 0, 5, 13, 30], labels=["0 gün", "1–5 gün", "6–13 gün", "14–30 gün"])
    return v.astype(int)


def degisken_denetimi(model, X, degiskenler):
    """Her değişkenin modelde riski hangi yöne ittiğini (SHAP) tıbbi beklentiyle karşılaştırır.

    Kural:
    - Nötr beklenen değişken (ölçüm/erişim bilgisi): herhangi bir cevapta etki > ETKI_ESIGI ise ❌
    - Yönü belirsizse (|yön korelasyonu| < 0,3): ➖ etkisiz
    - Yön beklenenle aynıysa: ✅
    - Yön tersse: en uç etki > ETKI_ESIGI ise ❌ ters, değilse ➖ ters ama ihmal edilebilir
    Döndürür: (denetim tablosu, SHAP değerleri, dönüştürülmüş X)
    """
    Xt = model[:-1].transform(X)
    S = pd.DataFrame(model[-1].booster_.predict(Xt, pred_contrib=True)[:, :-1], columns=degiskenler, index=X.index)
    ok = {1: "↑", -1: "↓", 0: "nötr"}
    satirlar = []
    for c in degiskenler:
        grup_etki = pd.Series(S[c].values).groupby(grupla(c, Xt[c]).values, observed=True).mean()
        yon = np.corrcoef(Xt[c], S[c])[0, 1] if S[c].std() > 0 else 0.0
        beklenen = TIBBI_BEKLENTI[c]
        uc = grup_etki.abs().idxmax()
        buyuk = abs(grup_etki[uc]) > ETKI_ESIGI
        if beklenen == 0:
            durum = "❌ ters" if buyuk else "✅"
        elif abs(yon) < 0.3:
            durum = "➖ etkisiz"
        elif np.sign(yon) == beklenen:
            durum = "✅"
        else:
            durum = "❌ ters" if buyuk else "➖ ters ama ihmal edilebilir"
        satirlar.append({"değişken": TURKCE[c], "kod": c, "tıbbi beklenti": ok[beklenen],
                         "modelde yön": "↑" if yon > 0.3 else ("↓" if yon < -0.3 else "–"),
                         "ort |SHAP|": S[c].abs().mean(), "en uç grup": str(uc),
                         "o gruptaki etki": grup_etki[uc], "durum": durum})
    tablo = pd.DataFrame(satirlar).sort_values("ort |SHAP|", ascending=False).reset_index(drop=True)
    return tablo, S, Xt


def kisi_bazinda_denetim(model, X, degiskenler, n=5000, tolerans=0.005):
    """Ortalamaya değil tek tek kişilere bakan denetim.

    Her değişkeni, tıbben "kötü" yöne bir adım oynatır (ikili: 0→1 ya da 1→0, sıralı: bir basamak,
    BMI ve kötü gün sayısı: +5) ve riski tolerans'tan (0,5 puan) fazla DÜŞEN kişilerin oranını verir.
    Yalnızca değeri gerçekten değişebilen kişiler sayılır.
    """
    s = X.sample(min(n, len(X)), random_state=RANDOM_STATE)
    taban = model.predict_proba(s)[:, 1]
    satirlar = []
    for c in degiskenler:
        b = TIBBI_BEKLENTI[c]
        if c == "Sex" or b == 0:
            continue
        adim = 5 if c in SAYISAL else 1
        yeni = s.copy()
        yeni[c] = (s[c] + adim * b).clip(X[c].min(), X[c].max())
        degisen = (yeni[c] != s[c]).values
        fark = model.predict_proba(yeni)[:, 1] - taban
        ters = fark[degisen] < -tolerans
        satirlar.append({"kod": c, "değişken": TURKCE[c],
                         "kötü yön": "değer ↑" if b == 1 else "değer ↓",
                         "riski düşen kişi %": 100 * ters.mean(),
                         "en büyük düşüş (puan)": max(0.0, -100 * fark[degisen].min())})
    return pd.DataFrame(satirlar)
