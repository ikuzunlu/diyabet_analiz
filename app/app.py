"""kendi_diyabet – Streamlit uygulaması (16 soru).

Zeynep'in uygulamasından farkı: eğitim, ağır alkol, kolesterol ölçümü, ruh sağlığı ve sağlık sigortası
soruları yok. Bu değişkenler ya gereksizdi ya da modelde tıbben ters yönde çalışıyordu
(ör. ağır içiciye "risk düşük"); gerekçesi 03_modelleme.ipynb, Adım 4–5'te.
Gelir 3 grup olarak soruluyor (düşük / orta / yüksek); model gruptaki basamakların ağırlıklı ortalamasını verir.

Çalıştırma (app klasörünün içinden):
    streamlit run app.py
Gerekli dosyalar: app/model.joblib ve app/model_info.json (05_modeli_kaydet.ipynb üretir),
bir üst klasördeki ortak.py (modelin içindeki BMI kırpıcı bu dosyadan yüklenir).
"""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KLASOR = Path(__file__).resolve().parent
sys.path.insert(0, str(KLASOR.parent))      # ortak.py bir üst klasörde
from ortak import DEGISKENLER  # noqa: E402  (model.joblib içindeki BMIKirpici de bu modülden yüklenir)

st.set_page_config(page_title="Diyabet Risk Tahmini", page_icon="🩺", layout="wide")


@st.cache_resource
def yukle():
    return (joblib.load(KLASOR / "model.joblib"),
            json.load(open(KLASOR / "model_info.json", encoding="utf-8")))


pipe, info = yukle()

YAS = {1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44", 6: "45–49", 7: "50–54",
       8: "55–59", 9: "60–64", 10: "65–69", 11: "70–74", 12: "75–79", 13: "80 ve üstü"}
GENEL = {1: "Mükemmel", 2: "Çok iyi", 3: "İyi", 4: "Orta", 5: "Kötü"}
# Gelir formda 3 grup olarak soruluyor. Model ise eğitimdeki 8 basamaklı ölçeği kullanıyor.
# Bir grubun tahmini = gruptaki basamakların tahminlerinin, eğitim setindeki kişi sayısına göre
# ağırlıklı ortalaması (ör. "orta" seçen biri 20–25, 25–35 ve 35–50 bin $ kişilerinin karışımı).
GELIR = {"dusuk": "Düşük (yıllık 20 bin $ altı)", "orta": "Orta (20–50 bin $)",
         "yuksek": "Yüksek (50 bin $ üstü)"}
GELIR_KISA = {"dusuk": "düşük", "orta": "orta", "yuksek": "yüksek"}
GELIR_BASAMAK = {"dusuk": {1: 0.261, 2: 0.314, 3: 0.425},      # eğitim setindeki paylar
                 "orta": {4: 0.244, 5: 0.314, 6: 0.442},
                 "yuksek": {7: 0.323, 8: 0.677}}
AD = {"HighBP": "Yüksek tansiyon", "HighChol": "Yüksek kolesterol", "CholCheck": "Son 5 yılda kolesterol ölçümü",
      "BMI": "BMI", "Smoker": "Sigara (hayatı boyunca 100+)", "Stroke": "İnme geçmişi",
      "HeartDiseaseorAttack": "Kalp hastalığı / kalp krizi", "PhysActivity": "Son 30 günde fiziksel aktivite",
      "Fruits": "Günde en az 1 meyve", "Veggies": "Günde en az 1 sebze", "HvyAlcoholConsump": "Ağır alkol tüketimi",
      "AnyHealthcare": "Sağlık sigortası", "NoDocbcCost": "Maliyetten doktora gidememe",
      "GenHlth": "Genel sağlık algısı", "MentHlth": "Ruh sağlığı kötü gün", "PhysHlth": "Fiziksel sağlık kötü gün",
      "DiffWalk": "Yürüme / merdiven zorluğu", "Sex": "Cinsiyet", "Age": "Yaş grubu", "Income": "Gelir"}


def tr(v, d=1):
    """Türkçe ondalık: 0.828 → '0,828'."""
    return f"{v:.{d}f}".replace(".", ",")


def deger(f, v):
    """Bir özelliğin değerini okunur hale getirir (ör. 'var', 'yok', '60–64')."""
    if f == "Age": return YAS[v]
    if f == "GenHlth": return GENEL[v]
    if f == "Income": return GELIR_KISA[v]
    if f == "Sex": return "erkek" if v else "kadın"
    if f == "BMI": return str(v)
    if f in ("MentHlth", "PhysHlth"): return f"{v} gün"
    return "var" if v else "yok"


# ------------------------------------------------------------------ kenar çubuğu
with st.sidebar:
    st.header("Model")
    st.write(f"**{info['model']}**")
    kisi_sayisi = f"{info['test_satiri']:,}".replace(",", ".")
    st.write(f"Test ROC-AUC: **{tr(info['test_roc_auc'], 3)}** · {kisi_sayisi} kişi · "
             f"{len(info['degiskenler'])} soru")
    st.divider()
    esik = st.slider("Karar eşiği", 0.05, 0.95, 0.50, 0.05,
                     help="Risk puanı bu eşiğin üstündeyse kişi 'riskli' sayılır ve teste yönlendirilir.")
    satir = min(info["esik_tablosu"], key=lambda r: abs(r["esik"] - esik))
    st.markdown(f"Bu eşikte test setinde:\n"
                f"- Teste giden kişi: **%{tr(satir['teste_yonlendirilen'] * 100, 0)}**\n"
                f"- Yakalanan hasta (recall): **%{tr(satir['recall'] * 100, 0)}**\n"
                f"- 'Riskli'lerde diyabet oranı: **%{tr(satir['precision'] * 100, 0)}**")
    st.divider()
    st.caption("Bu araç bir ders projesidir ve tanı koymaz. Kesin sonuç için kan testi "
               "(HbA1c veya açlık şekeri) gerekir.")

# ------------------------------------------------------------------ form
st.title("🩺 Diyabet Risk Tahmini")
st.write(f"{len(DEGISKENLER)} anket sorusuna verilen cevaplardan diyabet riskini tahmin eder. "
         "Model CDC BRFSS 2015 anketindeki 253.680 kişilik veriyle geliştirildi.")

with st.form("form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Kişisel bilgiler")
        age = st.selectbox("Yaş grubu", list(YAS), index=8, format_func=YAS.get)
        sex = st.radio("Cinsiyet", ["Kadın", "Erkek"], horizontal=True)
        boy = st.number_input("Boy (cm)", 120, 220, 170)
        kilo = st.number_input("Kilo (kg)", 30, 250, 80)
        bmi = round(kilo / (boy / 100) ** 2)
        st.caption(f"BMI: **{bmi}**")
        inc = st.selectbox("Yıllık hane geliri", list(GELIR), index=1, format_func=GELIR.get)
    with c2:
        st.subheader("Sağlık durumu")
        gen = st.select_slider("Genel sağlığınızı nasıl değerlendirirsiniz?", list(GENEL), value=3,
                               format_func=GENEL.get)
        phys = st.slider("Son 30 günde fiziksel sağlığınızın kötü olduğu gün", 0, 30, 0)
        highbp = st.checkbox("Yüksek tansiyon tanısı")
        highchol = st.checkbox("Yüksek kolesterol tanısı")
        heart = st.checkbox("Kalp hastalığı veya kalp krizi geçmişi")
        stroke = st.checkbox("İnme geçmişi")
        diffwalk = st.checkbox("Yürümekte veya merdiven çıkmakta ciddi zorluk")
    with c3:
        st.subheader("Yaşam tarzı")
        phyact = st.checkbox("Son 30 günde iş dışında fiziksel aktivite", value=True)
        fruits = st.checkbox("Günde en az 1 kez meyve", value=True)
        veggies = st.checkbox("Günde en az 1 kez sebze", value=True)
        smoker = st.checkbox("Hayatım boyunca en az 100 sigara içtim")
        nodoc = st.checkbox("Son 12 ayda maliyet yüzünden doktora gidemedim")
    gonder = st.form_submit_button("Riski hesapla", type="primary", use_container_width=True)

# Form gönderilince cevapları saklıyoruz. Böylece eşik kaydırıcısı oynatıldığında
# sonuç kaybolmuyor, yeni eşiğe göre yeniden gösteriliyor.
if gonder:
    st.session_state["kisi"] = {
        "HighBP": highbp, "HighChol": highchol, "BMI": bmi, "Smoker": smoker, "Stroke": stroke,
        "HeartDiseaseorAttack": heart, "PhysActivity": phyact, "Fruits": fruits, "Veggies": veggies,
        "NoDocbcCost": nodoc, "GenHlth": gen, "PhysHlth": phys, "DiffWalk": diffwalk,
        "Sex": sex == "Erkek", "Age": age, "Income": inc}

if "kisi" in st.session_state and st.session_state["kisi"]["Income"] not in GELIR_BASAMAK:
    del st.session_state["kisi"]                 # eski sürümden kalan cevap: yeniden hesaplat

if "kisi" in st.session_state:
    kisi = st.session_state["kisi"]
    # Gelir grubundaki her basamak için ayrı tahmin, sonra ağırlıklı ortalama
    agirlik = GELIR_BASAMAK[kisi["Income"]]
    X = pd.DataFrame([dict(kisi, Income=b) for b in agirlik])[DEGISKENLER].astype(float)
    w = np.array(list(agirlik.values()))
    p = float(pipe.predict_proba(X)[:, 1] @ w)
    riskli = p >= esik

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Risk puanı", f"%{tr(p * 100)}",
                  help="Sınıf ağırlıklı model puanları yukarı kaydırır. Bu değer 'yüzde kaç ihtimalle hasta' "
                       "değil, bir sıralama puanıdır: puanı yüksek olan daha risklidir.")
        st.progress(min(p, 1.0))
        if riskli:
            st.error(f"**Riskli** (eşik {tr(esik, 2)}): kan testi önerilir.")
        else:
            st.success(f"**Düşük risk** (eşik {tr(esik, 2)}).")
        st.caption("Eşiği kenar çubuğundan değiştirebilirsin; sonuç anında güncellenir.")
    with r2:
        # Kişiye özel açıklama: LightGBM'in kendi hesapladığı SHAP değerleri (log-odds katkısı)
        Xt = pipe[:-1].transform(X)            # BMI kırpma (dengeleme tahminde çalışmaz)
        katki = w @ pipe[-1].booster_.predict(Xt, pred_contrib=True)[:, :-1]
        k = pd.DataFrame({"Etken": [f"{AD[f]}: {deger(f, kisi[f])}" for f in DEGISKENLER], "Katkı": katki})
        k = k.sort_values("Katkı")
        st.subheader("Bu tahmini en çok etkileyenler")
        artiran = k[k.Katkı > 0].tail(4).iloc[::-1]
        azaltan = k[k.Katkı < 0].head(3)
        a, b = st.columns(2)
        with a:
            st.markdown("**Riski artıranlar**")
            for e in artiran.Etken:
                st.markdown(f"🔺 {e}")
        with b:
            st.markdown("**Riski azaltanlar**")
            for e in azaltan.Etken:
                st.markdown(f"🔻 {e}")
        g = pd.concat([artiran, azaltan])
        g["Yön"] = np.where(g.Katkı > 0, "Riski artırıyor", "Riski azaltıyor")
        grafik = alt.Chart(g).mark_bar(cornerRadius=3).encode(
            x=alt.X("Katkı:Q", title="Riske katkı (SHAP, log-odds)"),
            y=alt.Y("Etken:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Yön:N", scale=alt.Scale(domain=["Riski artırıyor", "Riski azaltıyor"],
                                                     range=["#C2410C", "#1B64BE"]), legend=None))
        st.altair_chart(grafik.properties(height=260), use_container_width=True)
        st.caption("SHAP her etkeni ortalama bir kişiyle kıyaslar. Küçük çubuklar neredeyse etkisizdir.")
    st.caption("Model bir tarama aracıdır: 0,5 eşiğinde “riskli” denen her 3 kişiden yaklaşık 2’si aslında "
               "sağlıklıdır. Veri, kişilerin kendi beyanına dayanan 2015 ABD anketinden gelir.")
