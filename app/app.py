"""Diyabet Risk Tahmini – Streamlit uygulaması.

Çalıştırma:
    pip install -r requirements.txt
    streamlit run app.py
Gerekli dosyalar aynı klasörde: model.joblib, model_info.json, preprocessing.py
"""
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import FEATURES  # model.joblib içindeki özel sınıflar da bu modülden yüklenir

st.set_page_config(page_title="Diyabet Risk Tahmini", page_icon="🩺", layout="wide")


@st.cache_resource
def yukle():
    return joblib.load("model.joblib"), json.load(open("model_info.json", encoding="utf-8"))


pipe, info = yukle()

YAS = {1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44", 6: "45–49", 7: "50–54",
       8: "55–59", 9: "60–64", 10: "65–69", 11: "70–74", 12: "75–79", 13: "80 ve üstü"}
GENEL = {1: "Mükemmel", 2: "Çok iyi", 3: "İyi", 4: "Orta", 5: "Kötü"}
EGITIM = {1: "Hiç okula gitmedim", 2: "İlkokul–ortaokul (1–8. sınıf)", 3: "Lise terk (9–11. sınıf)",
          4: "Lise mezunu", 5: "Üniversite (1–3 yıl)", 6: "Üniversite mezunu (4+ yıl)"}
GELIR = {1: "10.000 $ altı", 2: "10–15 bin $", 3: "15–20 bin $", 4: "20–25 bin $", 5: "25–35 bin $",
         6: "35–50 bin $", 7: "50–75 bin $", 8: "75.000 $ ve üstü"}
AD = {"HighBP": "Yüksek tansiyon", "HighChol": "Yüksek kolesterol", "CholCheck": "Son 5 yılda kolesterol ölçümü",
      "BMI": "BMI", "Smoker": "Sigara (hayatı boyunca 100+)", "Stroke": "İnme geçmişi",
      "HeartDiseaseorAttack": "Kalp hastalığı / kalp krizi", "PhysActivity": "Son 30 günde fiziksel aktivite",
      "Fruits": "Günde en az 1 meyve", "Veggies": "Günde en az 1 sebze", "HvyAlcoholConsump": "Ağır alkol tüketimi",
      "AnyHealthcare": "Sağlık sigortası", "NoDocbcCost": "Maliyetten doktora gidememe",
      "GenHlth": "Genel sağlık algısı", "MentHlth": "Ruh sağlığı kötü gün", "PhysHlth": "Fiziksel sağlık kötü gün",
      "DiffWalk": "Yürüme / merdiven zorluğu", "Sex": "Cinsiyet", "Age": "Yaş grubu",
      "Education": "Eğitim", "Income": "Gelir"}
tr = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")


def deger(f, v):
    """Bir özelliğin değerini okunur hale getirir (ör. 'var', 'yok', '60–64')."""
    if f == "Age": return YAS[v]
    if f == "GenHlth": return GENEL[v]
    if f == "Education": return EGITIM[v]
    if f == "Income": return GELIR[v]
    if f == "Sex": return "erkek" if v else "kadın"
    if f == "BMI": return str(v)
    if f in ("MentHlth", "PhysHlth"): return f"{v} gün"
    return "var" if v else "yok"

# ------------------------------------------------------------------ kenar çubuğu
with st.sidebar:
    st.header("Model")
    st.write(f"**{info['model']}**")
    st.write(f"Test ROC-AUC: **{tr(info['test_roc_auc'], 3)}** · {info['test_satiri']:,} kişi".replace(",", "."))
    st.divider()
    esik = st.slider("Karar eşiği", 0.05, 0.95, 0.50, 0.05,
                     help="Risk olasılığı bu eşiğin üstündeyse kişi 'riskli' sayılır ve teste yönlendirilir.")
    satir = min(info["esik_tablosu"], key=lambda r: abs(r["esik"] - esik))
    st.caption(f"Bu eşikte test setinde kişilerin **%{tr(satir['teste_yonlendirilen']*100, 0)}**'ı teste "
               f"yönlendiriliyor ve diyabetlilerin **%{tr(satir['recall']*100, 0)}**'ı yakalanıyor. "
               f"'Riskli' denenlerin %{tr(satir['precision']*100, 0)}'ı gerçekten diyabetli.")
    st.divider()
    st.caption("Bu araç bir ders projesidir ve tanı koymaz. Kesin sonuç için kan testi (HbA1c veya açlık şekeri) gerekir.")

# ------------------------------------------------------------------ form
st.title("🩺 Diyabet Risk Tahmini")
st.write("21 anket sorusuna verilen cevaplardan diyabet riskini tahmin eder. "
         "Model CDC BRFSS 2015 anketindeki 253.680 kişiyle eğitildi.")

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
        edu = st.selectbox("Eğitim", list(EGITIM), index=3, format_func=EGITIM.get)
        inc = st.selectbox("Yıllık hane geliri", list(GELIR), index=5, format_func=GELIR.get)
    with c2:
        st.subheader("Sağlık durumu")
        gen = st.select_slider("Genel sağlığınızı nasıl değerlendirirsiniz?", list(GENEL), value=3, format_func=GENEL.get)
        ment = st.slider("Son 30 günde ruh sağlığınızın kötü olduğu gün", 0, 30, 0)
        phys = st.slider("Son 30 günde fiziksel sağlığınızın kötü olduğu gün", 0, 30, 0)
        highbp = st.checkbox("Yüksek tansiyon tanısı")
        highchol = st.checkbox("Yüksek kolesterol tanısı")
        heart = st.checkbox("Kalp hastalığı veya kalp krizi geçmişi")
        stroke = st.checkbox("İnme geçmişi")
        diffwalk = st.checkbox("Yürümekte veya merdiven çıkmakta ciddi zorluk")
    with c3:
        st.subheader("Yaşam tarzı ve erişim")
        phyact = st.checkbox("Son 30 günde iş dışında fiziksel aktivite", value=True)
        fruits = st.checkbox("Günde en az 1 kez meyve", value=True)
        veggies = st.checkbox("Günde en az 1 kez sebze", value=True)
        smoker = st.checkbox("Hayatım boyunca en az 100 sigara içtim")
        alcohol = st.checkbox("Ağır alkol tüketimi (erkek 14+, kadın 7+ içki/hafta)")
        cholcheck = st.checkbox("Son 5 yılda kolesterolümü ölçtürdüm", value=True)
        health = st.checkbox("Sağlık sigortam var", value=True)
        nodoc = st.checkbox("Son 12 ayda maliyet yüzünden doktora gidemedim")
    gonder = st.form_submit_button("Riski hesapla", type="primary", use_container_width=True)

if gonder:
    kisi = {"HighBP": highbp, "HighChol": highchol, "CholCheck": cholcheck, "BMI": bmi, "Smoker": smoker,
            "Stroke": stroke, "HeartDiseaseorAttack": heart, "PhysActivity": phyact, "Fruits": fruits,
            "Veggies": veggies, "HvyAlcoholConsump": alcohol, "AnyHealthcare": health, "NoDocbcCost": nodoc,
            "GenHlth": gen, "MentHlth": ment, "PhysHlth": phys, "DiffWalk": diffwalk, "Sex": sex == "Erkek",
            "Age": age, "Education": edu, "Income": inc}
    X = pd.DataFrame([kisi])[FEATURES].astype(float)
    p = float(pipe.predict_proba(X)[0, 1])
    riskli = p >= esik

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Tahmini risk olasılığı", f"%{tr(p*100)}",
                  help="Sınıf ağırlıklı model olasılıkları yukarı kaydırır; bu değer bir sıralama puanı olarak okunmalı.")
        st.progress(min(p, 1.0))
        if riskli:
            st.error(f"**Riskli** (eşik {tr(esik, 2)}): kan testi önerilir.")
        else:
            st.success(f"**Düşük risk** (eşik {tr(esik, 2)}).")
    with r2:
        # Kişiye özel açıklama: LightGBM'in kendi SHAP değerleri (log-odds katkısı)
        Xt = X
        for _, adim in pipe.steps[:-1]:          # kırpma ve özellik adımları (dengeleme tahminde çalışmaz)
            if hasattr(adim, "transform"):
                Xt = adim.transform(Xt)
        katki = pipe[-1].booster_.predict(Xt, pred_contrib=True)[0, :-1]
        k = pd.DataFrame({"Etken": [f"{AD[f]}: {deger(f, kisi[f])}" for f in FEATURES], "Katkı": katki})
        k = k.sort_values("Katkı")
        st.subheader("Bu tahmini en çok etkileyenler")
        artiran = k[k.Katkı > 0].tail(4).iloc[::-1]
        azaltan = k[k.Katkı < 0].head(3)
        a, b = st.columns(2)
        with a:
            st.markdown("**Riski artıranlar**")
            for e in artiran.Etken: st.markdown(f"🔺 {e}")
        with b:
            st.markdown("**Riski azaltanlar**")
            for e in azaltan.Etken: st.markdown(f"🔻 {e}")
        g = pd.concat([artiran, azaltan])
        g["Yön"] = np.where(g.Katkı > 0, "Riski artırıyor", "Riski azaltıyor")
        grafik = alt.Chart(g).mark_bar(cornerRadius=3).encode(
            x=alt.X("Katkı:Q", title="Riske katkı (SHAP, log-odds)"),
            y=alt.Y("Etken:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Yön:N", scale=alt.Scale(domain=["Riski artırıyor", "Riski azaltıyor"],
                                                     range=["#C2410C", "#1B64BE"]), legend=None))
        st.altair_chart(grafik.properties(height=260), use_container_width=True)
    st.caption("Model bir tarama aracıdır: “riskli” denen her 3 kişiden yaklaşık 2’si aslında sağlıklıdır. "
               "Veri, kişilerin kendi beyanına dayanan 2015 ABD anketinden gelir.")
