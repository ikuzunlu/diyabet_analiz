# Diyabet Risk Tahmini – Veri Madenciliği Projesi

CDC BRFSS 2015 anketinden (253.680 kişi, 21 özellik) bir kişinin diyabetli olup olmadığını tahmin eden, veri sızıntısı olmadan değerlendirilmiş bir tarama modeli.

**Final model:** sınıf ağırlıklı, hiperparametreleri ayarlanmış LightGBM. Test setinde (50.736 kişi) ROC-AUC 0,828, PR-AUC 0,425; 0,5 eşiğinde diyabetlilerin %79,4'ü yakalanıyor (recall), "riskli" denenlerin %30,8'i gerçekten diyabetli (precision).

## Öne çıkan sonuçlar

![Model ve dengeleme karşılaştırması](figures/sekil6_cv_model_dengeleme.png)

Dengeleme ROC-AUC'yi değiştirmiyor ama recall'u 0,17'den 0,79'a çıkarıyor.

![SHAP değişken önemleri](figures/sekil8_shap.png)

İlk 5 değişken (genel sağlık, tansiyon, yaş, BMI, kolesterol) tahminin %73'ünü belirliyor.

![Sızıntı deneyi](figures/sekil10_sizinti.png)

SMOTE eğitim/test ayrımından önce uygulandığında ROC-AUC 0,97'ye çıkıyor; aynı model yalnızca gerçek kişilerde ölçülünce 0,823'e düşüyor. Literatürdeki 0,95 üstü skorların bir kısmı bu sızıntıyla açıklanabiliyor.

**Hedef tanımı:** 1 = diyabet, 0 = diyabet yok. Kaggle açıklamasının aksine, 4.631 prediyabetli 0 sınıfındadır (üç sınıflı dosyayla karşılaştırılarak doğrulandı).

## Adımlar ve dosyalar

| Adım | Dosya | Ürettiği |
|---|---|---|
| 1–3. Planlama, konu ve amaç, literatür taraması | `rapor/Proje_Raporu.pdf` (1–3. bölümler) | Araştırma soruları, 9 çalışmalık literatür tablosu |
| 4. Keşifsel veri analizi | `02_EDA.ipynb` | Şekil 1–5, `figures/tablo_degisken_sozlugu.csv` |
| 5. Ön işleme | `03_preprocessing.ipynb`, `preprocessing.py` | `data/processed/` altındaki sabit eğitim/test setleri, sızıntısız pipeline |
| 6. Modelleme | `04_modeling.ipynb`, `modeling.py` | 7 model × 4 dengeleme (5 katlı CV), hiperparametre ayarı, test sonuçları, ek deneyler; Şekil 6–7 |
| 7. En iyi modelin analizi | `05_en_iyi_model_analizi.py` | Karışıklık matrisi, eşik tablosu, SHAP; Şekil 8–10 |
| 8. Karşılaştırma tabloları | `06_karsilastirma_tablosu_pdf.py` | `rapor/Model_Karsilastirma_Tablolari.pdf` |
| 9. Uygulama | `app/` | Streamlit risk hesaplayıcı (`app/README.md`) |
| 10. Sunum | `sunum/` | 18 slaytlık sunum (PDF) ve konuşmacı notları |

## Klasörler

- `data/`: veri dosyaları repoda yok; indirme linki ve yerleşim `data/README.md` içinde. `processed/` klasörü `03_preprocessing.ipynb` ile oluşur
- `figures/`: rapordaki ve sunumdaki bütün şekiller (Şekil 1–10)
- `results/`: bütün deney sonuçları (CSV/JSON); notebook'lar bunları okuyabilir
- `rapor/`: proje raporu (PDF ve Markdown) ve model karşılaştırma tabloları
- `app/`: Streamlit uygulaması ve eğitilmiş model
- `sunum/`: sunum PDF'i ve konuşmacı notları

## Çalıştırma

1. Veriyi Kaggle'dan indirip `data/` klasörüne koyun (bkz. `data/README.md`).
2. Paketleri kurup adımları sırayla çalıştırın:

```bash
pip install -r app/requirements.txt matplotlib xgboost nbformat nbconvert jupyter reportlab
jupyter notebook          # 02 → 03 → 04 sırasıyla
python 05_en_iyi_model_analizi.py
streamlit run app/app.py  # app klasörünün içinden çalıştırın: cd app && streamlit run app.py
```

Bütün komutlar bu klasörün içinden çalıştırılmalıdır (notebook'lar `data/`, `figures/` ve `results/` yollarını göreli kullanır).
`04_modeling.ipynb` içindeki 1. ve 2. aşama toplam ~40 dakika sürdüğü için sonuçlar `results/` klasöründen okunur; baştan hesaplamak için notebook'taki `RUN_STAGE1` ve `RUN_STAGE2` değişkenlerini `True` yapın.
Tekrarlanabilirlik için her yerde `random_state = 42` kullanıldı.
