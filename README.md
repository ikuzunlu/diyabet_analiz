# Diyabet Risk Tahmini (16 değişken, yön kurallı)

Veri madenciliği dersi projesi. Zeynep'in 21 değişkenli projesinin adım adım, açıklamalı olarak yeniden kurulmuş ve
**denetlenmiş** hali. Model 21 yerine **16 soruyla** çalışıyor.

Veri: CDC BRFSS 2015, Kaggle "Diabetes Health Indicators Dataset" (`diabetes_binary_health_indicators_BRFSS2015.csv`, `data/` içinde).

**Sonuç (kilitli test seti, 50.736 kişi):** ROC-AUC 0,823 · eşik 0,5'te kişilerin %36'sı teste, hastaların %79'u yakalanıyor.

**Çıkarılan 5 değişken ve gerekçesi:**

| Değişken | Gerekçe |
|---|---|
| Eğitim | **Gereksiz:** bilgisi gelirde ve diğer değişkenlerde zaten var (CV farkı 0,0002) |
| Ağır alkol | **Yanıltıcı:** ters nedensellik, model ağır içiciye "risk düşük" diyordu |
| Kolesterol ölçümü | **Yanıltıcı:** tespit yanlılığı, model kontrole gitmeyene "risk düşük" diyordu |
| Ruh sağlığı kötü gün | **Yanıltıcı:** genel sağlık hesaba katılınca ters yöne dönüyordu |
| Sağlık sigortası | **Yanıltıcı:** tespit yanlılığı, sigortası olmayana "risk düşük" diyordu |

Toplam bedel yaklaşık 0,003 ROC-AUC; recall değişmiyor. Denetim ve kanıtlar `03_modelleme.ipynb`, Adım 4–5'te.

Kalan 16 değişkene ayrıca **yön kuralı** (LightGBM `monotone_constraints`) eklendi: bir değer tıbben kötüleşince model hiçbir kişide riski düşüremez. Bedeli yaklaşık 0,002 ROC-AUC (test: 0,823). Kişi bazında denetim `04_test_ve_aciklama.ipynb`, Adım 2'de.

## Sırayla çalıştır

| Notebook | Ne yapıyor? | Süre |
|---|---|---|
| `01_veriyi_tanima_ve_eda.ipynb` | Veri, hedef, prediyabet kontrolü, EDA, eğitimi çıkarma gerekçesi, ters ilişkiler | ~10 sn |
| `02_on_isleme.ipynb` | Test setini kilitleme, BMI kırpma, dengeleme yöntemleri, pipeline | ~40 sn |
| `03_modelleme.ipynb` | CV ile dengeleme, 7 algoritma, ayar, **değişken denetimi (SHAP)**, 21→16 kademeli çıkarma | ~10–20 dk |
| `04_test_ve_aciklama.ipynb` | Test seti, Zeynep'in modeliyle karşılaştırma, kutu testi, eşik, SHAP, kalibrasyon | ~1 dk |
| `05_modeli_kaydet.ipynb` | Modeli `app/` klasörüne kaydeder | ~20 sn |

Notebook'lar çıktılarıyla birlikte kaydedildi, yani çalıştırmadan da okuyabilirsin.
`03`'ün başındaki `SMOTENC_DENE` ve `AYAR_ARA` ayarları süreyi belirler.

## Kurulum

```
pip install -r requirements.txt
python -m notebook
```

## Uygulama

```
cd app
python -m streamlit run app.py
```

Gelir formda 3 grup olarak soruluyor (düşük / orta / yüksek); uygulama gruptaki gelir basamaklarının tahminlerini eğitim setindeki kişi sayılarına göre ağırlıklı ortalıyor.

## Klasörler

- `ortak.py`: Bütün notebook'ların ve uygulamanın kullandığı değişken listesi, BMI kırpıcı ve pipeline kurucu
- `data/`: Ham veri; `data/islenmis/` içinde 02'nin kaydettiği eğitim ve test setleri
- `sonuclar/`: Bütün deney sonuçları (CSV/JSON)
- `sekiller/`: Bütün grafikler
- `app/`: Streamlit uygulaması ve kaydedilmiş model
- `sunum/`: Sunum (PDF, 21 slayt), slayt görselleri ve konuşmacı notları
- `yedek_slaytlar/`: Soru gelirse gösterilecek yedek slaytlar

Her yerde `random_state = 42` kullanıldı; notebook'lar baştan çalıştırıldığında aynı sonuçlar çıkar.
Test seti Zeynep'in projesindekiyle birebir aynı, bu yüzden sonuçlar doğrudan karşılaştırılabilir.

## Geliştirici Ekip

- İbrahim Kadir Uzunlu - [@ikuzunlu](https://github.com/ikuzunlu)
- Zeynep Metin - [@zeynepmetn](https://github.com/zeynepmetn)
