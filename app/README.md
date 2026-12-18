# Diyabet Risk Tahmini – Streamlit uygulaması

Final modeli (sınıf ağırlıklı, ayarlı LightGBM; test ROC-AUC 0,828) bir web arayüzünden kullanmak için.

## Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `app.py` | Streamlit arayüzü |
| `model.joblib` | Eğitilmiş model (kırpma + LightGBM pipeline'ı) |
| `model_info.json` | Test skoru ve eşik tablosu (kenar çubuğundaki bilgiler) |
| `preprocessing.py` | Modelin kullandığı ön işleme sınıfları; `model.joblib` bunu gerektirir |
| `train_model.py` | Modeli yeniden eğitip `model.joblib` üretir (`data/processed/` gerekir) |

## Notlar

- Paket sürümleri `requirements.txt`'teki gibi olmalı; farklı bir scikit-learn veya LightGBM sürümünde `model.joblib` yüklenmeyebilir. O durumda `python train_model.py` ile modeli yeniden üretin.
- Gösterilen yüzde, sınıf ağırlıklı modelin olasılığıdır; bir sıralama puanı olarak okunmalıdır.
- Uygulama bir ders projesidir ve tanı koymaz.
