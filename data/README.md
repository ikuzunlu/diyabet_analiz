# Veri

Veri dosyaları boyutları nedeniyle repoda yok. Kaggle'dan indirip bu klasöre koyun:

**Diabetes Health Indicators Dataset** (Alex Teboul, CDC BRFSS 2015): https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

Bu klasörde olması gereken dosyalar:

```
data/
├── diabetes_binary_health_indicators_BRFSS2015.csv           # ana veri (253.680 satır)
├── diabetes_binary_5050split_health_indicators_BRFSS2015.csv # dengeli alt küme (70.692 satır)
└── diabetes_012_health_indicators_BRFSS2015.csv              # üç sınıflı sürüm (hedef kodlamasını doğrulamak için)
```

`data/processed/` klasörü `03_preprocessing.ipynb` çalıştırılınca oluşur.
