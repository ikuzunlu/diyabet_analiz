# Diyabet risk tahmini – Konu, amaç ve literatür taraması

Veri Madenciliği dersi projesi · Dec 15, 2026

## 1. Çalışmanın konusu ve amacı

Bu çalışmada, tıbbi test gerektirmeyen 21 anket göstergesinden bir kişinin diyabet riskini tahmin eden bir sınıflandırma modeli geliştirilecektir. Model veri sızıntısı içermeyecek ve kararları açıklanabilir olacaktır. Veri kaynağı CDC'nin BRFSS 2015 anketidir.

### Problem ve motivasyon

- **Hastalık yükü büyük.** IDF Diabetes Atlas 2025'e göre 20–79 yaş arasındaki 589 milyon yetişkin, yani her 9 kişiden 1'i diyabetle yaşıyor. Bunların yaklaşık 252 milyonu hastalığından habersiz. Sayının 2050'de 853 milyona çıkması bekleniyor ([IDF](https://idf.org/news-and-resources/news/idf-diabetes-atlas-11th-edition/), [IDF facts](https://idf.org/about-diabetes/diabetes-facts-figures/)).
- **Tip 2 diyabet önlenebilir.** Vakaların %90'ından fazlası tip 2'dir. Kentleşme, yaşlanma, hareketsizlik ve obezite bu türün başlıca nedenleri arasında. Erken teşhis ve önleyici önlemler etkisini azaltabilir ([IDF facts](https://idf.org/about-diabetes/diabetes-facts-figures/)).
- **Ucuz bir ön tarama gerekiyor.** Teşhis kan testine dayanıyor. Yalnızca anket cevaplarıyla çalışan bir model, kimin teste yönlendirilmesi gerektiğine düşük maliyetle karar vermeye yardımcı olabilir.
- **Veri dengesiz, bu yüzden doğruluk yanıltıcı.** Veride vakaların %86,1'i diyabetsiz, %13,9'u diyabetli. Herkese "sağlıklı" diyen bir model bile %86 doğruluk alır. Asıl önemli olan hasta kişileri kaçırmamaktır (recall).

### Amaç

BRFSS 2015 verisinde farklı veri madenciliği algoritmalarını ve sınıf dengeleme yöntemlerini adil bir düzenekte karşılaştırmak hedefleniyor. Adil düzenek şu anlama geliyor: test seti dokunulmadan ayrılır ve dengeleme yalnızca eğitim verisine uygulanır. Bu düzenekle hem yüksek ayırt edicilik (ROC-AUC) hem de yüksek duyarlılık (recall) sağlayan bir model seçilecek, en etkili risk faktörleri de açıklanacak.

### Araştırma soruları

1. **AS1:** Lojistik Regresyon, Karar Ağacı, Random Forest, XGBoost, LightGBM, Naive Bayes ve KNN arasında hangisi en yüksek ROC-AUC, PR-AUC ve recall değerini veriyor?
2. **AS2:** Dengeleme yöntemleri performansı nasıl etkiliyor? Karşılaştırılacak yöntemler: dengeleme yok, class\_weight, yalnız eğitim setinde SMOTE, random undersampling ve hazır 50/50 alt küme.
3. **AS3:** Karar eşiğini varsayılan 0,5 yerine ayarlamak recall ile precision arasındaki dengeyi nasıl değiştiriyor?
4. **AS4:** Tahmine en çok katkı veren göstergeler hangileri (SHAP)? Bunlar literatürde bulunan risk faktörleriyle örtüşüyor mu?

### Kapsam ve kısıtlar

- **Ana veri:** `diabetes_binary_health_indicators_BRFSS2015.csv` dosyası. 253.680 satır ve 21 özellik içeriyor. Hedef değişken 1 = diyabet, 0 = diyabet yok. Prediyabetliler 0 sınıfında yer alıyor.
- **Yardımcı veri:** `diabetes_binary_5050split` dosyası yalnızca AS2'deki dengeleme karşılaştırmasında kullanılacak. Üç sınıflı `diabetes_012` dosyası kapsam dışında.
- **Kısıtlar:** Veriler kişilerin kendi beyanına dayanıyor ve kesitsel. Bu yüzden model tanı koymaz, yalnızca risk taraması yapar. Ayrıca tip 1 ve tip 2 diyabet birbirinden ayrılmamış. Prediyabetli 4.631 kişi (%1,8) diyabetsiz sınıfta bulunduğu için model prediyabeti yakalamak üzere eğitilmedi.

## 2. Literatür taraması

Aynı veriyle (BRFSS) yapılmış 9 çalışma incelendi. Sonuçlar iki gruba ayrılıyor. Dengelemeyi yalnızca eğitim verisine uygulayan ya da hiç uygulamayan çalışmalar 0,71–0,87 doğruluk ve 0,77–0,80 AUC bildiriyor. Dengelemeyi test ayrımından önce yapmış olabilecek çalışmalar ise 0,90–0,96 doğruluk ve yaklaşık 0,99 AUC bildiriyor. Tablo en yeni çalışmadan en eskiye doğru sıralandı. Metrik kısaltmaları: Acc = accuracy, Rec = recall.

| Çalışma | Veri | Dengeleme | En iyi model | Bildirilen sonuç | Dikkat edilecek nokta |
| --- | --- | --- | --- | --- | --- |
| [Majcherek vd. 2025, *PLoS One*](https://pmc.ncbi.nlm.nih.gov/articles/PMC12407459/) | BRFSS 2015, 253.680 | Özette belirtilmemiş | Extra Trees (18 model denenmiş) | Acc 0,96; AUC tabloda 0,96, metinde 0,99 | Rakamlar kendi içinde tutarsız. En önemli değişkenler: BMI, yaş, genel sağlık, gelir |
| [Islam vd. 2025, arXiv](https://arxiv.org/abs/2512.02023) | BRFSS 2015, 253.680 | SMOTE + Tomek Links | Stacking (XGBoost + KNN, LightGBM meta-öğrenici) | Acc 0,948; F1 0,949; AUC 0,99 | Dengelemenin test ayrımından önce mi sonra mı yapıldığı belirtilmemiş |
| [Nguyen ve Zhang 2025, arXiv](https://arxiv.org/html/2503.04137v1) | 50/50 alt küme, 70.692 | Hazır dengeli dosya | Lojistik Regresyon | Acc 0,75; Rec 0,76; F1 0,75 | Karar Ağacı 0,74, KNN 0,72 doğrulukta. AUC raporlanmamış |
| [Allani 2025, arXiv](https://arxiv.org/pdf/2505.05683) | BRFSS 2015, yaklaşık 250 bin | Yok, SMOTE ve undersampling karşılaştırılmış | LightGBM + undersampling (recall'a göre seçilmiş) | Sayısal değerler yalnızca grafiklerde | SHAP'ta öne çıkanlar: PhysHlth, HighBP, GenHlth, DiffWalk |
| [Jafari Horestani ve Owrang 2024, arXiv](https://arxiv.org/pdf/2404.13260v1) | 3 sınıflı 012 dosyası, 253.680 | SMOTE | Lojistik Regresyon (6 özellik) | Acc 0,71; AUC 0,705, ayar sonrası 0,774 | Gelir tek başına zayıf bir gösterge (AUC yaklaşık 0,63) |
| [Kutlu vd. 2024, *Comp. Electron. Med.*](https://eprints.soton.ac.uk/492133/2/Kutlu_v1_Paper_5_.pdf) | BRFSS 2015, 253.680 | Yok | XGBoost (RFE ile 15 özellik) | Acc 0,866; Precision 0,541; Rec 0,170; F1 0,259 | Yüksek doğruluğa rağmen hastaların yalnızca %17'si yakalanmış. SHAP sırası: GenHlth, HighBP, Age, BMI |
| [Arslan ve Özdemir 2024, *J. Sci. Rep.-C*](https://dergipark.org.tr/en/download/article-file/3431750) | BRFSS 2015, Kaggle, 253.680 | Tekrarlanan satırlar silinmiş; SMOTE, ayrımdan önce uygulanmış | SMOTE'suz LightGBM; SMOTE'lu CatBoost | Acc 0,852 (SMOTE'suz); 0,901 (SMOTE'lu) | Ayrımdan önceki SMOTE iyimser bir sonuç verebilir. Yalnızca accuracy raporlanmış |
| [Li vd. 2024, *PLoS One*](https://pmc.ncbi.nlm.nih.gov/articles/PMC11441666) | BRFSS **2021** | SMOTEENN (dört yöntem arasından en iyisi) | Stacking (GA-XGBoost + LightGBM) | Acc 0,949; Rec 0,952; AUC 0,989 | Farklı bir yılın verisi. Dengeleme sırası belirtilmemiş |
| [Xie vd. 2019, *Prev. Chronic Dis.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC6795062) | BRFSS **2014**, 138.146 | SMOTE, yalnızca eğitim setinde | Yapay sinir ağı | AUC 0,795; Acc 0,824; Rec 0,378 | Taramada recall'u daha yüksek (0,516) olan Karar Ağacı önerilmiş |

## 3. Literatürden çıkan bulgular ve araştırma boşluğu

Literatürdeki en büyük sorun, çok yüksek skorların veri sızıntısı riski taşıması ve dengesiz veride hasta yakalama oranının (recall) raporlanmamasıdır. Bizim çalışmamız bu iki noktayı hedef alıyor.

### Bulgular

- **Gerçekçi bir performans aralığı var.** Sızıntı riski düşük çalışmalarda AUC 0,77–0,80, doğruluk 0,71–0,87 aralığında kalıyor (Xie vd., Jafari Horestani ve Owrang, Kutlu vd., Nguyen ve Zhang). Kendi sonuçlarımızı bu aralıkla karşılaştıracağız.
- **Dengeleme sırası sonucu belirliyor.** Arslan ve Özdemir'de SMOTE test ayrımından önce uygulanmış ve doğruluk 0,852'den 0,901'e çıkmış. Islam vd. ile Li vd. ise sıralamayı belirtmiyor. Sentetik örnekler test setine sızarsa skor yapay olarak yükselir.
- **Accuracy tek başına yanıltıcı.** Kutlu vd. 0,866 doğruluk bildirmiş, ancak recall yalnızca 0,170. Yani hastaların %83'ü kaçırılmış. Xie vd. de en yüksek AUC'li modelin en düşük duyarlılığa (0,378) sahip olduğunu göstermiş.
- **Risk faktörlerinde ortak bir tablo var.** SHAP ve önem analizlerinde genel sağlık (GenHlth), yüksek tansiyon (HighBP), yaş (Age) ve BMI tutarlı biçimde öne çıkıyor. Gelir ve eğitim gibi sosyoekonomik değişkenler daha zayıf ama anlamlı.
- **Ağaç tabanlı topluluk modelleri öne çıkıyor.** En iyi sonuçlar çoğunlukla Extra Trees, LightGBM, CatBoost, XGBoost ve stacking ile alınmış. Yine de dengeli veride Lojistik Regresyon da rekabetçi kalıyor (Nguyen ve Zhang'da Acc 0,75).

### Araştırma boşluğu ve bizim katkımız

1. **Sızıntısız bir değerlendirme düzeni.** Test seti en başta ayrılacak. SMOTE ve undersampling yalnızca çapraz doğrulamadaki eğitim katlarında, bir `imblearn` Pipeline içinde uygulanacak.
2. **Dengeleme yöntemlerinin aynı modeller üzerinde karşılaştırılması.** Yok, class\_weight, SMOTE, undersampling ve hazır 50/50 dosyası, aynı orijinal dağılımlı test setinde ölçülecek.
3. **Doğru metrikler.** Accuracy'nin yanında recall, precision, F1, ROC-AUC ve PR-AUC raporlanacak. Karar eşiği ayarının etkisi de gösterilecek.
4. **Tekrarlanan satır kararı açıkça raporlanacak.** Yaklaşık 24 bin tekrar satırın silinmesinin sonuca etkisi denenecek.
5. **Açıklanabilirlik.** SHAP ile çıkan risk faktörleri, yukarıdaki çalışmaların bulgularıyla karşılaştırılacak.

Bu tablo, 6. adımdaki literatürle karşılaştırma bölümünün (20 puan) temeli olacak. Kendi sonuçlarımız aynı tabloya yeni bir satır olarak eklenecek.

## 4. Veri seti ve keşifsel veri analizi (EDA)

Ana veri seti 253.680 kişi ve 21 özellikten oluşuyor; hiç eksik değer yok. Hedef sınıflar 6,2'ye 1 oranında dengesiz. Diyabetle en güçlü ilişkiyi kötü genel sağlık algısı (r = 0,29), yüksek tansiyon (0,26), yürüme zorluğu (0,22) ve BMI (0,22) gösteriyor. Tüm sayılar ve şekiller `02_EDA.ipynb` notebook'undan üretildi.

### 4.1 Veri kaynağı ve genel yapı

- **Kaynak:** Veri, ABD'de CDC'nin her yıl yaptığı Behavioral Risk Factor Surveillance System (BRFSS) telefon anketinin 2015 turundan geliyor. Kullandığımız temizlenmiş sürüm Kaggle'da yayımlanmış, aynı veri UCI'de "CDC Diabetes Health Indicators" adıyla da bulunuyor ([UCI](https://archive.ics.uci.edu/dataset/891/cdc+-)). Her satır ankete katılan bir kişiyi temsil ediyor.
- **Boyut ve tipler:** 253.680 satır ve 22 sütun var: 1 hedef ve 21 özellik. Tüm sütunlar sayısal (float). Eksik değer bulunmuyor.
- **Özellik türleri:** 14 özellik ikili (0/1). Dördü sıralı: GenHlth (1–5), Age (13 grup), Education (1–6) ve Income (1–8). Üçü sayısal: BMI (12–98) ile MentHlth ve PhysHlth (0–30 gün).
- **Tekrar eden satırlar:** 24.206 satır (%9,5) birebir başka bir satırla aynı. Bunların yalnızca %1,0'ı diyabetli; çoğu genç, sağlıklı ve yüksek gelirli kişilerin sık görülen profili. Tekrarlar silinirse 229.474 satır kalıyor ve diyabet oranı %13,9'dan %15,3'e çıkıyor.

**Hedef değişkenin kodlaması doğrulandı.** Kaggle’daki veri açıklamasında binary dosya için “1 = prediyabet veya diyabet” yazıyor. Bu dosyayı üç sınıflı `diabetes_012` dosyasıyla satır satır karşılaştırdık; iki dosyada özellik sütunları birebir aynı ve aynı sırada. Karşılaştırma açıklamanın yanlış olduğunu gösteriyor: üç sınıflı dosyada diyabetli olan 35.346 kişinin hepsi binary dosyada 1, prediyabetli 4.631 kişinin hepsi ise 0 olarak etiketlenmiş. Yani hedef değişken yalnızca diyabeti gösteriyor; prediyabetliler diyabetsiz sınıfta. Bu veriyi kullanan çalışmaların bir kısmı hedefi Kaggle’daki açıklamayla tanımlıyor. Biz etiketleri değiştirmedik, ama hedefi doğru tanımla raporluyoruz.

| Üç sınıflı dosyadaki sınıf | Binary dosyadaki etiket | Kişi sayısı |
| --- | --- | --- |
| 0 = diyabet yok | 0 | 213.703 |
| 1 = prediyabet | 0 | 4.631 |
| 2 = diyabet | 1 | 35.346 |

### 4.2 Değişken sözlüğü

İkili değişkenlerde ortalama, o özelliğe sahip kişilerin oranını gösterir.

| Değişken | Açıklama | Ortalama: diyabet yok (0) | Ortalama: diyabet (1) |
| --- | --- | --- | --- |
| HighBP | Yüksek tansiyon (0/1) | 0,38 | 0,75 |
| HighChol | Yüksek kolesterol (0/1) | 0,38 | 0,67 |
| CholCheck | Son 5 yılda kolesterol ölçümü (0/1) | 0,96 | 0,99 |
| BMI | Vücut kitle indeksi (sayısal) | 27,81 | 31,94 |
| Smoker | Hayatı boyunca en az 100 sigara (0/1) | 0,43 | 0,52 |
| Stroke | İnme geçmişi (0/1) | 0,03 | 0,09 |
| HeartDiseaseorAttack | Koroner kalp hastalığı veya kalp krizi (0/1) | 0,07 | 0,22 |
| PhysActivity | Son 30 günde fiziksel aktivite (0/1) | 0,78 | 0,63 |
| Fruits | Günde en az 1 meyve (0/1) | 0,64 | 0,59 |
| Veggies | Günde en az 1 sebze (0/1) | 0,82 | 0,76 |
| HvyAlcoholConsump | Ağır alkol tüketimi (0/1) | 0,06 | 0,02 |
| AnyHealthcare | Sağlık sigortası var (0/1) | 0,95 | 0,96 |
| NoDocbcCost | Maliyet nedeniyle doktora gidememe (0/1) | 0,08 | 0,11 |
| GenHlth | Genel sağlık algısı (1 = mükemmel … 5 = kötü) | 2,39 | 3,29 |
| MentHlth | Son 30 günde ruh sağlığının kötü olduğu gün (0–30) | 2,98 | 4,46 |
| PhysHlth | Son 30 günde fiziksel sağlığın kötü olduğu gün (0–30) | 3,64 | 7,95 |
| DiffWalk | Yürümekte veya merdiven çıkmakta zorluk (0/1) | 0,14 | 0,37 |
| Sex | Cinsiyet (0 = kadın, 1 = erkek) | 0,43 | 0,48 |
| Age | Yaş grubu (1 = 18–24 … 13 = 80+) | 7,81 | 9,38 |
| Education | Eğitim düzeyi (1–6) | 5,10 | 4,75 |
| Income | Gelir düzeyi (1 = 10.000 $ altı … 8 = 75.000 $ ve üstü) | 6,19 | 5,21 |

### 4.3 Hedef değişkenin dağılımı

Veride 218.334 kişi (%86,1) diyabetsiz, 35.346 kişi (%13,9) ise diyabetli. Prediyabetli 4.631 kişi (%1,8) diyabetsiz sınıfta yer alıyor. Herkese "diyabet yok" diyen bir model bile %86,1 doğruluk alır. Bu yüzden modelleri accuracy ile değil; recall, F1 ve PR-AUC ile karşılaştıracağız.

### 4.4 Değişkenlerin hedefle ilişkisi

- **Eşlik eden hastalıklar riski iki-üç katına çıkarıyor.** Kalp hastalığı olanlarda diyabet oranı %33,0, olmayanlarda %12,0. İnmede bu oranlar %31,8'e %13,2, yürüme zorluğunda %30,7'ye %10,5, yüksek tansiyonda %24,4'e %6,0 (Şekil 1).
- **Yaşam tarzı değişkenleri koruyucu yönde.** Fiziksel aktivite yapanlarda oran %11,6, yapmayanlarda %21,1. Meyve ve sebze tüketiminin etkisi daha zayıf: 2–5 puan fark var.
- **Kötü genel sağlık algısı en güçlü sinyal.** Genel sağlık puanı 1 (mükemmel) olanlarda diyabet oranı %2,5, puanı 5 (kötü) olanlarda %37,9 (Şekil 2).
- **BMI ile risk düzenli artıyor.** Diyabet oranı normal kiloda (BMI 18,5–25) %5,7, BMI 40 ve üstünde %33,5. Diyabetlilerin medyan BMI'ı 31, diğerlerininki 27 (Şekil 3).
- **Yaşla risk artıyor, gelirle azalıyor.** Oran 18–24 yaş grubunda %1,4 iken 70–74 yaş grubunda %21,8'e çıkıyor. Gelirde en düşük gruplarda %24–26, en yüksek grupta %8,0.
- **Dikkat edilecek üç ters ilişki var.** Bunlar nedensellik olarak değil, anketin yapısından kaynaklanan etkiler olarak yorumlanmalı:
  - Ağır alkol tüketenlerde oran daha düşük (%5,8). Tanı konan kişiler alkolü bırakmış olabilir (ters nedensellik).
  - Kolesterolünü hiç ölçtürmemiş kişilerde oran %2,5. Bu grup daha az doktora giden, dolayısıyla daha az tanı alan kişiler olabilir (tespit yanlılığı).
  - 80 yaş üstünde oran düşüyor (%18,5). Bu bir hayatta kalan yanlılığı (survivor bias) olabilir.

### 4.5 Korelasyon analizi

Hedefle en yüksek mutlak korelasyon 0,29 (GenHlth). Bu, tek bir değişkenin tek başına yeterli olmadığını, modelin değişkenleri birlikte kullanması gerektiğini gösteriyor (Şekil 4).

Değişkenler arasındaki en güçlü ilişkiler sağlık algısı değişkenleri arasında: GenHlth–PhysHlth 0,52, PhysHlth–DiffWalk 0,48, GenHlth–DiffWalk 0,46. Education–Income arasında da 0,45 var. Hiçbir çift 0,6'yı geçmediği için ciddi bir çoklu doğrusallık sorunu yok (Şekil 5).

### 4.6 Ön işleme adımına taşınan kararlar

1. **Eksik değer:** Yok, doldurma gerekmiyor.
2. **Tekrar eden satırlar:** 24.206 satırın silindiği ve tutulduğu iki senaryo ayrı ayrı denenecek ve raporlanacak.
3. **Sınıf dengesizliği (6,2'ye 1):** Eğitim/test ayrımı stratified yapılacak. Dengeleme yalnızca eğitim verisine uygulanacak.
4. **BMI uç değerleri:** BMI 60'ın üstünde 805 satır, 50'nin üstünde 2.175 satır var. Kırpma (winsorize) denenecek.
5. **Ölçekleme:** BMI 12–98 aralığındayken diğer değişkenlerin çoğu 0/1. Lojistik Regresyon ve KNN için standartlaştırma yapılacak, ağaç tabanlı modellerde gerekmiyor.
6. **Değişken seçimi:** Korelasyonlar düşük ve çoklu doğrusallık yok. Bu yüzden başlangıçta 21 değişkenin hepsi kullanılacak, seçim kararı daha sonra SHAP ve RFE sonuçlarına göre verilecek.

### Şekiller

&#91;image: Şekil 1 – ikili değişkenlere göre diyabet oranı\]

*Şekil 1. İkili değişkenlerin 0 ve 1 değerlerinde diyabet oranı.*

&#91;image: Şekil 2 – sıralı değişkenlere göre diyabet oranı\]

*Şekil 2. Genel sağlık, BMI kategorisi, yaş ve gelir gruplarına göre diyabet oranı.*

&#91;image: Şekil 3 – sınıflara göre BMI dağılımı\]

*Şekil 3. Sınıflara göre BMI dağılımı.*

&#91;image: Şekil 4 – hedefle korelasyon\]

*Şekil 4. Değişkenlerin hedefle Pearson korelasyonu.*

&#91;image: Şekil 5 – korelasyon matrisi\]

*Şekil 5. Değişkenler arası korelasyon matrisi.*

## 5. Veri ön işleme

Veri, sabit bir test setine ve tek bir sızıntısız pipeline'a dönüştürüldü. Test setinin payı %20 (50.736 kişi). Pipeline'daki BMI kırpma, dengeleme, özellik mühendisliği ve ölçekleme adımları yalnızca eğitim verisinden öğreniliyor. Kod `03_preprocessing.ipynb` ve `preprocessing.py` dosyalarında; modelleme adımı yalnızca `load_split()` ve `build_pipeline()` fonksiyonlarını kullanacak.

### 5.1 Tekrar eden satır senaryoları

- **A senaryosu (ana deney):** 253.680 satırın tamamı korunuyor, çünkü anket gerçek dağılımı temsil ediyor.
- **B senaryosu (karşılaştırma):** 24.206 tekrar satır, ayrımdan önce siliniyor; geriye 229.474 satır kalıyor.
- **B neden gerekli?** A senaryosunda test satırlarının 6.375'inin (%12,6) birebir aynısı eğitim setinde de var. Bu satırların yalnızca %1,2'si diyabetli; yani modelin "ezberleyerek" kolayca doğru tahmin edebileceği sağlıklı profiller. Bu durum özgüllüğü (specificity) yapay olarak yükseltebilir. B senaryosunda bu çakışma tanım gereği sıfır.

### 5.2 Eğitim ve test ayrımı

Ayrım stratified yapıldı: %80 eğitim, %20 test, `random_state = 42`. Sınıf oranı her iki sette de korunuyor. Test setleri diske kaydedildi ve projenin sonuna kadar değişmeyecek.

| Senaryo | Set | Satır | Diyabetli | Oran |
| --- | --- | --- | --- | --- |
| A | Eğitim | 202.944 | 28.277 | %13,93 |
| A | Test | 50.736 | 7.069 | %13,93 |
| B | Eğitim | 183.579 | 28.078 | %15,29 |
| B | Test | 45.895 | 7.019 | %15,29 |

### 5.3 BMI uç değerlerinin kırpılması

BMI, eğitim setinin %1 ve %99'luk değerlerinde kırpıldı (winsorize). Öğrenilen sınırlar 18 ve 50. Bu işlem eğitim setinde 2.805 satırı (%1,38), testte 694 satırı (%1,37) etkiledi. Ortalama 28,38'den 28,28'e, standart sapma 6,60'tan 6,03'e indi; medyan 27'de kaldı. Ağaç tabanlı modeller uç değerlerden zaten pek etkilenmez; bu adım asıl olarak Lojistik Regresyon ve KNN için yapıldı.

### 5.4 Özellik mühendisliği (ablasyon testi için)

Ana deneylerde orijinal 21 değişken kullanılacak. Aşağıdaki üç türetilmiş değişken yalnızca "eklendi / eklenmedi" karşılaştırmasında devreye girecek. Hiçbiri hedefi kullanmıyor; hepsi satır içinde hesaplanıyor. Pipeline'da dengelemeden sonra hesaplandıkları için SMOTENC'in ürettiği sentetik örneklerde de tutarlılar.

| Değişken | Tanım | Hedefle r | Diyabet oranı |
| --- | --- | --- | --- |
| `ComorbidityCount` | HighBP + HighChol + Stroke + HeartDiseaseorAttack (0–4) | 0,312 | 0 hastalıkta %3,7 → 4 hastalıkta %47,7 |
| `FrequentMentalDistress` | MentHlth ≥ 14 gün (CDC tanımı) | 0,066 | %13,2 → %20,9 |
| `FrequentPhysicalDistress` | PhysHlth ≥ 14 gün (CDC tanımı) | 0,158 | %11,8 → %28,0 |

`ComorbidityCount`, tek başına hedefle en yüksek korelasyonu (0,31) veren değişken oldu; orijinal değişkenlerin en güçlüsü olan GenHlth'i (0,29) geçti. Bu, özellikle Lojistik Regresyon için katkı beklentisini destekliyor.

### 5.5 Kodlama ve ölçekleme

- **Sıralı değişkenler:** GenHlth, Age, Education ve Income sayısal haliyle bırakıldı.
- **Age one-hot:** Yalnızca Lojistik Regresyon için ayrı bir seçenek olarak eklendi. Bu seçenekte model girdisi 21 değil 33 sütun oluyor. Gerekçesi, 80 yaş üstünde riskin düşmesi; yani yaşla risk arasındaki ilişki doğrusal değil.
- **Ölçekleme:** Lojistik Regresyon, KNN ve yapay sinir ağı için StandardScaler uygulanıyor; ağaç tabanlı modeller ölçeklenmiyor.

### 5.6 Sınıf dengeleme seçenekleri

Dengeleme yalnızca eğitim verisine uygulanıyor. Çapraz doğrulamada da yalnızca eğitim katlarına uygulanıyor. Test setinin dağılımı (43.667 diyabetsiz, 7.069 diyabetli) bütün seçeneklerde aynı kalıyor. Tablodaki sayılar A senaryosunun eğitim seti için.

| Yöntem | Sınıf 0 | Sınıf 1 | Not |
| --- | --- | --- | --- |
| Dengeleme yok | 174.667 | 28.277 | Referans |
| class\_weight / scale\_pos\_weight | 174.667 | 28.277 | Veri değişmiyor; model azınlık sınıfına daha yüksek ağırlık veriyor |
| SMOTENC | 174.667 | 174.667 | 146.390 sentetik örnek; tek çalıştırma yaklaşık 35 saniye |
| Random undersampling | 28.277 | 28.277 | Çoğunluk sınıfından 146.390 satır atılıyor |
| 50/50 dosyası (temizlenmiş) | 26.115 | 28.196 | Testle birebir aynı 16.381 satır çıkarıldı |

- **SMOTENC kullanılma nedeni:** Standart SMOTE, ikili ve sıralı değişkenlerde HighBP = 0,37 gibi anlamsız ara değerler üretir. SMOTENC'te bu 18 sütun kategorik olarak işaretlendi. Kontrolde sentetik örneklerde hiç kesirli değer çıkmadı.
- **50/50 dosyası neden temizlendi?** Bu dosya ana veriden türetildiği için test satırlarımızın bir kısmını içeriyordu. Testle birebir aynı olan 16.381 satır (%23) çıkarıldı; kalan dosya %48'e %52 oranında. Tekrar eden satırlar yüzünden birebir aynı bir satır aslında başka bir kişiye ait olabilir. Bu yüzden temizlik, gerekenden fazla satır silen (korumacı) yönde; bu durumu bir kısıt olarak raporlayacağız.

### 5.7 Pipeline ve kontroller

Pipeline'daki adımların sırası şöyle:

1. BMI kırpma
2. Dengeleme
3. Özellik mühendisliği (ablasyon testinde)
4. Age one-hot (yalnızca LR için)
5. Ölçekleme
6. Model

Adımlar tek bir `imblearn.Pipeline` içinde tanımlandı. Böylece 5 katlı çapraz doğrulamada her katta kırpma sınırları, ölçekleme ve dengeleme yeniden ve yalnızca o katın eğitim kısmından öğreniliyor. Altı farklı yapılandırma (LR ve RF; dengelemeli ve dengelemesiz; one-hot ve özellik mühendisliği seçenekleriyle) uçtan uca çalıştırıldı. Hepsi 50.736 test satırının tamamı için tahmin üretti ve özellik sayıları beklendiği gibi çıktı: 21, 24 (özellik mühendisliği ile) ve 33 (Age one-hot ile).

## 6. Modelleme

En iyi model, sınıf ağırlıklı ve hiperparametreleri ayarlanmış LightGBM oldu. Test setinde ROC-AUC 0,828, PR-AUC 0,425 verdi ve gerçek diyabetlilerin %79,4'ünü yakaladı. XGBoost bu modelle başa baş çıktı. Çok daha basit olan Lojistik Regresyon ise yalnızca 0,005 geride kaldı. Kod ve tüm ara çıktılar `04_modeling.ipynb` dosyasında.

### 6.1 Deney düzeni

Deneyler üç aşamada yürütüldü. İlk iki aşamadaki bütün seçimler yalnızca eğitim seti üzerinde, 5 katlı tabakalı çapraz doğrulamayla (CV) yapıldı. Test seti yalnızca 3. aşamada, bir kez kullanıldı.

1. **Model × dengeleme karşılaştırması.** 7 algoritma ve 4 dengeleme yöntemi denendi. Bu 26 yapılandırma demek; her biri 5 katta eğitildiği için toplam 130 eğitim yapıldı.
2. **Hiperparametre ayarı.** En iyi modeller için Randomized Search kullanıldı: her model için 25 rastgele ayar kombinasyonu, her biri 5 katta. Ayrıca Lojistik Regresyon için 10 kombinasyonluk bir ızgara denendi.
3. **Test ve ek deneyler.** Seçilen modeller test setinde ölçüldü. Ek olarak üç soru incelendi: hazır 50/50 dosyasıyla eğitmek ne değiştirir, B senaryosu (tekrar satırlar silinmiş) ne değiştirir, özellik mühendisliği ne katar.

Modeller iki tür metrikle değerlendirildi:

- **Eşikten bağımsız metrikler:** ROC-AUC ve PR-AUC. Bunlar modelin kişileri riske göre ne kadar doğru sıraladığını ölçer. PR-AUC için rastgele tahminin taban değeri 0,139'dur.
- **0,5 eşiğindeki karar metrikleri:** Recall, precision, F1, balanced accuracy ve accuracy.

Her CV katında BMI kırpma sınırları ve dengeleme yalnızca o katın eğitim kısmından öğrenildi. Doğrulama kısmı hiç dengelenmedi.

### 6.2 Aşama 1: model ve dengeleme karşılaştırması

Aşağıdaki değerler 5 katın ortalamasıdır; katlar arası standart sapma yaklaşık 0,002. Yıldızlı (\*) değerler, sınıf ağırlığı parametresi olmayan Naive Bayes ve KNN için undersampling sonucudur.

| Model | ROC-AUC: dengeleme yok | ROC-AUC: sınıf ağırlığı | ROC-AUC: undersampling | ROC-AUC: SMOTENC | Recall: dengeleme yok | Recall: sınıf ağırlığı | Recall: SMOTENC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0,830 | 0,830 | 0,829 | 0,820 | 0,165 | 0,791 | 0,342 |
| XGBoost | 0,830 | 0,829 | 0,828 | 0,819 | 0,170 | 0,784 | 0,402 |
| Random Forest | 0,825 | 0,826 | 0,826 | 0,817 | 0,136 | 0,723 | 0,558 |
| Lojistik Regresyon | 0,825 | 0,825 | 0,825 | 0,813 | 0,170 | 0,766 | 0,739 |
| Karar Ağacı | 0,818 | 0,817 | 0,815 | 0,792 | 0,140 | 0,781 | 0,636 |
| KNN | 0,809 | 0,813\* | 0,813 | 0,791 | 0,109 | 0,798\* | 0,766 |
| Naive Bayes | 0,787 | 0,786\* | 0,786 | 0,773 | 0,577 | 0,710\* | 0,850 |

- **Boosting modelleri önde, ama fark küçük.** LightGBM ve XGBoost 0,830 ile ilk sırada. Random Forest ve Lojistik Regresyon 0,825–0,826 ile çok yakın. Naive Bayes açık ara en zayıf model (0,787).
- **Dengeleme ROC-AUC'yi değiştirmiyor, kararları değiştiriyor.** Dengeleme modelin kişileri sıralamasını değiştirmiyor, yalnızca tahmin olasılıklarını yukarı kaydırıyor. Bu yüzden 0,5 eşiğinde recall yaklaşık 0,17'den 0,79'a çıkıyor (Şekil 6).
- **Dengelemesiz modeller hastaların %83'ünü kaçırıyor.** Naive Bayes dışındaki modellerde recall 0,11–0,17 arasında; bu değer, Kutlu vd.'nin (2024) bildirdiği 0,170 ile birebir örtüşüyor.
- **SMOTENC her modelde en kötü seçenek.** ROC-AUC'yi 0,01–0,03 düşürdü ve en yavaş yöntem oldu.
- **Sınıf ağırlığı tercih edildi.** Undersampling ile neredeyse aynı sonucu veriyor ama hiçbir satırı atmıyor.

&#91;image: Şekil 6 – model ve dengeleme karşılaştırması\]

*Şekil 6. Model × dengeleme: 5 katlı CV'de ROC-AUC (solda) ve 0,5 eşiğinde recall (sağda).*

### 6.3 Aşama 2: hiperparametre ayarı

Ayar için sınıf ağırlıklı LightGBM, XGBoost ve Lojistik Regresyon seçildi. Random Forest, Lojistik Regresyon'la neredeyse aynı skoru verdiği halde ondan yaklaşık 40 kat yavaş olduğu için ayara alınmadı.

| Model | Varsayılan CV ROC-AUC | Ayarlı CV ROC-AUC | En iyi ayar |
| --- | --- | --- | --- |
| LightGBM | 0,8303 | 0,8314 | 812 ağaç, öğrenme hızı 0,031, 15 yaprak, `reg_lambda` 9,8 |
| XGBoost | 0,8291 | 0,8314 | 469 ağaç, öğrenme hızı 0,028, derinlik 4, `gamma` 1,68 |
| Lojistik Regresyon | 0,8247 | 0,8265 | Age one-hot, C = 0,1 |

- **Ayarın kazancı küçük ama tutarlı:** 0,001 ile 0,002 arasında.
- **Lojistik Regresyon'un kazancı Age one-hot kodlamasından geldi.** Bu, EDA'daki bulguyu doğruluyor: 80 yaş üstünde risk düştüğü için yaşla risk arasındaki ilişki doğrusal değil.
- **En iyi ayarlar sade modeller.** Ağaçlar sığ (15 yaprak, derinlik 4) ve öğrenme hızı küçük. Bu, verideki etkilerin karmaşık etkileşimlerden değil, birkaç güçlü ve büyük ölçüde birbirine eklenen etkiden oluştuğunu gösteriyor.
- **Tavan yaklaşık 0,83 görünüyor.** 25 farklı ayarın medyanı bile 0,830. Bu sınır modelden değil, veriden geliyor: yalnızca kişilerin kendi beyanına dayanan ve kan değeri içermeyen anket verisi diyabeti ancak bu kadar ayırt edebiliyor.

### 6.4 Aşama 3: test seti sonuçları

Modeller 202.944 kişilik eğitim setinin tamamında yeniden eğitildi ve 50.736 kişilik test setinde ölçüldü. Tablo ROC-AUC'ye göre sıralı.

| Model | Ayar | ROC-AUC | PR-AUC | Recall | Precision | F1 | Balanced Acc | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | Ayarlı | 0,828 | 0,425 | 0,794 | 0,308 | 0,444 | 0,752 | 0,722 |
| XGBoost | Ayarlı | 0,827 | 0,424 | 0,792 | 0,307 | 0,443 | 0,751 | 0,722 |
| LightGBM | Varsayılan | 0,827 | 0,423 | 0,792 | 0,308 | 0,443 | 0,752 | 0,723 |
| XGBoost | Varsayılan | 0,826 | 0,423 | 0,781 | 0,307 | 0,441 | 0,748 | 0,724 |
| Lojistik Regresyon | Ayarlı | 0,823 | 0,410 | 0,767 | 0,314 | 0,445 | 0,748 | 0,734 |
| Random Forest | Varsayılan | 0,822 | 0,416 | 0,724 | 0,330 | 0,453 | 0,743 | 0,757 |
| Lojistik Regresyon | Varsayılan | 0,821 | 0,404 | 0,763 | 0,312 | 0,442 | 0,745 | 0,732 |
| Karar Ağacı | Varsayılan | 0,813 | 0,394 | 0,783 | 0,293 | 0,427 | 0,739 | 0,707 |
| KNN | Varsayılan\* | 0,809 | 0,375 | 0,793 | 0,288 | 0,422 | 0,738 | 0,698 |
| Naive Bayes | Varsayılan\* | 0,782 | 0,339 | 0,706 | 0,297 | 0,418 | 0,718 | 0,726 |

- **Model aşırı öğrenmemiş.** CV ve test skorları birbirine çok yakın; LightGBM'de 0,831'den 0,828'e iniyor. Bu, CV'de yapılan seçimlerin yeni veriye de taşındığını gösteriyor.
- **Accuracy'nin %72 olması bilinçli bir takas.** Dengelemesiz bir model %86 accuracy alır ama hastaların %83'ünü kaçırır. Tarama amaçlı bir modelde daha fazla yanlış alarm kabul edilir; karşılığında hastaların yaklaşık %80'i yakalanır. Eşik ayarı, bir sonraki adımın (en başarılı modelin detaylı analizi) konusu.

&#91;image: Şekil 7 – test setinde ROC ve PR eğrileri\]

*Şekil 7. Test setinde ROC ve Precision–Recall eğrileri.*

### 6.5 Ek deneyler

**Hazır 50/50 dosyasıyla eğitim.** Bu dosyayla eğitilen modeller, tam eğitim seti + sınıf ağırlığıyla eğitilenlerle aynı A test setinde ölçüldü. 50/50 dosyası verinin yalnızca dörtte birini (54.311 kişi) içermesine rağmen neredeyse aynı sonucu verdi; ROC-AUC farkı en fazla 0,002. Yine de dosyanın hiçbir avantajı yok ve ham haliyle sızıntı riski taşıyor.

| Model | 50/50 dosyası ROC-AUC | Tam veri + sınıf ağırlığı ROC-AUC | 50/50 recall | Tam veri recall |
| --- | --- | --- | --- | --- |
| LightGBM | 0,826 | 0,828 | 0,801 | 0,794 |
| XGBoost | 0,826 | 0,827 | 0,799 | 0,792 |
| Lojistik Regresyon | 0,822 | 0,823 | 0,778 | 0,767 |

**B senaryosu (tekrar eden satırlar silinmiş).** Bu senaryoda ROC-AUC yaklaşık 0,008 düşüyor; LightGBM'de 0,828'den 0,820'ye iniyor. Sebebi, A'nın test setindeki 6.375 "kolay" satır: bunlar eğitimdeki satırlarla birebir aynı ve neredeyse hepsi sağlıklı kişiler. Dolayısıyla A senaryosundaki skor yaklaşık 0,008 iyimser. Recall ise değişmiyor (0,79). PR-AUC B'de yükseliyor (0,425'ten 0,449'a), ama bu bir iyileşme değil: B'de diyabetli oranı daha yüksek (%15,3) olduğu için PR-AUC'nin taban değeri de yükseliyor.

| Model | A ROC-AUC | B ROC-AUC | A recall | B recall |
| --- | --- | --- | --- | --- |
| LightGBM | 0,828 | 0,820 | 0,794 | 0,793 |
| XGBoost | 0,827 | 0,820 | 0,792 | 0,792 |
| Lojistik Regresyon | 0,823 | 0,814 | 0,767 | 0,766 |

**Özellik mühendisliği ablasyonu.** Üç türetilmiş değişken hiçbir modele katkı sağlamadı; ROC-AUC farkları hem CV'de hem testte 0,001'in altında kaldı. Lojistik Regresyon'a bile katkı yok, çünkü `ComorbidityCount` dört ikili değişkenin düz toplamı ve LR her değişkene ayrı bir ağırlık vererek bu toplamı zaten kendisi ifade edebiliyor. Ağaç modelleri de bu birleşimleri ve 14 günlük eşikleri kendi bölmeleriyle öğreniyor. Bu yüzden final modelde orijinal 21 değişken kullanılacak.

| Model | CV ROC-AUC (yeni değişkenler yok) | CV ROC-AUC (yeni değişkenler var) | Test ROC-AUC (yok) | Test ROC-AUC (var) |
| --- | --- | --- | --- | --- |
| LightGBM | 0,8314 | 0,8314 | 0,8280 | 0,8277 |
| XGBoost | 0,8314 | 0,8314 | 0,8275 | 0,8274 |
| Lojistik Regresyon | 0,8265 | 0,8264 | 0,8226 | 0,8226 |

### 6.6 Modelleme kararları

| Karar | Gerekçe |
| --- | --- |
| Final model: ayarlı LightGBM (sınıf ağırlıklı, 21 değişken) | En yüksek CV ve test ROC-AUC (0,831 / 0,828), PR-AUC ve recall; XGBoost ile başa baş |
| Yorumlanabilir alternatif: Lojistik Regresyon (Age one-hot) | Yalnızca 0,005 geride |
| Dengeleme: sınıf ağırlığı | AUC'yi koruyor, recall'u 0,17'den 0,79'a çıkarıyor ve veri atmıyor; SMOTENC her modelde daha kötü |
| Özellik mühendisliği: kullanılmayacak | Hiçbir modele katkı sağlamadı |
| Raporlanacak iyimserlik payı | Tekrar eden satırlar ROC-AUC'yi yaklaşık 0,008 şişiriyor (B senaryosu) |

## Kaynakça

1. Majcherek D., Ciesielski A., Sobczak P. (2025). AI-driven analysis of diabetes risk determinants in U.S. adults. *PLoS One*, 20(9), e0328655. [PMC12407459](https://pmc.ncbi.nlm.nih.gov/articles/PMC12407459/)
2. Islam M. N. vd. (2025). An Improved Ensemble-Based Machine Learning Model with Feature Optimization for Early Diabetes Prediction. arXiv:2512.02023. [arXiv](https://arxiv.org/abs/2512.02023)
3. Nguyen B., Zhang Y. (2025). A Comparative Study of Diabetes Prediction Based on Lifestyle Factors Using Machine Learning. arXiv:2503.04137. [arXiv](https://arxiv.org/html/2503.04137v1)
4. Allani U. (2025). Interactive Diabetes Risk Prediction Using Explainable Machine Learning. arXiv:2505.05683. [arXiv](https://arxiv.org/pdf/2505.05683)
5. Jafari Horestani F., Owrang O M. M. (2024). Predicting Diabetes with Machine Learning Analysis of Income and Health Factors. arXiv:2404.13260. [arXiv](https://arxiv.org/pdf/2404.13260v1)
6. Kutlu M., Donmez T. B., Freeman C. (2024). Machine Learning Interpretability in Diabetes Risk Assessment: A SHAP Analysis. *Computers and Electronics in Medicine*, 1(1), 34–44. [PDF](https://eprints.soton.ac.uk/492133/2/Kutlu_v1_Paper_5_.pdf)
7. Arslan N. N., Özdemir D. (2024). A comparison of traditional and state-of-the-art machine learning algorithms for type 2 diabetes prediction. *Journal of Scientific Reports-C*, 6, 1–11. [DergiPark](https://dergipark.org.tr/en/download/article-file/3431750)
8. Li W., Peng Y., Peng K. (2024). Diabetes prediction model based on GA-XGBoost and stacking ensemble algorithm. *PLoS One*, 19(9), e0311222. [PMC11441666](https://pmc.ncbi.nlm.nih.gov/articles/PMC11441666)
9. Xie Z., Nikolayeva O., Luo J., Li D. (2019). Building Risk Prediction Models for Type 2 Diabetes Using Machine Learning Techniques. *Preventing Chronic Disease*, 16, 190109. [PMC6795062](https://pmc.ncbi.nlm.nih.gov/articles/PMC6795062)
10. International Diabetes Federation (2025). IDF Diabetes Atlas, 11th edition. [IDF](https://idf.org/about-diabetes/diabetes-facts-figures/)
11. CDC Diabetes Health Indicators veri seti, UCI Machine Learning Repository. [UCI](https://archive.ics.uci.edu/dataset/891/cdc+-)
