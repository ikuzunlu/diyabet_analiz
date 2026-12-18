import json
import pandas as pd
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from modeling import summarize, MODEL_INFO, BALANCING_NAMES

pdfmetrics.registerFont(TTFont('DV', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('DVB', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
pdfmetrics.registerFont(TTFont('DVI', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf'))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily('DV', normal='DV', bold='DVB', italic='DVI', boldItalic='DVB')

INK, INK2, RULE, HEAD, BEST = (colors.HexColor(h) for h in ('#191919', '#555555', '#d0d0d0', '#eef3fb', '#e3f0e6'))
ACCENT = colors.HexColor('#1b64be')
st = {
    'title': ParagraphStyle('t', fontName='DVB', fontSize=16, leading=20, textColor=INK, spaceAfter=4),
    'sub': ParagraphStyle('s', fontName='DV', fontSize=9.5, leading=13, textColor=INK2, spaceAfter=10),
    'h': ParagraphStyle('h', fontName='DVB', fontSize=12, leading=15, textColor=ACCENT, spaceBefore=6, spaceAfter=4),
    'body': ParagraphStyle('b', fontName='DV', fontSize=9, leading=12.5, textColor=INK, spaceAfter=4),
    'note': ParagraphStyle('n', fontName='DV', fontSize=8, leading=11, textColor=INK2, spaceBefore=3, spaceAfter=8),
    'cell': ParagraphStyle('c', fontName='DV', fontSize=8, leading=10, textColor=INK),
    'cellh': ParagraphStyle('ch', fontName='DVB', fontSize=8, leading=10, textColor=INK),
}
tr = lambda v, d=3: f'{v:.{d}f}'.replace('.', ',')
P = lambda s, k='cell': Paragraph(s, st[k])


def table(header, rows, widths, best_cells=(), best_rows=(), num_from=1):
    data = [[P(h, 'cellh') for h in header]] + [[P(str(c)) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [('LINEABOVE', (0, 0), (-1, 0), 0.8, INK), ('LINEBELOW', (0, 0), (-1, 0), 0.6, INK),
             ('LINEBELOW', (0, -1), (-1, -1), 0.8, INK), ('BACKGROUND', (0, 0), (-1, 0), HEAD),
             ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('TOPPADDING', (0, 0), (-1, -1), 2.5),
             ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]
    for i in range(1, len(data)):
        if i < len(data) - 1:
            style.append(('LINEBELOW', (0, i), (-1, i), 0.25, RULE))
    for r in best_rows:
        style.append(('BACKGROUND', (0, r + 1), (-1, r + 1), BEST))
    t.setStyle(TableStyle(style))
    for (r, c) in best_cells:     # kalın yaz
        data[r + 1][c] = P(f'<b>{rows[r][c]}</b>')
    t._cellvalues = data
    return t


story = []
W = landscape(A4)[0] - 3 * cm

story += [P('Diyabet Risk Tahmini – Model Sonuçlarının Karşılaştırması', 'title'),
          P('Veri: CDC BRFSS 2015, <i>diabetes_binary_health_indicators</i> · A senaryosu: 202.944 eğitim, 50.736 test (%13,9 diyabetli; prediyabetliler diyabetsiz sınıfta) · '
            'Kod: 04_modeling.ipynb · Tüm skorlar ondalık virgülle verilmiştir.', 'sub')]

story += [P('Metriklerin anlamı', 'h'), table(
    ['Metrik', 'Ne ölçer?', 'Nasıl okunur?'],
    [['ROC-AUC', 'Modelin diyabetliye diyabetsizden daha yüksek risk verme olasılığı (eşikten bağımsız)', '0,5 = rastgele, 1 = kusursuz. Ana karşılaştırma metriği'],
     ['PR-AUC', 'Diyabetlileri öne çıkarma başarısı; dengesiz veride daha sert ölçü (eşikten bağımsız)', 'Rastgele taban = pozitif oranı (A: 0,139)'],
     ['Recall', 'Gerçek diyabetlilerin yakalanan oranı (0,5 eşiğinde)', 'Tarama modeli için en önemli karar metriği'],
     ['Precision', '“Riskli” denenlerin gerçekten diyabetli olan oranı', 'Düşükse yanlış alarm çok'],
     ['F1', 'Recall ve precision\'ın harmonik ortalaması', 'İkisinin dengesi'],
     ['Balanced Acc', 'İki sınıfın doğruluklarının ortalaması', 'Dengesizlikten etkilenmez'],
     ['Accuracy', 'Genel doğruluk', 'Bu veride yanıltıcı: herkese “sağlıklı” diyen model %86,1 alır']],
    [3 * cm, 12 * cm, W - 15 * cm])]

story += [Spacer(1, 6), KeepTogether([P('Özet: modelleme kararları', 'h'), table(['Karar', 'Dayanak'], [
    ['Final model: ayarlı LightGBM (sınıf ağırlıklı, 21 değişken)', 'En yüksek CV ve test ROC-AUC (0,831 / 0,828), PR-AUC (0,425) ve recall (0,794); XGBoost ile başa baş (Tablo 2, 3)'],
    ['Yorumlanabilir alternatif: Lojistik Regresyon (Age one-hot)', 'Test ROC-AUC 0,823; finalden yalnızca ~0,005 geride (Tablo 3)'],
    ['Dengeleme: sınıf ağırlığı', 'AUC\'yi koruyor, recall\'u 0,17 → 0,79 çıkarıyor, veri atmıyor; SMOTENC her modelde daha kötü (Tablo 1)'],
    ['Özellik mühendisliği kullanılmayacak', 'Hiçbir modele katkı yok (Tablo 6)'],
    ['Raporlanacak iyimserlik payı ~0,008', 'Tekrar eden satırlar silinince ROC-AUC 0,828 → 0,820 (Tablo 5)']],
    [8 * cm, W - 8 * cm])])]

# ------------------------------------------------------------------ Tablo 1
s1 = summarize(pd.read_csv('results/cv_stage1.csv'))
sec = pd.read_csv('results/cv_stage1.csv').groupby(['model', 'balancing']).seconds.mean()
order_m = s1.groupby('model')['ROC-AUC'].max().sort_values(ascending=False).index
order_b = ['none', 'weight', 'under', 'smotenc']
rows, best_rows = [], []
best_auc = s1['ROC-AUC'].max()
for m in order_m:
    for b in order_b:
        r = s1[(s1.model == m) & (s1.balancing == b)]
        if r.empty:
            continue
        r = r.iloc[0]
        if r['ROC-AUC'] == best_auc: best_rows.append(len(rows))
        rows.append([MODEL_INFO[m][0] if b == order_b[0] else '', BALANCING_NAMES[b],
                     f"{tr(r['ROC-AUC'])} ± {tr(r['ROC-AUC sd'])}", f"{tr(r['PR-AUC'])} ± {tr(r['PR-AUC sd'])}",
                     tr(r['Recall']), tr(r['Precision']), tr(r['F1']), tr(r['Balanced Acc']), tr(sec[(m, b)], 1)])
story += [PageBreak(), P('Tablo 1. Aşama 1 – Model × dengeleme karşılaştırması (eğitim seti, 5 katlı tabakalı CV)', 'h'),
          P('26 yapılandırma × 5 kat = 130 eğitim. Değerler 5 katın ortalamasıdır; ± katlar arası standart sapma. '
            'Modeller varsayılan ayarlarla kuruldu. Naive Bayes ve KNN\'de sınıf ağırlığı parametresi olmadığı için o satırlar yok. '
            'Yeşil satır: en yüksek ROC-AUC.', 'body'),
          table(['Model', 'Dengeleme', 'ROC-AUC', 'PR-AUC', 'Recall', 'Precision', 'F1', 'Balanced Acc', 'Süre/kat (s)'],
                rows, [3.4 * cm, 3.1 * cm, 3.1 * cm, 3.1 * cm, 2 * cm, 2 * cm, 2 * cm, 2.4 * cm, W - 21.1 * cm], best_rows=best_rows),
          P('Okuma: Dengeleme ROC-AUC\'yi neredeyse değiştirmiyor (yalnızca SMOTENC ~0,01–0,03 düşürüyor), ama 0,5 eşiğinde recall\'u '
            '~0,17\'den ~0,79\'a çıkarıyor. Süre sütunu yalnızca modelin eğitim + tahmin süresidir; SMOTENC\'in kendi süresi (~27 s/kat) dahil değildir.', 'note')]

# ------------------------------------------------------------------ Tablo 2
best = json.load(open('results/tune_best.json'))
lr = pd.read_csv('results/tune_LR.csv'); lrb = lr.loc[lr['ROC-AUC'].idxmax()]
w = s1[s1.balancing == 'weight'].set_index('model')
pp = lambda d: ', '.join(f"{k.replace('model__', '')}={tr(v, 3) if isinstance(v, float) else v}" for k, v in d.items())
tune_rows = []
for m in ['LGBM', 'XGB']:
    r = pd.read_csv(f'results/tune_{m}.csv')
    tune_rows.append([MODEL_INFO[m][0], '25 rastgele kombinasyon', tr(w.loc[m, 'ROC-AUC'], 4), tr(best[m]['best_roc_auc'], 4),
                      '+' + tr(best[m]['best_roc_auc'] - w.loc[m, 'ROC-AUC'], 4),
                      f"{tr(r.mean_test_roc_auc.min(), 4)} / {tr(r.mean_test_roc_auc.median(), 4)}", pp(best[m]['best_params'])])
tune_rows.append(['Lojistik Regresyon', '10 kombinasyonluk ızgara', tr(w.loc['LR', 'ROC-AUC'], 4), tr(lrb['ROC-AUC'], 4),
                  '+' + tr(lrb['ROC-AUC'] - w.loc['LR', 'ROC-AUC'], 4),
                  f"{tr(lr['ROC-AUC'].min(), 4)} / {tr(lr['ROC-AUC'].median(), 4)}", f"C={tr(lrb.C, 1)}, Age one-hot={'evet' if lrb.onehot_age else 'hayır'}"])
story += [Spacer(1, 6), KeepTogether([P('Tablo 2. Aşama 2 – Hiperparametre ayarı (sınıf ağırlıklı, 5 katlı CV ROC-AUC)', 'h'),
          table(['Model', 'Arama', 'Varsayılan', 'Ayarlı', 'Kazanç', 'Denemeler: en düşük / medyan', 'En iyi ayarlar'],
                tune_rows, [3.2 * cm, 3.4 * cm, 2.3 * cm, 2 * cm, 1.8 * cm, 3.6 * cm, W - 16.3 * cm]),
          P('Kazanç küçük ama tutarlı. LR\'nin kazancı Age one-hot kodlamasından geliyor (80 yaş üstünde risk düştüğü için yaş–risk ilişkisi doğrusal değil).', 'note')])]

# ------------------------------------------------------------------ Tablo 3
t = pd.read_csv('results/test_main.csv').sort_values('ROC-AUC', ascending=False).reset_index(drop=True)
mets = ['ROC-AUC', 'PR-AUC', 'Recall', 'Precision', 'F1', 'Balanced Acc', 'Accuracy']
rows3 = [[r['Model'], r['Deney'], r['Dengeleme']] + [tr(r[m]) for m in mets] for _, r in t.iterrows()]
best_cells = [(int(t[m].idxmax()), 3 + i) for i, m in enumerate(mets)]
story += [Spacer(1, 4), P('Tablo 3. Aşama 3 – Test seti sonuçları (50.736 kişi, 0,5 eşiği)', 'h'),
          P('Her model eğitim setinin tamamında yeniden eğitildi; test seti burada ilk kez kullanıldı. ROC-AUC\'ye göre sıralıdır. '
            'Kalın: o sütunun en iyi değeri. Yeşil satır: seçilen final model.', 'body'),
          table(['Model', 'Ayar', 'Dengeleme'] + mets, rows3,
                [3.4 * cm, 2.2 * cm, 3 * cm] + [(W - 8.6 * cm) / 7] * 7, best_cells=best_cells, best_rows=[0]),
          P('Okuma: Ayarlı LightGBM ve XGBoost başa baş; Lojistik Regresyon yalnızca ~0,005 geride. CV ile test skoru çok yakın '
            '(LightGBM 0,831 → 0,828): aşırı öğrenme yok. Accuracy\'nin ~%72\'de kalması, hastaların ~%80\'ini yakalamak için '
            'kabul edilen bilinçli bir takastır. Random Forest\'ın daha yüksek precision/accuracy değeri, daha düşük recall pahasınadır.', 'note')]

# ------------------------------------------------------------------ Tablo 4-6
t5 = pd.read_csv('results/test_5050.csv')
rows4 = [[r['Model'], r['Eğitim verisi'].replace(',', '.')] + [tr(r[m]) for m in ['ROC-AUC', 'PR-AUC', 'Recall', 'Precision', 'F1']] for _, r in t5.iterrows()]
story += [Spacer(1, 4), KeepTogether([P('Tablo 4. Hazır 50/50 dosyasıyla eğitim ve tam veri + sınıf ağırlığı (aynı A test seti)', 'h'),
          table(['Model', 'Eğitim verisi', 'ROC-AUC', 'PR-AUC', 'Recall', 'Precision', 'F1'], rows4,
                [3.4 * cm, 7 * cm] + [(W - 10.4 * cm) / 5] * 5),
          P('50/50 dosyası (testle çakışan 16.381 satır çıkarılmış) verinin dörtte biriyle neredeyse aynı sonucu veriyor; ROC-AUC farkı en fazla 0,002. Avantajı yok.', 'note')])]

tb = pd.read_csv('results/test_B.csv')
rows5 = [[r['Model'], r['Senaryo']] + [tr(r[m]) for m in ['ROC-AUC', 'PR-AUC', 'Recall', 'Precision', 'F1', 'Balanced Acc']] for _, r in tb.iterrows()]
story += [KeepTogether([P('Tablo 5. A ve B senaryosu (B: 24.206 tekrar eden satır ayrımdan önce silinmiş; her senaryo kendi test setinde)', 'h'),
          table(['Model', 'Senaryo', 'ROC-AUC', 'PR-AUC', 'Recall', 'Precision', 'F1', 'Balanced Acc'], rows5,
                [3.4 * cm, 5 * cm] + [(W - 8.4 * cm) / 6] * 6),
          P('B\'de ROC-AUC ~0,008 düşüyor: A\'nın test setinde eğitimle birebir aynı 6.375 “kolay” (neredeyse hepsi sağlıklı) satır var. '
            'PR-AUC\'nin B\'de yükselmesi iyileşme değildir; B\'de pozitif oran %15,3 olduğu için PR-AUC\'nin tabanı da yükselir.', 'note')])]

tf = pd.read_csv('results/ablation_fe.csv')
rows6 = [[r['Model'], r['Özellik müh.'],
          f"{tr(r['CV ROC-AUC'], 4)} ± {tr(r['CV sd'], 4)}", tr(r['Test ROC-AUC'], 4), tr(r['Test PR-AUC'], 4),
          tr(r['Test Recall']), tr(r['Test F1'])] for _, r in tf.iterrows()]
story += [KeepTogether([P('Tablo 6. Özellik mühendisliği ablasyonu (ComorbidityCount, FrequentMentalDistress, FrequentPhysicalDistress)', 'h'),
          table(['Model', 'Yeni değişkenler', 'CV ROC-AUC', 'Test ROC-AUC', 'Test PR-AUC', 'Test Recall', 'Test F1'], rows6,
                [3.4 * cm, 3 * cm, 4 * cm] + [(W - 10.4 * cm) / 4] * 4),
          P('Hiçbir modelde anlamlı fark yok (ROC-AUC farkları ≤ 0,001, CV standart sapmasının içinde). ComorbidityCount dört ikili değişkenin '
            'düz toplamı olduğundan LR bunu katsayılarıyla zaten ifade edebiliyor; ağaç modelleri de bu birleşimleri kendi bölmeleriyle öğreniyor.', 'note')])]




def footer(c, d):
    c.saveState(); c.setFont('DV', 7.5); c.setFillColor(INK2)
    c.drawString(1.5 * cm, 0.8 * cm, 'Diyabet Risk Tahmini · Veri Madenciliği Projesi · Model karşılaştırma tabloları')
    c.drawRightString(landscape(A4)[0] - 1.5 * cm, 0.8 * cm, f'Sayfa {d.page}'); c.restoreState()


doc = SimpleDocTemplate('Model_Karsilastirma_Tablolari.pdf', pagesize=landscape(A4), leftMargin=1.5 * cm,
                        rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.4 * cm,
                        title='Diyabet Risk Tahmini – Model Karşılaştırma Tabloları')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print('ok')
