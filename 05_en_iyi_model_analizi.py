"""En iyi modelin (ayarlı LightGBM) detaylı analizi: karışıklık matrisi, eşik tablosu, SHAP.
Çıktılar: results/best_model.json, results/threshold_table.csv, results/shap_importance.csv,
          figures/sekil8_shap.png, figures/sekil9_esik.png, figures/sekil10_sizinti.png
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, f1_score, recall_score

from preprocessing import load_split, build_pipeline, FEATURES
from modeling import tuned_base

BLUE, ORANGE, AQUA, RED = '#257de0', '#f47230', '#00b894', '#ec4647'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
virgul = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
tr = lambda v, d=1: f'{v:.{d}f}'.replace('.', ',')

ADI = {'HighBP': 'Yüksek tansiyon', 'HighChol': 'Yüksek kolesterol', 'CholCheck': 'Kolesterol ölçümü',
       'BMI': 'BMI', 'Smoker': 'Sigara', 'Stroke': 'İnme', 'HeartDiseaseorAttack': 'Kalp hastalığı',
       'PhysActivity': 'Fiziksel aktivite', 'Fruits': 'Meyve', 'Veggies': 'Sebze', 'HvyAlcoholConsump': 'Ağır alkol',
       'AnyHealthcare': 'Sağlık sigortası', 'NoDocbcCost': 'Maliyetten doktora gidememe', 'GenHlth': 'Genel sağlık (kötü)',
       'MentHlth': 'Ruh sağlığı kötü gün', 'PhysHlth': 'Fiziksel sağlık kötü gün', 'DiffWalk': 'Yürüme zorluğu',
       'Sex': 'Cinsiyet (erkek)', 'Age': 'Yaş', 'Education': 'Eğitim', 'Income': 'Gelir'}

X_train, X_test, y_train, y_test = load_split('A')
pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()
best = json.load(open('results/tune_best.json'))
pipe = build_pipeline(tuned_base('LGBM', pos_ratio), balancing='weight')
pipe.set_params(**best['LGBM']['best_params'])
pipe.fit(X_train, y_train)
proba = pipe.predict_proba(X_test)[:, 1]
print('Test ROC-AUC:', round(roc_auc_score(y_test, proba), 4))

# ---------------------------------------------------------------- karışıklık matrisi (0,5)
pred = (proba >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
flagged = (tp + fp) / len(y_test)
out = {'roc_auc': roc_auc_score(y_test, proba), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
       'recall': tp / (tp + fn), 'precision': tp / (tp + fp), 'specificity': tn / (tn + fp),
       'flagged_share': flagged, 'enrichment': (tp / (tp + fp)) / y_test.mean()}

# ---------------------------------------------------------------- eşik tablosu
rows = []
for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    p = (proba >= t).astype(int)
    tn_, fp_, fn_, tp_ = confusion_matrix(y_test, p).ravel()
    rows.append({'eşik': t, 'teste yönlendirilen %': (tp_ + fp_) / len(p) * 100, 'recall': tp_ / (tp_ + fn_),
                 'precision': tp_ / (tp_ + fp_) if tp_ + fp_ else 0, 'specificity': tn_ / (tn_ + fp_),
                 'F1': f1_score(y_test, p), 'accuracy': accuracy_score(y_test, p),
                 'yakalanan hasta': int(tp_), 'kaçırılan hasta': int(fn_), 'yanlış alarm': int(fp_)})
thr = pd.DataFrame(rows); thr.to_csv('results/threshold_table.csv', index=False)
print(thr.round(3).to_string())

# Şekil 9: eşik değiştikçe recall, precision ve teste yönlendirilen oran
ts = np.linspace(0.05, 0.95, 91)
rec = [((proba >= t) & (y_test == 1)).sum() / (y_test == 1).sum() for t in ts]
prec = [((proba >= t) & (y_test == 1)).sum() / max((proba >= t).sum(), 1) for t in ts]
share = [(proba >= t).mean() for t in ts]
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(ts, rec, color=BLUE, lw=2.4, label='Recall: yakalanan hasta oranı')
ax.plot(ts, prec, color=ORANGE, lw=2.4, label='Precision: "riskli" denenlerde gerçek diyabetli oranı')
ax.plot(ts, share, color=INK2, lw=2, ls='--', label='Teste yönlendirilen kişi oranı')
ax.axvline(0.5, color=INK2, lw=1, ls=':')
ax.annotate(f'Eşik 0,5: kişilerin %{tr(flagged*100,0)}\'sı teste,\nhastaların %{tr(out["recall"]*100,0)}\'u yakalanıyor',
            xy=(0.5, out['recall']), xytext=(0.58, 0.9), fontsize=10, color=INK,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.set_xlabel('Karar eşiği (model bu olasılığın üstündekilere "riskli" diyor)'); ax.set_ylabel('Oran')
ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 1.02)
ax.xaxis.set_major_formatter(virgul); ax.yaxis.set_major_formatter(virgul)
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, -0.16), ncol=2, fontsize=9.5)
fig.savefig('figures/sekil9_esik.png'); plt.close(fig)

# ---------------------------------------------------------------- SHAP (LightGBM TreeSHAP)
Xt = pipe[:-1].transform(X_test)                     # kırpılmış test verisi (modelin gördüğü hali)
contrib = pipe[-1].booster_.predict(Xt, pred_contrib=True)[:, :-1]   # son sütun sabit terim
imp = pd.DataFrame({'feature': FEATURES, 'mean_abs_shap': np.abs(contrib).mean(0),
                    'yon_korelasyon': [np.corrcoef(Xt[f].values, contrib[:, i])[0, 1] if Xt[f].std() > 0 else 0
                                       for i, f in enumerate(FEATURES)]})
imp['pay %'] = imp.mean_abs_shap / imp.mean_abs_shap.sum() * 100
imp = imp.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
imp.to_csv('results/shap_importance.csv', index=False)
print(imp.round(3).to_string())
out['shap_top'] = imp.head(8)[['feature', 'pay %', 'yon_korelasyon']].to_dict('records')

top = imp.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5.4))
colors = [RED if c > 0 else BLUE for c in top.yon_korelasyon]
ax.barh([ADI[f] for f in top.feature], top['pay %'], color=colors, height=0.68)
for i, (v, c) in enumerate(zip(top['pay %'], top.yon_korelasyon)):
    ax.text(v + 0.3, i, f'%{tr(v)}', va='center', fontsize=9.5, color=INK2)
ax.grid(axis='y', visible=False); ax.set_xlabel('Tahmine ortalama katkı payı (ortalama |SHAP|, %)')
ax.xaxis.set_major_formatter(virgul)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=RED, label='Değer arttıkça risk artıyor'), Patch(color=BLUE, label='Değer arttıkça risk azalıyor')],
          frameon=False, loc='lower right', fontsize=9.5)
fig.savefig('figures/sekil8_shap.png'); plt.close(fig)

# ---------------------------------------------------------------- Şekil 10: sızıntı deneyi (önceki deneyin sonuçları)
leak = [('Bizim modelimiz\n(sızıntısız)', 0.828, BLUE), ('SMOTE ayrımdan önce\n(sızıntılı test seti)', 0.970, RED),
        ('Aynı sızıntılı model,\nyalnızca gerçek kişiler', 0.823, BLUE)]
fig, ax = plt.subplots(figsize=(9, 4.4))
for i, (ad, v, c) in enumerate(leak):
    ax.bar(i, v - 0.5, bottom=0.5, color=c, width=0.58)
    ax.text(i, v + 0.008, tr(v, 3), ha='center', fontsize=13, color=INK, fontweight='bold')
ax.set_xticks(range(3), [l[0] for l in leak]); ax.grid(axis='x', visible=False)
ax.set_ylim(0.5, 1.02); ax.set_ylabel('ROC-AUC'); ax.yaxis.set_major_formatter(virgul)
fig.savefig('figures/sekil10_sizinti.png'); plt.close(fig)

json.dump(out, open('results/best_model.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != 'shap_top'}, indent=1, default=float))
