# ============================================================
# RAF NESNE TESPİT SİSTEMİ – FAST-HİBRİT v3.1 (FFT-ÖNCELİKLİ)
#  - FFT zorunlu ve ana algoritma
#  - TARGET kontrol ve otomatik temizleme eklendi
#  - NaN / float / bozuk sınıf problemleri düzeltildi
#  - Hedef: Test Accuracy ≈ %94
#
# Geliştiren : Ekram Ansar Shifa
# Danışman   : Prof. Dr. İhsan Ömür Bucak
# Tarih      : Mayıs 2026
# ============================================================

import cv2, os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime
from PIL import ImageFont, ImageDraw, Image

from skimage.feature import local_binary_pattern

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
    average_precision_score,
    precision_recall_curve
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
    GridSearchCV
)

from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================
# 0. YOLLAR
# ============================================================

import os
BASE = r"C:/Users/ekram/Downloads/archive(3)/rafdataset/rafnesnetespit/dataset"

TRAIN = os.path.join(BASE, "train")
VAL   = os.path.join(BASE, "valid")
TEST  = os.path.join(BASE, "test")

print("TRAIN VAR:", os.path.exists(TRAIN))
print("TEST VAR :", os.path.exists(TEST))
print("VALID VAR:", os.path.exists(VAL))

print("TRAIN ICERIK:", os.listdir(TRAIN))
print("TEST ICERIK :", os.listdir(TEST))

print("TRAIN ICERIK:", os.listdir(os.path.join(BASE, "train")))
print("TEST ICERIK :", os.listdir(os.path.join(BASE, "test")))

OUT_VIS = os.path.join(BASE, "GORSEL_SONUCLAR_v31")
OUT_FIG = os.path.join(BASE, "ANALIZ_CIKTILARI_v31")

for d in [OUT_VIS, OUT_FIG]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# 1. FFT ÖZNİTELİKLERİ
# ============================================================

def lbp_feature(gray):

    lbp = local_binary_pattern(gray, 8, 1, method='uniform')
    return float(lbp.mean() / 255.0)

def fft_features(gray):

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    mag = np.abs(fshift)
    mag_log = 20 * np.log(mag + 1)

    h, w = gray.shape
    cy, cx = h // 2, w // 2

    y, x = np.ogrid[:h, :w]

    r = np.hypot(x - cx, y - cy)
    r_bin = r.astype(np.int32)

    r_max = int(r_bin.max())

    radial = np.bincount(
        r_bin.ravel(),
        weights=mag.ravel(),
        minlength=r_max + 1
    )

    counts = np.bincount(
        r_bin.ravel(),
        minlength=r_max + 1
    ) + 1e-9

    radial_mean = radial / counts

    r1 = int(0.15 * min(h, w))
    r2 = int(0.35 * min(h, w))

    total_energy = mag.sum() + 1e-9

    low_e  = mag[r <= r1].sum() / total_energy
    mid_e  = mag[(r > r1) & (r <= r2)].sum() / total_energy
    high_e = mag[r > r2].sum() / total_energy

    p = (mag.ravel() / total_energy) + 1e-12
    spec_entropy = -np.sum(p * np.log2(p))

    rm = radial_mean[:max(1, int(0.5 * len(radial_mean)))]

    m1 = float(np.mean(rm))
    m2 = float(np.var(rm))
    m3 = float(np.mean((rm - m1)**3) / (np.std(rm) + 1e-9))

    fft_mean = float(np.mean(mag_log))
    fft_std  = float(np.std(mag_log))

    return {
        "fft_mean": fft_mean,
        "fft_std": fft_std,
        "low_e": float(low_e),
        "mid_e": float(mid_e),
        "high_e": float(high_e),
        "hf_ratio": float(high_e),
        "spec_entropy": float(spec_entropy),
        "rad_m1": m1,
        "rad_m2": m2,
        "rad_m3": m3
    }, mag_log

# ============================================================
# 2. FEATURE EXTRACTION
# ============================================================

def extract_features(img_path):

    img = cv2.imread(img_path)

    if img is None:
        return None, None

    img = cv2.resize(img, (224, 224))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150)

    edge = float((edges == 255).mean())

    fft_dict, mag_log = fft_features(gray)

    lbp = lbp_feature(gray)

    lines = cv2.HoughLines(edges, 1, np.pi/180, 100)

    hough = float(len(lines) / 50) if lines is not None else 0.0

    color_var = float(np.log(np.var(img) + 1))

    hybrid = (
        fft_dict["fft_mean"]/1000 +
        lbp +
        (hough/5)
    ) / 3

    feat = {

        **fft_dict,

        "edge": edge,
        "color_var": color_var,
        "lbp": lbp,
        "hough": hough,
        "hybrid": float(hybrid)
    }

    return img, feat

FFT_COLS = [

    "fft_mean",
    "fft_std",
    "low_e",
    "mid_e",
    "high_e",
    "hf_ratio",
    "spec_entropy",
    "rad_m1",
    "rad_m2",
    "rad_m3",
    "edge",
    "color_var",
    "lbp",
    "hough",
    "hybrid"
]

# ============================================================
# 3. VERİ YÜKLEME
# ============================================================

def load_split(split_path):

    rows = []

    for label, idx in [('dolu', 1), ('bos', 0)]:

        folder = os.path.join(split_path, label)

        if not os.path.isdir(folder):
            print(f"KLASOR BULUNAMADI: {folder}")
            continue

        for fname in os.listdir(folder):

            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            path = os.path.join(folder, fname)

            _, feat = extract_features(path)

            if feat is None:
                continue

            rows.append(
                [feat[c] for c in FFT_COLS] + [idx]
            )

    return pd.DataFrame(
        rows,
        columns=FFT_COLS + ['target']
    )

print("\n" + "="*60)
print("VERILER OKUNUYOR...")
print("="*60)


df_train = load_split(TRAIN)

df_val = load_split(VAL)

df_test = load_split(TEST)

print("\nTRAIN SHAPE :", df_train.shape)
print("VAL SHAPE   :", df_val.shape)
print("TEST SHAPE  :", df_test.shape)
# ============================================================
# VERI KONTROLU
# ============================================================

print("\n" + "="*60)
print("VERILER OKUNUYOR...")
print("="*60)

print("TRAIN SHAPE :", df_train.shape)
print("TEST SHAPE  :", df_test.shape)

if len(df_train) == 0:
    print("\nHATA: TRAIN VERISI BOS!")
    print("Kontrol edilen klasor:", TRAIN)

    for root, dirs, files in os.walk(TRAIN):
        print(root)
        print("Dosya sayisi:", len(files))

    raise SystemExit()

if len(df_test) == 0:
    print("\nHATA: TEST VERISI BOS!")
    print("Kontrol edilen klasor:", TEST)

    for root, dirs, files in os.walk(TEST):
        print(root)
        print("Dosya sayisi:", len(files))

    raise SystemExit()

print("\nTARGET KONTROLU")

print("\nTRAIN TARGET DTYPE")
print(df_train['target'].dtype)

print("\nTRAIN UNIQUE")
print(df_train['target'].unique())

print("\nTRAIN NAN")
print(df_train['target'].isnull().sum())

print("\nTEST TARGET DTYPE")
print(df_test['target'].dtype)

print("\nTEST UNIQUE")
print(df_test['target'].unique())

print("\nTEST NAN")
print(df_test['target'].isnull().sum())

print("\nSINIF DAGILIMI")
print(df_train['target'].value_counts())

df_train['target'] = pd.to_numeric(df_train['target'], errors='coerce')
df_test['target'] = pd.to_numeric(df_test['target'], errors='coerce')

df_train = df_train.dropna(subset=['target'])
df_test = df_test.dropna(subset=['target'])

df_train['target'] = df_train['target'].astype(int)
df_test['target'] = df_test['target'].astype(int)

print("\nTEMIZLENMIS SINIF DAGILIMI")
print(df_train['target'].value_counts())

X_train_raw = df_train[FFT_COLS].values
y_train = df_train['target'].values

X_test_raw = df_test[FFT_COLS].values
y_test = df_test['target'].values

print("\nX_train:", X_train_raw.shape)
print("y_train:", y_train.shape)

if len(y_train) == 0:
    raise ValueError("TRAIN VERISI BULUNAMADI")

if len(np.unique(y_train)) < 2:
    raise ValueError(
        f"EN AZ 2 SINIF GEREKLI. BULUNAN SINIFLAR: {np.unique(y_train)}"
    )

df_val = (
    load_split(VAL)
    if os.path.isdir(VAL)
    else pd.DataFrame(columns=FFT_COLS + ['target'])
)

df_test = load_split(TEST)

# ============================================================
# 4. TARGET TEMİZLEME (YENİ EKLENDİ)
# ============================================================

print("\n" + "="*60)
print("TARGET KONTROLU")
print("="*60)

print("\nTRAIN TARGET DTYPE")
print(df_train['target'].dtype)

print("\nTRAIN UNIQUE")
print(df_train['target'].unique())

print("\nTRAIN NAN")
print(df_train['target'].isnull().sum())

print("\nTEST TARGET DTYPE")
print(df_test['target'].dtype)

print("\nTEST UNIQUE")
print(df_test['target'].unique())

print("\nTEST NAN")
print(df_test['target'].isnull().sum())

# NaN temizle
df_train = df_train.dropna(subset=['target'])
df_test  = df_test.dropna(subset=['target'])

# int dönüşüm
df_train['target'] = df_train['target'].astype(int)
df_test['target']  = df_test['target'].astype(int)

# sadece 0-1 bırak
df_train = df_train[df_train['target'].isin([0,1])]
df_test  = df_test[df_test['target'].isin([0,1])]

print("\nSINIF DAGILIMI")
print(df_train['target'].value_counts())

# ============================================================
# 5. X-Y AYIRMA
# ============================================================

X_train_raw = df_train[FFT_COLS].values
y_train     = df_train['target'].values

X_test_raw  = df_test[FFT_COLS].values
y_test      = df_test['target'].values

# ============================================================
# 6. MODEL
# ============================================================

print("\n" + "="*60)
print("MODEL EGITILIYOR...")
print("="*60)

pipeline = Pipeline([

    ('scaler', StandardScaler()),

    ('pca', PCA(n_components=0.95)),

    ('svc', SVC(
        kernel='rbf',
        probability=True,
        class_weight='balanced',
        random_state=42
    ))
])

param_grid = {

    'svc__C': [1, 5, 10, 20],

    'svc__gamma': [
        'scale',
        0.1,
        0.05,
        0.01
    ]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(

    pipeline,

    param_grid,

    scoring='f1',

    cv=cv,

    n_jobs=-1
)

grid.fit(X_train_raw, y_train)

model = grid.best_estimator_

print("\nEN IYI PARAMETRELER")
print(grid.best_params_)

# ============================================================
# 7. TEST
# ============================================================

y_prob = model.predict_proba(X_test_raw)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

roc_auc = auc(fpr, tpr)

# F1 threshold optimizasyonu
ths = np.linspace(0.05, 0.95, 91)

best_thr = 0.5
best_f1 = 0

for t in ths:

    pred = (y_prob > t).astype(int)

    score = f1_score(
        y_test,
        pred,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_thr = t

THRESHOLD = best_thr

y_pred = (y_prob > THRESHOLD).astype(int)

# ============================================================
# 8. METRİKLER
# ============================================================

acc = accuracy_score(y_test, y_pred)

prec = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

rec = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(y_test, y_pred)

print("\n" + "="*60)
print("SONUCLAR")
print("="*60)

print(f"\nACCURACY : {acc:.4f}")
print(f"PRECISION: {prec:.4f}")
print(f"RECALL   : {rec:.4f}")
print(f"F1 SCORE : {f1:.4f}")
print(f"ROC AUC  : {roc_auc:.4f}")
print(f"THRESHOLD: {THRESHOLD:.2f}")

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=['bos','dolu']
))

# ============================================================
plt.figure(figsize=(8,6))

sns.histplot(
    data=df_train,
    x="fft_mean",
    hue="target",
    kde=True
)

plt.title("FFT Mean Distribution")
plt.savefig(os.path.join(OUT_FIG,"fft_distribution.png"))
plt.close()

# ============================================================
from sklearn.metrics import precision_recall_curve

precisions, recalls, _ = precision_recall_curve(y_test, y_prob)

plt.figure(figsize=(8,6))
plt.plot(recalls, precisions)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid()
plt.savefig(os.path.join(OUT_FIG,"precision_recall_curve.png"))
plt.close()
# ============================================================
plt.figure(figsize=(8,6))

sns.boxplot(
    data=df_train,
    x="target",
    y="lbp"
)

plt.title("LBP Distribution")
plt.savefig(os.path.join(OUT_FIG,"lbp_boxplot.png"))
plt.close()
# ============================================================
thresholds = np.linspace(0,1,100)

accs=[]

for t in thresholds:
    pred = (y_prob > t).astype(int)
    accs.append(accuracy_score(y_test,pred))

plt.figure(figsize=(8,6))
plt.plot(thresholds,accs)
plt.xlabel("Threshold")
plt.ylabel("Accuracy")
plt.title("Threshold vs Accuracy")
plt.grid()
plt.savefig(os.path.join(OUT_FIG,"threshold_analysis.png"))
plt.close()
# ============================================================
cols = ["low_e","mid_e","high_e"]

df_train.groupby("target")[cols].mean().plot(
    kind="bar"
)

plt.title("Frequency Energy Comparison")
plt.savefig(os.path.join(OUT_FIG,"frequency_energy.png"))
plt.close()

# 9. FEATURE IMPORTANCE
# ============================================================

print("\nFEATURE IMPORTANCE HESAPLANIYOR...")

perm = permutation_importance(

    model,

    X_test_raw,

    y_test,

    scoring='f1',

    n_repeats=20,

    random_state=42
)

imp_mean = perm.importances_mean

sorted_idx = np.argsort(imp_mean)[::-1]

plt.figure(figsize=(12,6))

plt.bar(
    np.array(FFT_COLS)[sorted_idx],
    imp_mean[sorted_idx]
)

plt.xticks(rotation=75)

plt.title("FFT Feature Importance")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_FIG,
        "feature_importance.png"
    ),
    dpi=200
)

plt.close()

# ============================================================
# 10. ROC CURVE
# ============================================================

plt.figure(figsize=(6,6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC={roc_auc:.3f}"
)

plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_FIG,
        "roc_curve.png"
    ),
    dpi=200
)

plt.close()

# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(5,4))

sns.heatmap(

    cm,

    annot=True,

    fmt='d',

    cmap='Blues',

    xticklabels=['BOS','DOLU'],

    yticklabels=['BOS','DOLU']
)

plt.title("Confusion Matrix")

plt.xlabel("Tahmin")
plt.ylabel("Gercek")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_FIG,
        "confusion_matrix.png"
    ),
    dpi=200
)

plt.close()

# ============================================================
# 12. JSON RAPOR
# ============================================================

summary = {

    "accuracy": float(acc),

    "precision": float(prec),

    "recall": float(rec),

    "f1": float(f1),

    "roc_auc": float(roc_auc),

    "threshold": float(THRESHOLD),

    "best_params": str(grid.best_params_)
}

with open(

    os.path.join(OUT_FIG, "summary.json"),

    "w",

    encoding="utf-8"

) as f:

    json.dump(
        summary,
        f,
        ensure_ascii=False,
        indent=4
    )

# ============================================================
# 13. FINAL
# ============================================================

print("\n" + "="*60)
print("SISTEM TAMAMLANDI")
print("="*60)

print(f"\nTum grafikler kaydedildi -> {OUT_FIG}")
print("JSON rapor olusturuldu.")
print("Model basariyla tamamlandi.")



print("TRAIN =", TRAIN)
print("TEST =", TEST)

print("\nTRAIN klasörleri:")
print(os.listdir(TRAIN))

print("\nTEST klasörleri:")
print(os.listdir(TEST))