# Super AI Season 6 — Heart Disease Prediction ❤️

**Binary Classification: ทำนายความเสี่ยงโรคหัวใจ**  
LightGBM + SMOTE + Threshold Tuning เพื่อ maximize F2-score

---

## 🧠 Pipeline Overview

```
Raw Data (train/test CSV)
  ↓
Step 1: EDA — Missing values, Class imbalance
  ↓
Step 2: Feature Encoding
       Binary → map(Yes=1, No=0)
       Ordinal → OrdinalEncoder
       Continuous → StandardScaler
  ↓
Step 3: SMOTE (แก้ class imbalance)
  ↓
Step 4: LightGBM + StratifiedKFold (5-fold)
  ↓
Step 5: OOF Threshold Tuning → Best F2-score
  ↓
Step 6: submission.csv
```

---

## 🔑 เทคนิคสำคัญ

| เทคนิค | รายละเอียด |
|---|---|
| **LightGBM** | Gradient boosting ที่เร็วและแม่นยำสำหรับ tabular data |
| **SMOTE** | Synthetic oversampling แก้ปัญหา class imbalance |
| **StratifiedKFold** | รักษาสัดส่วน positive/negative ทุก fold |
| **OOF Threshold Tuning** | หา threshold ที่ให้ F2-score สูงสุดจาก OOF prediction |
| **Missing Flag** | เพิ่ม feature บอกว่าค่านั้นหายไปหรือเปล่า |
| **F2-score metric** | Recall สำคัญกว่า Precision (β=2) สำหรับโรคหัวใจ |

---

## ⚙️ Config หลัก

```python
# Feature groups
BINARY_COLS  = ['High Blood Pressure', ...]   # Yes/No → 0/1
ORDINAL_COLS = ['General Health', ...]         # OrdinalEncoder
CONT_COLS    = ['Body Mass Index', ...]        # StandardScaler

# Threshold tuning
beta          = 2       # F2-score (recall-weighted)
search_range  = (0.05, 0.95, step=0.005)
```

---

## 📁 โครงสร้างไฟล์

```
HeartDisease/
├── notebooks/
│   └── heart_disease_600372.ipynb   # main pipeline
├── data/
│   └── (วางไฟล์ dataset จาก Kaggle ที่นี่)
│       ├── train.csv
│       ├── test.csv
│       └── sample_submission.csv
├── src/
├── requirements.txt
└── .gitignore
```

---

## 🚀 วิธีรัน

```bash
pip install -r requirements.txt
```

1. วาง dataset ใน Google Drive → `MyDrive/Heart_Disease/`
2. Mount Drive แล้วรัน Step 1 → 8
3. ผลลัพธ์จะอยู่ที่ `submission.csv`

---

## 📊 Metric

- **F2-score** (β=2) — ให้น้ำหนัก Recall มากกว่า Precision
- เหมาะกับงาน medical prediction ที่ false negative มีต้นทุนสูง

---

## 🛠️ Libraries

`lightgbm` · `imbalanced-learn` · `xgboost` · `pandas` · `numpy` · `scikit-learn` · `seaborn`

---

*Super AI Engineer Season 6 — Heart Disease Prediction (Data Science Track)*
