# Network Intrusion Detection System (IDS)
### Logistic Regression vs XGBoost on NSL-KDD

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A binary network intrusion detection system trained and evaluated on the
**NSL-KDD** dataset. Two classifiers are implemented and benchmarked:
Logistic Regression as a linear baseline and XGBoost as the primary model.

The project includes a full evaluation pipeline (confusion matrices, ROC
curves, comparison table) and a reusable inference engine that classifies
live traffic samples using both models simultaneously.

---

## Results

| Metric    | Logistic Regression | XGBoost    |
|-----------|---------------------|------------|
| Accuracy  | 0.9458              | **0.9979** |
| F1-Score  | 0.9458              | **0.9979** |
| Precision | 0.9458              | **0.9979** |
| Recall    | 0.9458              | **0.9979** |
| AUC       | 0.9790              | **0.9999** |

Evaluated on a stratified held-out test set of **25,195 samples**
(20% of the full training dataset, unseen during model fitting).

XGBoost misclassifies only **53 samples** out of 25,195.
Logistic Regression misclassifies **1,373 samples**.

![Evaluation](evaluation/full_evaluation.png)

---

## Why XGBoost Outperforms Logistic Regression

Logistic Regression assumes a **linear decision boundary**. Network
intrusion patterns involve non-linear feature interactions — for example,
a DoS attack is characterised by a simultaneous combination of:

- `serror_rate = 1.0` (100% SYN errors)
- `count = 511` (maximum connection attempts)
- `dst_bytes = 0` (no data returned)

None of these features alone is a reliable signal; it is their
combination that defines the attack. Logistic Regression cannot
capture this interaction without manual feature engineering.

XGBoost builds an ensemble of decision trees that learn these
interactions automatically, achieving near-perfect detection
across all four NSL-KDD attack categories (DoS, Probe, R2L, U2R).

The feature importance chart confirms this: the strongest predictors
(`src_bytes`, `dst_bytes`, `dst_host_srv_count`, `duration`) are
continuous variables with highly non-linear relationships to the
attack label.

![Feature Importance](evaluation/feature_importance.png)

---

## Dataset

**NSL-KDD** — an improved version of the KDD Cup 1999 dataset.

| Property | Value |
|---|---|
| Training samples | 125,973 |
| Test samples (held-out) | 25,195 |
| Features used | 38 numeric |
| Attack rate | 46.5% |
| Attack categories | DoS, Probe, R2L, U2R |

Improvements over the original KDD Cup 99 dataset:
- Duplicate records removed (eliminates classifier bias toward frequent samples)
- Difficulty levels balanced across train and test splits
- No redundant records in the test set

Download: https://www.unb.ca/cic/datasets/nsl.html  
Place files at `DATA/raw/KDDTrain+.txt` and `DATA/raw/KDDTest+.txt`

---

## Project Structure

```
AI-IDS/
│
├── DATA/
│   └── raw/
│       ├── KDDTrain+.txt          # training split (download separately)
│       └── KDDTest+.txt           # test split    (download separately)
│
├── models/                        # saved artifacts (auto-created on training)
│   ├── logistic_model.pkl
│   ├── xgboost_model.pkl
│   └── scaler.pkl
│
├── evaluation/                    # generated plots (auto-created)
│   ├── full_evaluation.png        # confusion matrices + ROC + comparison table
│   └── feature_importance.png    # top 15 XGBoost features by weight
│
├── load_data.py      # dataset loader — assigns NSL-KDD column names
├── encode_data.py    # feature selection and binary label encoding
├── model_saver.py    # artifact persistence (save / load helpers)
├── train_test.py     # Logistic Regression training pipeline
├── train_xgboost.py  # XGBoost training pipeline
├── evaluate.py       # full evaluation and plot generation
├── predict.py        # live inference engine with real attack scenarios
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/mhmmadjavad/AI-Network-IDS.git
cd AI-Network-IDS

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NSL-KDD and place files in DATA/raw/

# 5. Train both models
python train_test.py
python train_xgboost.py

# 6. Run full evaluation — generates plots in evaluation/
python evaluate.py

# 7. Run live inference on attack scenarios
python predict.py
```

---

## Inference Engine

`predict.py` exposes a reusable `IDSPredictor` class that accepts any
partial feature dictionary and classifies the traffic sample using both
models simultaneously.

```python
from predict import IDSPredictor

ids = IDSPredictor()

# DoS — Neptune SYN flood
result = ids.predict({
    "duration": 0, "src_bytes": 0, "dst_bytes": 0,
    "count": 511, "srv_count": 511,
    "serror_rate": 1.0, "srv_serror_rate": 1.0,
    "dst_host_count": 255, "dst_host_serror_rate": 1.0,
    "logged_in": 0
})

# {
#   'Logistic Regression': {'label': 'ATTACK', 'confidence': 1.00},
#   'XGBoost':             {'label': 'ATTACK', 'confidence': 1.00}
# }
```

Any feature not provided defaults to `0.0` (idle network baseline).
Scenarios are derived from real NSL-KDD sample distributions —
see inline comments in `predict.py` for references.

---

## References

- Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. (2009).
  *A Detailed Analysis of the KDD CUP 99 Data Set.*
  Proceedings of the IEEE Symposium on Computational Intelligence
  for Security and Defense Applications (CISDA).

- Chen, T., & Guestrin, C. (2016).
  *XGBoost: A Scalable Tree Boosting System.*
  Proceedings of the 22nd ACM SIGKDD International Conference
  on Knowledge Discovery and Data Mining.

---

## License

MIT — free to use, modify, and distribute.
