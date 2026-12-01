# Network Traffic Classification with Machine Learning

Supervised ML that classifies network flows as **benign or one of 9 attack types**: DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Backdoor, Analysis and Worms.

Built for the IT7009 *Artificial Intelligence* practical project at Bahrain Polytechnic (2025).

## Results

21,185 flows · 75 features after cleaning · 80/20 stratified split

| Model | Accuracy | Precision | Recall | F1 (weighted) |
|---|---|---|---|---|
| **Random Forest** (300 trees) | **82.3%** | 82.0% | 82.3% | **81.8%** |
| SVM (RBF kernel) | 60.9% | 60.0% | 60.9% | 58.7% |

- Random Forest separates benign traffic almost perfectly (F1 0.99) and does well on Shellcode, Fuzzers, Generic and Reconnaissance.
- The hardest pair is **DoS vs Exploits**: they get confused with each other the most, because their flow statistics overlap.
- The small classes (Worms, Backdoor, Analysis) have fewer than 500 samples each, which drags recall down. SVM misses them almost completely.

![Random Forest confusion matrix](results/confusion_random_forest.png)

**Most important features (Random Forest):** destination port, backward packets/s, max forward packet length, total forward bytes, and whether the destination port is well-known (0–1023).

## Pipeline

1. **Data preparation:** strip column names, remove duplicates, sanity-check for negative durations and ports
2. **Feature engineering:**
   - extract hour, day and month from the timestamp
   - bucket ports into well-known, registered and dynamic
   - turn `inf` into NaN, then fill with the median
   - drop constant columns
   - drop identifiers (Flow ID, IPs, timestamp) so the model learns behaviour, not hosts
3. **Models:** scikit-learn `Pipeline` with `StandardScaler` and `OneHotEncoder`, feeding Random Forest or SVM
4. **Evaluation:** accuracy, precision, recall, F1 (weighted for class imbalance) and confusion matrices
5. **Interpretability:** Random Forest feature importance

## Usage

```bash
pip install -r requirements.txt
python3 network_traffic_classifier.py --data dataset.csv --out results/
```

The dataset was provided by the course and isn't included here. Any CICFlowMeter-style CSV with a `Label` column will work.

## What I'd improve
- Class weighting or SMOTE for the rare classes (Worms, Backdoor, Analysis)
- Hyperparameter tuning (grid or random search) and cross-validation
- Try gradient boosting (XGBoost / LightGBM)

---
*Originally a Google Colab notebook, refactored into a standalone script.*
