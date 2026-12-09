
# Credit Card Fraud Detection Pipeline

This project builds a machine learning pipeline that finds fraudulent credit
card transactions. It covers data preparation, training and testing models,
three experiments, and a script that takes one transaction as JSON and gives
back the result as JSON.

**Final model:** KNN (K=5) with scaled features and a threshold of 0.3.
On the test set it finds 72 of 95 fraud cases (Recall 0.758), with Precision
0.911 and F1 0.828. It gives only 7 false alarms out of 56,651 normal
transactions.

All result tables are also in [`reports/experiments.md`](reports/experiments.md).

---

## 1. Problem Description

### Business scenario
Credit card fraud is a big problem for banks. A bank wants a system that
checks every transaction and gives a warning when it looks like fraud. There
are two kinds of mistakes:
- If we miss a real fraud, the bank loses money and the customer loses trust.
- If we give a false alarm, a normal customer may be blocked, or a person has
  to check the case.

### Objective
Predict if a transaction is fraud (class 1) or normal (class 0).

The main difficulty is **class imbalance**: only about 0.17% of transactions
are fraud. Because of this, Accuracy is not a good metric. I compare models
with Precision, Recall, F1-score and the confusion matrix.

### Dataset
- **Source:** [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Transactions of European cardholders: 284,807 rows, 492 of them fraud.
- Features: `Time`, `Amount` and `V1` to `V28` (V1 to V28 are anonymous numbers,
  we do not know what they mean.
-  Target: `Class` (0 = Legitimate transaction, 1 = fraud).
- The data file is **not in this repository** because it is too big for
  GitHub. So I downloaded it from Kaggle.
---

## 2. Data Analysis

### Dataset statistics

| Item | Raw data | After removing duplicates |
|---|---:|---:|
| Rows | 284,807 | 283,726 |
| Columns | 31 (30 features + `Class`) | 31 |
| Normal (class 0) | 284,315 | 283,253 |
| Fraud (class 1) | 492 | 473 |
| Fraud ratio | 0.173% | 0.167% |


### Features

| Feature | Description |
|---|---|
| `Time` | Seconds  |
| `V1` to `V28` | Anonymous features  |
| `Amount` | Transaction amount  |
| `Class` | Target (0 = normal, 1 = fraud) |

All features are numbers, so no encoder is needed. The features have very
different sizes: `Time` and `Amount` are much bigger than `V1` to `V28`.
This is important for KNN.

### Missing values
There are no missing values (`df.isnull().sum().sum()` is 0).

(fraud_detection.ipynb)
### Duplicates
1,081 duplicate rows (1,062 normal and 19 fraud). 

I removed
them **before** splitting the data.(df = df.drop_duplicates())

(fraud_detection.ipynb)

### Preprocessing
- train/test split (80/20), with`random_state=42`and stratified(imbalanced): 
- 226,980 train
and 56,746 test . The fraud ratio is about 0.167% in both becase of stratify=y.
- `StandardScaler` was fitted on the training set only, and then used on the
  test set. This avoids data leakage.

---

## 3. Initial Hypothesis

I wrote before training the models.

**1. Which model do you expect to perform best for fraud detection? Why??**


I expect the Decision Tree to have the best Recall or better than logistic regression, because fraud patterns are
probably not linear and a tree can find them. But I expect it to overfit.


Logistic Regression should be a stable baseline with high Precision and lower
Recall. 

KNN should be good after scaling, but slow.

**2.Which metric is more important for this problem: Precision, Recall, or F1-score? Why?
**


Recall, because a missed fraud costs money and trust. 

**3. What do you expect to happen if the model predicts all transactions as legitimate?**


Accuracy would be about 99.8%, but Recall for fraud would be 0%. 
Accuracy is misleading here.

**4. Do you expect feature scaling to significantly affect KNN performance?**


KNN uses distances, and `Time` and `Amount` are much bigger than
`V1` to `V28`, so without scaling they control the distance.

**5. Do you expect the Decision Tree to overfit? Why?**


Yes, if the depth is not limited, because an unlimited tree can memorize the train data.

I will check in section 9.

---

## 4. Model Comparison

### Test set (threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.99912 | 0.846 | 0.579 | 0.688 | 10 | 40 |
| KNN (K=5) | 0.99942 | 0.956 | 0.684 | 0.798 | 3 | 30 |
| Decision Tree (no depth) | 0.99905 | 0.720 | 0.705 | 0.713 | 26 | 28 |
| *Baseline: always "normal"* | *0.99833* | *0* | *0* | *0* | *0* | *95* |

(FP = false alarms, FN = missed frauds.)

 Accuracy is almost the same for all
rows, even for the useless baseline. So Accuracy cannot help us choose a
model.

### 5-fold stratified cross-validation (training set only)
Scaling was done inside a pipeline, so in each fold the scaler learned only
from that fold's training part.

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.855 | 0.611 | 0.710 |
| KNN (K=5) | 0.919 | 0.783 | 0.845 |
| Decision Tree (no depth limit) | 0.745 | 0.751 | 0.747 |

### What the results show
- KNN is the best on all three metrics in cross-validation. The order by F1
  (KNN, then Decision Tree, then Logistic Regression) is the same on the test
  set. So the result is not just luck from one split.
- Logistic Regression is careful: its alerts are mostly right (high
  Precision), but it misses many frauds (low Recall). A linear model cannot
  find the more complex fraud patterns.
- The Decision Tree has similar Precision and Recall, both low, and it
  overfits.
- The numbers in the test set and in cross-validation are not the same,
  because the test set has only 95 fraud cases. A few cases change Recall by
  several percent.

---

## 5. Experiment 1: Effect of Scaling (KNN, K=5)

| Model | Scaling | Precision | Recall | F1 | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| KNN | Without | 1.000 | 0.021 | 0.041 | 0 | 93 |
| KNN | With | 0.956 | 0.684 | 0.798 | 3 | 30 |

Without scaling, KNN found only 2 of 95 frauds. Its Accuracy (0.99836) is
almost the same as the "always normal" baseline. Its Precision of 1.0 is
misleading, because the model said "fraud" only two times.

**Why is KNN sensitive to scaling?** KNN decides by distance. `Time` (up to
about 172,000) and `Amount` (up to about 25,000) are much bigger than
`V1` to `V28` (about -5 to +5). So the distance is almost only made of `Time`
and `Amount`, and the useful V features are almost ignored.

**Why is the Decision Tree less sensitive?** A tree looks at one feature at a
time and asks a question like "is this value bigger than a number?". Scaling
does not change the order of the values, so the best questions stay the
same. A tree also never compares one feature with another.so scaling is not important for this model.

---

## 6. Experiment 2: Hyperparameter Analysis

### KNN: number of neighbors (K)

| K | Precision | Recall | F1 | FP | FN |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.829 | 0.716 | 0.768 | 14 | 27 |
| 5 | 0.956 | 0.684 | 0.798 | 3 | 30 |
| 20 | 0.915 | 0.684 | 0.783 | 6 | 30 |

K=5 has the best F1 and the fewest false alarms 3.

 K=1 finds 3 more frauds but
gives 14 false alarms, because it trusts only one neighbor and reacts to
noise.
 

K=20 is smoother but not better.

### Decision Tree: max_depth

| max_depth | Precision | Recall | F1 (test) | F1 (train) |
|---:|---:|---:|---:|---:|
| 2 | 0.835 | 0.695 | 0.759 | 0.782 |
| 5 | 0.882 | 0.705 | 0.784 | 0.875 |
| 10 | 0.892 | 0.695 | 0.781 | 0.928 |
| None | 0.720 | 0.705 | 0.713 | 1.000 |

**Overfitting happened.** 

When the depth gets bigger, F1 on the training data
goes up to 1.0 (the tree memorized the training). 

But F1 on the
test data does not improve after depth 5, and it gets worse for the tree
with no limit.

 Depth 2 is too simple. The best is **max_depth = 5**.


---

## 7. Experiment 3: Classification Threshold

A model gives each transaction a fraud probability between 0 and 1.

 The
threshold is the cut-off: if the probability is at least the threshold, we
flag the transaction as fraud. 

The default is 0.5. we only changed the cut-off and looked at the results.

| Model | Threshold | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3 | 0.836 | 0.642 | 0.726 | 12 | 34 |
| Logistic Regression | 0.5 | 0.846 | 0.579 | 0.688 | 10 | 40 |
| Logistic Regression | 0.7 | 0.845 | 0.516 | 0.641 | 9 | 46 |
| KNN (K=5) | 0.3 | 0.911 | 0.758 | 0.828 | 7 | 23 |
| KNN (K=5) | 0.5 | 0.956 | 0.684 | 0.798 | 3 | 30 |
| KNN (K=5) | 0.7 | 0.984 | 0.632 | 0.769 | 1 | 35 |
| Decision Tree | 0.3 / 0.5 / 0.7 | 0.720 | 0.705 | 0.713 | 26 | 28 |

-The test set has 95 fraud transactions and 56,651 legitimate ones.

### What happens when the threshold goes down?
- **Recall goes up** and **Precision goes down.** The model flags more
  transactions, so it catches more fraud but also gives more false alarms.
  For KNN, going from 0.7 to 0.3 reduced missed frauds from 35 to 23 and
  increased false alarms from 1 to 7.
- We cannot improve both at the same time. It is like the sensitivity of an
  alarm: a more sensitive alarm catches more thieves but also rings more
  often for no reason.

### Other models
- **Logistic Regression** shows the same pattern, but even at 0.3 it is weaker
  than KNN at 0.7. A threshold cannot fix a weaker model.
- **Decision Tree** did not change. A tree with no depth limit gives almost
  only 0 or 1 as probability, so no threshold in between changes its decisions.
- **KNN (K=5)** gives probabilities in steps of 0.2, so thresholds 0.3 / 0.5 /
  0.7 mean at least 2 / 3 / 4 fraud neighbors out of 5.

### Recommendation
KNN with threshold **0.3**: the best F1 (0.828) and Recall (0.758). Compared
with 0.5, it finds 7 more frauds and gives only 4 more false alarms. Missing
a fraud costs more than checking a normal transaction. If reviews are
expensive, 0.5 is safer.


## 8. Final Model Selection

**Selected: KNN (K=5), scaled features, threshold 0.3.**

| Precision | Recall | F1 | Accuracy | FP | FN |
|---:|---:|---:|---:|---:|---:|
| 0.911 | 0.758 | 0.828 | 0.99947 | 7 | 23 |

### Why KNN?
- It has the best cross-validation results on all three metrics, and the same
  order on the test set.
- Logistic Regression misses too many frauds (40 of 95 at threshold 0.5,
  compared with 30 for KNN).
- The Decision Tree overfits (F1 of 1.0 on training data and about 0.71 on
  test data), gives the most false alarms (26), and the threshold cannot
  improve it.

### Why scaling, K=5 and threshold 0.3?
- Scaling is needed: without it KNN found only 2 of 95 frauds.
- K=5 had the best F1 among K = 1, 5 and 20.
- Threshold 0.3 raises Recall from 0.684 to 0.758 and F1 from 0.798 to 0.828.
  The price is 4 more false alarms.

### Business meaning
On the test set (56,746 transactions) the system gives 79 alerts: 72 are real
frauds and 7 are false alarms. This is about 1 false alarm for every 8,000
normal transactions. It misses 23 of the 95 frauds. It
depends on the costs. If checking an alert is cheap compared with the loss
from one missed fraud, a low threshold like 0.3 is right. If checking is
expensive, 0.5 is safer (3 false alarms, 30 missed frauds).

### Class imbalance
Only 0.17% of transactions are fraud, so Accuracy is about 0.999 for every
model and tells us almost nothing. I chose the model with Precision, Recall,
F1 and the confusion matrix, and I used a stratified split and stratified
cross-validation.

### Limits
- **KNN is slower and bigger.** It keeps the whole training set and compares
  each new transaction with all of it. So prediction is slower and
  `model.pkl` is bigger than for the other models.
- **I chose the threshold on the test set.** The test set has only 95 frauds.
  It is cleaner to choose the threshold with cross-validation or a separate
  validation set. The differences are small, so they show a trend, not exact
  values.
- No encoder (`encoder.pkl`) is needed, because all features are numbers.

---

## 9. Checking Hypothesis After Training

| My guess | Result |
|---|---|
| Decision Tree has the best Recall | **Wrong.** KNN had a higher Recall in cross-validation (0.783 vs 0.751). On the test set they were close (0.684 vs 0.70 |
| Logistic Regression: high Precision, lower Recall | **Correct** (0.846 and 0.579) |
| Decision Tree overfits | **Correct** (F1 1.0 on training data, 0.71 on test data) |
| KNN is good after scaling | **Correct, and even better than I expected:** it was the best model |
| "Always normal" gives high Accuracy but finds no fraud | **Correct:** Accuracy 0.99833, Recall 0 |
| Scaling changes KNN a lot | **Correct:** F1 went from 0.041 to 0.798 |


##  Reflection

**1. Why is Accuracy a misleading metric for this dataset?**


Only 0.17% of the transactions are fraud. A model that says "normal" for
everything gets 99.83% Accuracy and finds no fraud. 

In my experiments, KNN
without scaling had 99.84% Accuracy but found only 2 of 95 frauds. 

All models
had about 99.9% Accuracy, but their Recall was between 0.58 and 0.70.


Precision, Recall and F1 for the fraud class show what the model really does. they are more useful.

__________________________________________________________________________

**2. What is the trade-off between finding more frauds and giving more false
alarms?**


When the threshold goes down, the model marks more transactions as fraud.
Recall goes up (fewer missed frauds), but Precision goes down (more false
alarms).

 For KNN, threshold 0.3 missed 23 frauds with 7 false alarms, and
threshold 0.7 missed 35 frauds with 1 false alarm. 

The best choice depends on
how expensive a missed fraud is compared with checking or blocking a normal
transaction.

________________________________________________________________________

**3. If I had one more week, what would I improve?**
1.more example for testing because we had only 95 fraud in test set.

2.testing all theresholds not only 3.

3.try more ways to handle imbalance