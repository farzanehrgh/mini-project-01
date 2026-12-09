# 10. Mandatory Experiment 1: Effect of Scaling

The goal is to understand how feature scaling affects model performance.


At minimum, perform this experiment with KNN:

| Model | Scaling | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| KNN | Without Scaling | 1.000 | 0.021 | 0.041 |
| KNN | With Scaling | 0.956 | 0.684 | 0.798 |


- Why is KNN sensitive to scaling?
- Why is Decision Tree less sensitive?



# 11. Mandatory Experiment 2: Hyperparameter Analysis

Perform at least one hyperparameter experiment.

Choose one: I did both options.
## Option 1: KNN

Compare:

| Parameter Value | Precision | Recall | F1 |
|---:|---:|---:|---:|
| K = 1 | 0.829 | 0.716 | 0.768 |
| K = 5 | 0.956 | 0.684 | 0.798 |
| K = 20 | 0.915 | 0.684 | 0.783 |
## Option 2: Decision Tree

Compare:

| Parameter Value | Precision | Recall | F1 (test) | F1 (train) |
|---:|---:|---:|---:|---:|
| max_depth = 2 | 0.835 | 0.695 | 0.759 | 0.782 |
| max_depth = 5 | 0.882 | 0.705 | 0.784 | 0.875 |
| max_depth = 10 | 0.892 | 0.695 | 0.781 | 0.928 |
| max_depth = None | 0.720 | 0.705 | 0.713 | 1.000 |



- Did overfitting occur?
- Which value provides the best balance?


# 12. Mandatory Experiment 3: Impact of Classification Threshold

Most classification models use a default decision threshold of 0.5.

Investigate how changing the classification threshold affects fraud detection.

| Model | Threshold | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3 | 0.836 | 0.642 | 0.726 | 12 | 34 |
| Logistic Regression | 0.5 | 0.846 | 0.579 | 0.688 | 10 | 40 |
| Logistic Regression | 0.7 | 0.845 | 0.516 | 0.641 | 9 | 46 |
| KNN (K=5) | 0.3 | 0.911 | 0.758 | 0.828 | 7 | 23 |
| KNN (K=5) | 0.5 | 0.956 | 0.684 | 0.798 | 3 | 30 |
| KNN (K=5) | 0.7 | 0.984 | 0.632 | 0.769 | 1 | 35 |
| Decision Tree | 0.3 / 0.5 / 0.7 | 0.720 | 0.705 | 0.713 | 26 | 28 |


- What happens to Recall when the threshold decreases?
- What happens to Precision?
- Which threshold would you recommend for a fraud detection system?
- What trade-off does your chosen threshold create?
- ------