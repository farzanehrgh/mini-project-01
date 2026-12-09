from pathlib import Path
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,confusion_matrix)


from data_prep import prepare_data

#fraud_detection.ipynb

project_dir = Path(__file__).resolve().parent.parent
FINAL_THRESHOLD = 0.3

def evaluate(name, y_test, y_pred):
    print(name)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1       :", f1_score(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print()


def train_models():
    X_train, X_test, y_train, y_test = prepare_data()

    # Logistic Regression
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    evaluate("Logistic Regression", y_test, lr_model.predict(X_test))

    # KNN 
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train, y_train)
    knn_proba = knn_model.predict_proba(X_test)[:, 1]
    evaluate("KNN (K=5), threshold 0.5", y_test, (knn_proba >= 0.5).astype(int))

    # Decision Tree 
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    evaluate("Decision Tree", y_test, dt_model.predict(X_test))

    # final thereshold
    final_pred = (knn_proba >= FINAL_THRESHOLD).astype(int)
    evaluate(f"FINAL MODEL: KNN (K=5), threshold {FINAL_THRESHOLD}", y_test, final_pred)

    # save pkl--->binary
    (project_dir / "models").mkdir(exist_ok=True)
    joblib.dump(knn_model, project_dir / "models" / "model.pkl")
    print("Final model saved to models/model.pkl !")


if __name__ == "__main__":
    train_models()