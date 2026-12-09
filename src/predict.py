import json
import sys
from pathlib import Path
import joblib
import pandas as pd

#fraud_detection.ipynb

project_dir=Path(__file__).resolve().parent.parent
THRESHOLD=0.3

def predict(data):
    scaler = joblib.load(project_dir /"models"/"scaler.pkl")
    model = joblib.load(project_dir /"models"/"model.pkl")

    df=pd.DataFrame([data])
    df=df[scaler.feature_names_in_]

    X_scaled = scaler.transform(df)
    probability = model.predict_proba(X_scaled)[0, 1]


    class_id = int(probability >= THRESHOLD)

    return {
        "prediction": "Fraud" if class_id == 1 else "Legitimate",
        "class_id": class_id,
        "probability": round(float(probability), 4),
        "threshold": THRESHOLD,
        "status": "success",
    }

#output.json
if __name__ == "__main__":
    
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else project_dir / "input.json"

    try:
        with open(input_path) as f:
            data = json.load(f)
        result = predict(data)
    except Exception as error:
        result = {"status": "error", "message": str(error)}

    print(json.dumps(result, indent=2))

    with open(project_dir / "output.json", "w") as f:
        json.dump(result, f, indent=2)