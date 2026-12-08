from matplotlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# آدرس پوشه‌ی اصلی پروژه (یک پوشه بالاتر از src)
project_dir = Path(__file__).resolve().parent.parent

def prepare_data():
    # 1. خواندن داده و حذف ردیف‌های تکراری
    df = pd.read_csv(project_dir / "data" / "creditcard.csv")
    df = df.drop_duplicates()

    # 2. جدا کردن ویژگی‌ها (X) و جواب (y)
    X = df.drop(columns="Class")
    y = df["Class"]

    # 3. تقسیم به train و test (استراتیفای)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. scaling (فقط روی train فیت می‌شود)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. ذخیره‌ی scaler
    (project_dir / "models").mkdir(exist_ok=True)
    joblib.dump(scaler, project_dir / "models" / "scaler.pkl")

    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    X_train_s, X_test_s, y_train, y_test = prepare_data()
    print("Train:", X_train_s.shape, "Test:", X_test_s.shape)
    print("Scaler saved to models/scaler.pkl !")


    