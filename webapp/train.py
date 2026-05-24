"""Train 4 model (LR / DT / RF / CatBoost) cho webapp dự đoán giá nhà.

Đầu vào : vietnam_housing_dataset_Master.csv (ở cùng thư mục project)
Đầu ra  : webapp/models/{lr,dt,rf}.pkl, cb.cbm, scaler.pkl,
          feature_columns.json, metrics.json

Chạy:
    python3 webapp/train.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
WEBAPP = Path(__file__).resolve().parent
MODELS_DIR = WEBAPP / "models"
DATA_PATH = ROOT / "vietnam_housing_dataset_Master.csv"

# Chỉ dùng các feature mà form Streamlit có thể cung cấp.
NUMERIC_COLS = ["Area", "Frontage", "Access Road", "Floors", "Bedrooms", "Bathrooms"]
CATEGORICAL_COLS = ["Legal status", "Furniture state", "Province", "District"]


def build_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    df["Total_rooms"] = df["Bedrooms"] + df["Bathrooms"]

    cols = NUMERIC_COLS + ["Total_rooms"] + CATEGORICAL_COLS
    X = df[cols]
    y = df["Price"]

    # Cast về str để one-hot ổn định (ArrowStringArray + get_dummies hay vướng).
    for c in CATEGORICAL_COLS:
        X[c] = X[c].astype(str).str.strip()
    # Province trong data có bản dirty kiểu "Hà Nội.", "Hồ Chí Minh." — gộp lại.
    X["Province"] = X["Province"].str.rstrip(".")

    X_encoded = pd.get_dummies(X, columns=CATEGORICAL_COLS, drop_first=True)
    X_encoded = X_encoded.astype(np.float64)
    return X_encoded, y


def report(name: str, y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    print(f"  {name:18s}  R²={r2:.4f}  MAE={mae:.3f}  RMSE={rmse:.3f}  MAPE={mape:.2f}%")
    return {"r2": r2, "mae": mae, "rmse": rmse, "mape": mape}


def train() -> None:
    print(f"📄 Đọc dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"   → {df.shape[0]} dòng, {df.shape[1]} cột")

    X, y = build_dataset(df)
    print(f"   → Sau encode: {X.shape[1]} feature")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Scaler dùng cho Linear Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    metrics = {}

    print("\n📊 Huấn luyện mô hình:")
    # 1) Linear Regression (dùng dữ liệu đã scale)
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    metrics["Linear Regression"] = report("Linear Regression", y_test, lr.predict(X_test_scaled))
    joblib.dump(lr, MODELS_DIR / "lr.pkl", compress=3)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl", compress=3)

    # 2) Decision Tree
    dt = DecisionTreeRegressor(random_state=42, max_depth=12)
    dt.fit(X_train, y_train)
    metrics["Decision Tree"] = report("Decision Tree", y_test, dt.predict(X_test))
    joblib.dump(dt, MODELS_DIR / "dt.pkl", compress=3)

    # 3) Random Forest — full 200 cây (chất lượng đầy đủ).
    # Chỉ nén (compress=3): rf.pkl từ 293 MB còn ~58 MB, vừa giới hạn
    # 100 MB của GitHub mà không phải giảm số cây / độ sâu.
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    metrics["Random Forest"] = report("Random Forest", y_test, rf.predict(X_test))
    joblib.dump(rf, MODELS_DIR / "rf.pkl", compress=3)

    # 4) CatBoost
    cb = CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=8,
        random_seed=42,
        verbose=0,
    )
    cb.fit(X_train, y_train)
    metrics["CatBoost"] = report("CatBoost", y_test, cb.predict(X_test))
    cb.save_model(str(MODELS_DIR / "cb.cbm"))

    # Lưu cột feature để predict-time tạo cùng schema
    feature_columns = list(X.columns)
    with open(MODELS_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, ensure_ascii=False, indent=2)

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Đã lưu model vào: {MODELS_DIR}")
    for p in sorted(MODELS_DIR.iterdir()):
        print(f"   - {p.name}")


# Giữ tên cũ để chạy CLI: python3 webapp/train.py
main = train


if __name__ == "__main__":
    train()
