"""Logic dự đoán giá nhà — dùng model thật đã train từ train.py."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from config import MODELS

MODELS_DIR = Path(__file__).parent / "models"


@lru_cache(maxsize=1)
def _load_artifacts():
    """Load model + scaler + feature columns 1 lần (cache cho mọi request)."""
    import joblib
    from catboost import CatBoostRegressor

    with open(MODELS_DIR / "feature_columns.json", encoding="utf-8") as f:
        feature_columns = json.load(f)

    artifacts = {
        "feature_columns": feature_columns,
        "scaler": joblib.load(MODELS_DIR / "scaler.pkl"),
        "lr": joblib.load(MODELS_DIR / "lr.pkl"),
        "dt": joblib.load(MODELS_DIR / "dt.pkl"),
        "rf": joblib.load(MODELS_DIR / "rf.pkl"),
    }
    cb = CatBoostRegressor()
    cb.load_model(str(MODELS_DIR / "cb.cbm"))
    artifacts["cb"] = cb
    return artifacts


def _models_available() -> bool:
    needed = ["lr.pkl", "dt.pkl", "rf.pkl", "cb.cbm", "scaler.pkl", "feature_columns.json"]
    return all((MODELS_DIR / n).exists() for n in needed)


def ensure_models() -> None:
    """Nếu chưa có file model (vd lần đầu chạy trên cloud) thì train từ CSV.

    File model bị .gitignore (rf.pkl quá nặng), nên trên Streamlit Cloud sẽ
    không có sẵn → train 1 lần từ dataset đã commit trong repo.
    """
    if _models_available():
        return
    import train

    train.train()
    _load_artifacts.cache_clear()


def _build_feature_row(f: Dict, feature_columns: list[str]) -> pd.DataFrame:
    """Dựng 1 dòng feature đúng schema mà model được train.

    `legal_status`, `furniture_state`, `province` đã là giá trị raw của
    dataset (form đọc thẳng từ data), nên không cần map gì thêm.
    """
    raw = {
        "Area": float(f["area"]),
        "Frontage": float(f["frontage"]),
        "Access Road": float(f["access_road"]),
        "Floors": float(f["floors"]),
        "Bedrooms": float(f["bedrooms"]),
        "Bathrooms": float(f["bathrooms"]),
        "Total_rooms": float(f["total_rooms"]),
        "Legal status": f["legal_status"],
        "Furniture state": f["furniture_state"],
        "Province": f["province"],
        "District": f["district"],
    }
    df = pd.DataFrame([raw])
    df_encoded = pd.get_dummies(
        df,
        columns=["Legal status", "Furniture state", "Province", "District"],
        drop_first=True,
    )

    # Khớp schema: thêm cột thiếu = 0, bỏ cột thừa, đúng thứ tự.
    df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)
    return df_encoded.astype(np.float64)


def predict_all(features: Dict) -> Dict[str, float]:
    """Dự đoán giá (tỷ VNĐ) bằng cả 4 model."""
    if not _models_available():
        # Không có model → trả 0 cho mọi model thay vì silent fallback
        # (giúp lộ lỗi rõ ràng thay vì hiện số fake).
        return {m: 0.0 for m in MODELS}

    art = _load_artifacts()
    row = _build_feature_row(features, art["feature_columns"])

    row_scaled = art["scaler"].transform(row)

    preds = {
        "Linear Regression": float(art["lr"].predict(row_scaled)[0]),
        "Decision Tree":     float(art["dt"].predict(row)[0]),
        "Random Forest":     float(art["rf"].predict(row)[0]),
        "CatBoost":          float(art["cb"].predict(row)[0]),
    }
    # Tránh giá âm
    return {k: max(v, 0.01) for k, v in preds.items()}


def format_price(price_billion: float) -> str:
    """Định dạng giá thân thiện: '4.25 tỷ' hoặc '750 triệu'."""
    if price_billion >= 1:
        return f"{price_billion:.2f} tỷ"
    return f"{price_billion * 1000:.0f} triệu"


def price_per_m2(price_billion: float, area: float) -> float:
    """Trả giá / m² đơn vị triệu VNĐ."""
    if area <= 0:
        return 0.0
    return price_billion * 1000 / area
