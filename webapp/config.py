"""Cấu hình webapp dự đoán giá nhà.

Các option (Province / Legal status / Furniture state) được đọc thẳng từ
dataset `vietnam_housing_dataset_Master.csv` để form luôn khớp với schema
mô hình đã huấn luyện.

Label trên UI hiển thị tiếng Việt (qua VALUE_LABELS), nhưng value gửi vào
predictor chính là giá trị raw của dataset → không cần map thủ công.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "vietnam_housing_dataset_Master.csv"

MODELS = ["Linear Regression", "Decision Tree", "Random Forest", "CatBoost"]
BEST_MODEL = "CatBoost"

# Nhãn tiếng Việt cho các giá trị raw trong dataset.
LEGAL_STATUS_LABELS = {
    "Have certificate": "Đã có sổ (Sổ đỏ / Sổ hồng)",
    "Sale contract": "Hợp đồng mua bán (chưa có sổ)",
}

FURNITURE_STATE_LABELS = {
    "Full": "Đầy đủ",
    "Basic": "Cơ bản",
    "Non-specified": "Không rõ / Chưa rõ",
}


def _clean_province(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.rstrip(".")


@lru_cache(maxsize=1)
def _load_options() -> dict:
    df = pd.read_csv(DATA_PATH)
    df = df.copy()
    df["Province"] = _clean_province(df["Province"])
    df["District"] = df["District"].astype(str).str.strip()

    provinces = sorted(df["Province"].dropna().unique().tolist())
    legals = sorted(df["Legal status"].astype(str).str.strip().dropna().unique().tolist())
    furnitures = sorted(df["Furniture state"].astype(str).str.strip().dropna().unique().tolist())

    # Map Province → danh sách District (cho dropdown lọc theo tỉnh).
    province_districts = {
        prov: sorted(grp["District"].dropna().unique().tolist())
        for prov, grp in df.groupby("Province")
    }
    return {
        "provinces": provinces,
        "legal_status": legals,
        "furniture_state": furnitures,
        "province_districts": province_districts,
    }


# Các option đẩy lên form Streamlit (value chính là giá trị raw của dataset).
PROVINCES: list[str] = _load_options()["provinces"]
LEGAL_STATUS_VALUES: list[str] = _load_options()["legal_status"]
FURNITURE_STATE_VALUES: list[str] = _load_options()["furniture_state"]
PROVINCE_DISTRICTS: dict[str, list[str]] = _load_options()["province_districts"]


def districts_of(province: str) -> list[str]:
    """Danh sách District thuộc 1 tỉnh (đã chọn trên form)."""
    return PROVINCE_DISTRICTS.get(province, [])


def legal_label(value: str) -> str:
    return LEGAL_STATUS_LABELS.get(value, value)


def furniture_label(value: str) -> str:
    return FURNITURE_STATE_LABELS.get(value, value)
