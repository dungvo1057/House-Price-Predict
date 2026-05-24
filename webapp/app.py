"""Webapp dự đoán giá nhà — Streamlit.

Chạy:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    BEST_MODEL,
    FURNITURE_STATE_VALUES,
    LEGAL_STATUS_VALUES,
    MODELS,
    PROVINCES,
    districts_of,
    furniture_label,
    legal_label,
)
from predictor import ensure_models, format_price, predict_all, price_per_m2

st.set_page_config(
    page_title="Dự đoán giá nhà Việt Nam",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource(show_spinner="Lần đầu khởi động: đang huấn luyện mô hình từ dữ liệu (~1–2 phút)…")
def _prepare_models() -> bool:
    """Đảm bảo có model trước khi dùng. Cache_resource → chỉ chạy 1 lần/app."""
    ensure_models()
    return True


_prepare_models()

st.title("🏠 Dự đoán giá nhà Việt Nam")
st.caption("Nhóm 6 — Data Mining cuối kỳ · So sánh 4 mô hình: Linear Regression, Decision Tree, Random Forest, CatBoost")
st.divider()

# ── Sidebar: Form nhập ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("📋 Thông tin căn nhà")

    province = st.selectbox("Tỉnh / Thành phố", PROVINCES, index=0)
    district = st.selectbox("Quận / Huyện", districts_of(province), index=0)

    col1, col2 = st.columns(2)
    with col1:
        area = st.number_input("Diện tích (m²)", min_value=10.0, max_value=2000.0, value=80.0, step=5.0)
        frontage = st.number_input("Mặt tiền (m)", min_value=0.0, max_value=50.0, value=4.5, step=0.5)
        floors = st.number_input("Số tầng", min_value=1, max_value=20, value=3, step=1)
        bedrooms = st.number_input("Số phòng ngủ", min_value=0, max_value=20, value=3, step=1)
    with col2:
        access_road = st.number_input("Đường vào (m)", min_value=0.0, max_value=50.0, value=4.0, step=0.5)
        bathrooms = st.number_input("Số phòng tắm", min_value=0, max_value=20, value=2, step=1)

    legal_status = st.selectbox(
        "Tình trạng pháp lý",
        LEGAL_STATUS_VALUES,
        index=0,
        format_func=legal_label,
    )
    furniture_state = st.selectbox(
        "Tình trạng nội thất",
        FURNITURE_STATE_VALUES,
        index=0,
        format_func=furniture_label,
    )

    submitted = st.button("🔮 Dự đoán giá", type="primary", width="stretch")

# ── Main: Kết quả ──────────────────────────────────────────────────────────
if not submitted:
    st.info("👈 Nhập thông tin căn nhà ở thanh bên trái rồi nhấn **Dự đoán giá**.")
    with st.expander("ℹ️ Về website này"):
        st.markdown(
            """
            Website demo cho đồ án **Data Mining cuối kỳ** — Nhóm 6.

            Các đặc trưng dùng để dự đoán (lấy đúng theo dataset
            `vietnam_housing_dataset_Master.csv`):
            - **Số liệu**: Diện tích, Mặt tiền, Đường vào, Số tầng,
              Phòng ngủ, Phòng tắm (Tổng phòng = ngủ + tắm)
            - **Phân loại**: Tỉnh / Thành phố, Quận / Huyện, Pháp lý, Nội thất

            4 mô hình hồi quy: Linear Regression, Decision Tree,
            Random Forest, CatBoost. **CatBoost** cho kết quả tốt nhất
            trên test set.
            """
        )
    st.stop()

features = {
    "province": province,
    "district": district,
    "area": area,
    "frontage": frontage,
    "access_road": access_road,
    "floors": floors,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "total_rooms": bedrooms + bathrooms,
    "legal_status": legal_status,
    "furniture_state": furniture_state,
}

with st.spinner("Đang dự đoán..."):
    results = predict_all(features)

best_price = results[BEST_MODEL]

st.subheader("💰 Kết quả dự đoán")

c1, c2, c3 = st.columns(3)
c1.metric("Giá dự đoán (model tốt nhất)", format_price(best_price), help=f"Theo mô hình {BEST_MODEL}")
c2.metric("Giá / m²", f"{price_per_m2(best_price, area):.2f} triệu", help="Đơn vị: triệu VNĐ / m²")
c3.metric("Khoảng giá (min – max)",
          f"{format_price(min(results.values()))} – {format_price(max(results.values()))}",
          help="Khoảng dự đoán giữa 4 mô hình")

st.divider()

# ── Bảng so sánh ───────────────────────────────────────────────────────────
st.subheader("📊 So sánh 4 mô hình")

rows = []
for model in MODELS:
    p = results[model]
    rows.append({
        "Mô hình": ("⭐ " if model == BEST_MODEL else "") + model,
        "Giá dự đoán": format_price(p),
        "Giá / m² (triệu)": round(price_per_m2(p, area), 2),
        "Tỷ VNĐ": round(p, 3),
    })
df = pd.DataFrame(rows)

st.dataframe(
    df.drop(columns=["Tỷ VNĐ"]),
    width="stretch",
    hide_index=True,
)

# ── Bar chart ──────────────────────────────────────────────────────────────
chart_df = pd.DataFrame({
    "Mô hình": MODELS,
    "Giá (tỷ VNĐ)": [results[m] for m in MODELS],
}).set_index("Mô hình")

st.bar_chart(chart_df, height=350)

st.caption(
    "⭐ = mô hình có hiệu suất tốt nhất trên test set. "
    "Số liệu do model đã huấn luyện đưa ra, đọc từ `webapp/models/`."
)
