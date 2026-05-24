# Dự đoán giá nhà Việt Nam — Webapp Streamlit

Webapp cho đồ án **Data Mining cuối kỳ**: dự đoán giá nhà dựa trên bộ dữ liệu
*Vietnam Housing Dataset*, so sánh **4 mô hình hồi quy**:
Linear Regression · Decision Tree · Random Forest · CatBoost.

## Cài đặt & chạy

```bash
# 1. Cài thư viện
pip install -r webapp/requirements.txt

# 2. Train model (sinh ra webapp/models/ — bắt buộc chạy lần đầu)
python webapp/train.py

# 3. Chạy app
streamlit run webapp/app.py
```

Mở trình duyệt tại `http://localhost:8501`.

> **Lưu ý:** thư mục `webapp/models/` **không** có trong repo (file `rf.pkl` ~280 MB
> vượt giới hạn 100 MB của GitHub). Vì vậy cần chạy `python webapp/train.py` một lần
> để sinh lại các model từ dataset trước khi chạy app.

## Cấu trúc

```
hp_predict/
├── vietnam_housing_dataset_Master.csv   # dữ liệu (train.py & config.py đọc từ đây)
└── webapp/
    ├── train.py          # Train 4 model → sinh models/*.pkl, cb.cbm, scaler.pkl, *.json
    ├── app.py            # Giao diện Streamlit
    ├── config.py         # Đọc dataset để tạo lựa chọn cho form (Tỉnh, pháp lý, nội thất…)
    ├── predictor.py      # Nạp model & hàm predict_all()
    ├── requirements.txt
    └── models/           # (sinh ra khi chạy train.py — không nằm trong repo)
```

## Hiệu suất mô hình (trên tập test)

| Mô hình | R² | MAE | RMSE | MAPE |
|---------|-----|-----|------|------|
| Linear Regression | 0.53 | 1.14 | 1.48 | 24.07% |
| Decision Tree | 0.47 | 1.18 | 1.58 | 24.57% |
| Random Forest | 0.62 | 0.98 | 1.33 | 20.19% |
| CatBoost | **0.63** | 1.01 | 1.31 | 20.80% |
