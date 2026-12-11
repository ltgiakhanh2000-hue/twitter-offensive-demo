# Web Demo Phân loại Tweet Phản cảm (Chủ đề 1 — THU088)

Ứng dụng Web Streamlit độc lập, sử dụng trọng số mô hình `Logistic Regression L1 (C=1.0) + Platt Scaling` được xuất ở định dạng `JSON.GZ + NPZ` (không phụ thuộc pickle/joblib, tương thích bền vững qua nhiều phiên bản Python).

## Cấu trúc thư mục
- `app_streamlit.py`: Mã nguồn giao diện Web 3 phân hệ chức năng và bộ suy luận thuần NumPy.
- `requirements.txt`: Danh sách 5 thư viện Python tối giản.
- `model/`: Trọng số mô hình (`model_arrays.npz`) và từ điển TF-IDF (`model_meta.json.gz`).
- `assets/`: Các bảng và biểu đồ đối chiếu kết quả cho Tab 3.

## Triển khai miễn phí lên Streamlit Community Cloud
1. Tạo một repository công khai (Public) trên GitHub và tải toàn bộ các tệp trong thư mục `B7_Web_Demo/` lên nhánh `main`.
2. Truy cập https://share.streamlit.io, đăng nhập GitHub và chọn **Create app**.
3. Chọn đúng repository, nhánh `main`, tệp chính `app_streamlit.py`, chọn Python `3.11` hoặc `3.12` ở **Advanced settings**, sau đó bấm **Deploy**.

## Chạy cục bộ dự phòng
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```
