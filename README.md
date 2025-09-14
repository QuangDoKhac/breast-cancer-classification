# Breast Cancer Classification 🩸

## 📌 Giới thiệu
Project dùng **Random Forest** để phân loại khối u vú là **Ác tính** hoặc **Lành tính** dựa trên bộ dữ liệu `data.csv`.

## 📂 Cấu trúc
- `btl.py` → Code chính (train model + đánh giá + xuất báo cáo PDF)
- `data.csv` → Bộ dữ liệu huấn luyện
- `requirements.txt` → Thư viện cần cài
- `bao_cao_ket_qua.pdf` → File kết quả sau khi chạy

## 🚀 Cách chạy trên GitHub Codespaces
1. Clone repo:
   ```bash
   git clone https://github.com/<your-username>/breast-cancer-classification.git
   cd breast-cancer-classification
   ```

2. Cài thư viện:
   ```bash
   pip install -r requirements.txt
   ```

3. Chạy code:
   ```bash
   python btl.py
   ```

4. Kết quả sẽ hiển thị trên terminal và lưu thành file `bao_cao_ket_qua.pdf`.
