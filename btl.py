import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet

# 1. Đọc dữ liệu
du_lieu = pd.read_csv("data.csv")

# 2. Xử lý dữ liệu
du_lieu = du_lieu.drop(columns=["id", "Unnamed: 32"], errors="ignore")
du_lieu["diagnosis"] = du_lieu["diagnosis"].map({"M": 0, "B": 1})

# 3. Chọn đặc trưng
dac_trung_quan_trong = [
    "concave points_mean",
    "concave points_worst",
    "area_worst",
    "concavity_mean",
    "radius_worst"
]

X = du_lieu[dac_trung_quan_trong]
y = du_lieu["diagnosis"]

# 4. Chia tập dữ liệu
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 5. Huấn luyện mô hình
mo_hinh = RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=42)
mo_hinh.fit(X_train, y_train)

# 6. Dự đoán & đánh giá
du_doan = mo_hinh.predict(X_test)
do_chinh_xac = accuracy_score(y_test, du_doan)
bao_cao = classification_report(y_test, du_doan, target_names=["Ác tính", "Lành tính"])
ma_tran = confusion_matrix(y_test, du_doan)

print(f"🎯 Độ chính xác: {do_chinh_xac*100:.2f}%")
print(bao_cao)
print("🔍 Ma trận nhầm lẫn:\n", ma_tran)

# 7. Xuất báo cáo PDF
doc = SimpleDocTemplate("bao_cao_ket_qua.pdf", pagesize=A4)
styles = getSampleStyleSheet()
elements = []

elements.append(Paragraph("📊 Báo cáo Kết quả Mô hình Random Forest", styles['Title']))
elements.append(Spacer(1, 12))
elements.append(Paragraph(f"🎯 Độ chính xác: {do_chinh_xac*100:.2f}%", styles['Normal']))
elements.append(Spacer(1, 12))

elements.append(Paragraph("📌 Báo cáo phân loại:", styles['Heading2']))
for line in bao_cao.split("\n"):
    elements.append(Paragraph(line, styles['Code']))
elements.append(Spacer(1, 12))

elements.append(Paragraph("🔍 Ma trận nhầm lẫn:", styles['Heading2']))
table_data = [["", "Dự đoán: Ác tính", "Dự đoán: Lành tính"],
              ["Thực tế: Ác tính", ma_tran[0][0], ma_tran[0][1]],
              ["Thực tế: Lành tính", ma_tran[1][0], ma_tran[1][1]]]

t = Table(table_data, hAlign='LEFT')
t.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
]))
elements.append(t)

doc.build(elements)
print("✅ Đã tạo file bao_cao_ket_qua.pdf")
