import numpy as np
import pandas as pd
import os

# ==== Load file npy ====
npy_file = "result/all_confidences_seed1.npy"

# ===----====
csv_folder = "result/csv"
os.makedirs(csv_folder, exist_ok=True)

# ==== Load file npy ====
data = np.load(npy_file, allow_pickle=True)

# ==== In thông tin cơ bản ====
print("Type:", type(data))
print("Shape:", getattr(data, "shape", "No shape (có thể là list)"))
print("Dtype:", getattr(data, "dtype", "Unknown"))

# In thử 10 phần tử đầu
print("\n--- Sample data (10 rows) ---")
print(data[:10])

# ==== Chuẩn hóa dữ liệu ====
if isinstance(data, np.ndarray):
    if data.ndim == 1:
        data = data.reshape(-1, 1)
else:
    data = np.array(data)

# ==== Gán tên cột phù hợp ====
if data.shape[1] == 3:
    col_names = ["image_id", "label", "confidence_score"]
elif data.shape[1] == 2:
    col_names = ["image_id", "label"]
elif data.shape[1] == 1:
    col_names = ["label"]  #["image_id"]
else:
    col_names = [f"col{i}" for i in range(data.shape[1])]

# ==== Convert sang DataFrame ====
df = pd.DataFrame(data, columns=col_names)

# ==== Tự động tạo tên file CSV dựa trên tên file npy ====
base_name = os.path.basename(npy_file).replace(".npy", ".csv")
out_path = os.path.join(csv_folder, base_name)

# ==== Xuất CSV ====
df.to_csv(out_path, index=False, encoding="utf-8-sig")

print(f"Saved {len(df)} rows and {data.shape[1]} columns to {out_path}")

