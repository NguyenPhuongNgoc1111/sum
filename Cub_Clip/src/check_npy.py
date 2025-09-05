
import numpy as np
import pandas as pd

# Load file npy
data = np.load("result/Compare/both_correct_idx.npy", allow_pickle=True)

print("Type:", type(data))
print("Shape:", getattr(data, "shape", "No shape (có thể là list)"))
print("Dtype:", getattr(data, "dtype", "Unknown"))

# Xem thử 10 phần tử đầu tiên
print("Dữ liệu mẫu (10 phần tử đầu):", data)

# Nếu data là numpy array 2D/1D -> convert trực tiếp
if isinstance(data, np.ndarray) and data.ndim > 1:
    df = pd.DataFrame(data)
    df.to_csv("output.csv", index=False)
    print("Đã lưu file output.csv")

# Nếu data là mảng 1 chiều các object (list/tuple/dict) thì phải xử lý khác
elif isinstance(data, np.ndarray) and data.dtype == object:
    try:
        df = pd.DataFrame(list(data))
        df.to_csv("output.csv", index=False)
        print("Đã lưu file output.csv (object array)")
    except Exception as e:
        print("Không convert được trực tiếp:", e)
        print("Hãy in thử vài phần tử để xem cấu trúc:")
        print(data[:5])

# Nếu không phải numpy array thì ép sang DataFrame
else:
    df = pd.DataFrame(data)
    df.to_csv("output.csv", index=False)
    print("Dã lưu file output.csv (fallback)")
