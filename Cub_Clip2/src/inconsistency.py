import numpy as np
import pandas as pd
import os
from cub200_local import load_cub_2011_train_test_as_numpy

# --- Tạo thư mục kết quả ---
os.makedirs("result/In_Consistency", exist_ok=True)

# --- Load class names & predictions ---
full_class_names = np.load("result/full_class_names.npy", allow_pickle=True).tolist()
weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True).tolist()
predicted_full_labels = np.load("result/pred_full_class.npy", allow_pickle=True)
predicted_weak_labels = np.load("result/pred_weak_class.npy", allow_pickle=True)

# --- Nếu pred_full là index số nguyên, chuyển sang tên string ---
if isinstance(predicted_full_labels[0], (int, np.integer)):
    predicted_full_labels = [full_class_names[i] for i in predicted_full_labels]

# --- Load ground truth ---
train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()
true_labels_full = [full_class_names[i] for i in train_labels_full]
true_labels_weak = [weak_class_names[i] for i in train_labels_weak]

# --- Tạo dataframe toàn bộ tập train ---
df = pd.DataFrame({
    "image_index": np.arange(len(true_labels_full)),  # 0 → 5993
    "true_full": true_labels_full,
    "pred_full": predicted_full_labels,
    "true_weak": true_labels_weak,
    "pred_weak": predicted_weak_labels
})

# --- Tạo ánh xạ full label → weak label ---
full_to_weak = {row['class']: row['suffix'] for _, row in data_df.iterrows()}

# --- Tạo weak label từ pred_full ---
df["mapped_weak_from_full"] = [full_to_weak[f] for f in df["pred_full"]]

# --- Kiểm tra consistency ---
df["is_consistent"] = df["pred_weak"] == df["mapped_weak_from_full"]

# --- Phân loại từng loại inconsistent ---
def classify_inconsistent(row):
    if row["is_consistent"]:
        return None
    elif (row["pred_weak"] == row["true_weak"]) and (row["pred_full"] != row["true_full"]):
        return "weak_only_correct"
    elif (row["pred_full"] == row["true_full"]) and (row["pred_weak"] != row["true_weak"]):
        return "full_only_correct"
    else:
        return "both_wrong"

df["error_type"] = df.apply(classify_inconsistent, axis=1)


# --- Lấy index các ảnh theo từng loại ---
all_inconsistent_idx = df[~df["is_consistent"]].index.to_numpy()
weak_only_correct_idx = df[df["error_type"] == "weak_only_correct"].index.to_numpy()
full_only_correct_idx = df[df["error_type"] == "full_only_correct"].index.to_numpy()
both_wrong_idx = df[df["error_type"] == "both_wrong"].index.to_numpy()

# --- Lưu index vào file npy ---
np.save("result/In_Consistency/all_inconsistent_idx.npy", all_inconsistent_idx)
np.save("result/In_Consistency/inconsistent_weak_only_correct_idx.npy", weak_only_correct_idx)
np.save("result/In_Consistency/inconsistent_full_only_correct_idx.npy", full_only_correct_idx)
np.save("result/In_Consistency/inconsistent_both_wrong_idx.npy", both_wrong_idx)


# --- Xuất toàn bộ DataFrame ra CSV ---
csv_path = "result/In_Consistency/inconsistent.csv"
df.to_csv(csv_path, index=False)

# --- Tính tỷ lệ inconsistent ---
total = len(df)
df_inconsistent = df[~df["is_consistent"]]
inconsistent_ratio = len(df_inconsistent) / total

print("=== Tổng quan toàn bộ tập train ===")
print("全サンプルの中でfullとweakのlabelがconsistency取れていない割合:", inconsistent_ratio)
print("Số lượng inconsistent:", len(df_inconsistent), "/", total)

# --- Tính tỷ lệ từng loại trong tập inconsistent ---
ratios = df_inconsistent["error_type"].value_counts(normalize=True)
print("\n=== Trong tập inconsistent ===")
print("weakだけ正解:", ratios.get("weak_only_correct", 0.0))
print("fullだけ正解:", ratios.get("full_only_correct", 0.0))
print("どっちも正解していない:", ratios.get("both_wrong", 0.0))

print(f"\nCSV toàn bộ tập train đã lưu tại: {csv_path}")