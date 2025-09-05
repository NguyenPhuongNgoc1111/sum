import numpy as np
import pandas as pd
import os
from cub200_local import load_cub_2011_train_test_as_numpy

# --- Thư mục kết quả ---
os.makedirs("result/Consistency", exist_ok=True)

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
    "image_index": np.arange(len(true_labels_full)),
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

# Lọc tập consistent
df_consistent = df[df["is_consistent"]].copy()

# Phân loại chi tiết trên tập consistent
def classify_consistent(row):
    if (row["pred_full"] == row["true_full"]) and (row["pred_weak"] == row["true_weak"]):
        return "both_correct"
    elif (row["pred_full"] == row["true_full"]) and (row["pred_weak"] != row["true_weak"]):
        return "full_only_correct"
    elif (row["pred_full"] != row["true_full"]) and (row["pred_weak"] == row["true_weak"]):
        return "weak_only_correct"
    else:
        return "both_wrong"

df_consistent["detail_type"] = df_consistent.apply(classify_consistent, axis=1)

# --- Lọc index theo loại ---
both_correct_idx = df_consistent[df_consistent["detail_type"] == "both_correct"]["image_index"].to_numpy()
full_only_correct_idx = df_consistent[df_consistent["detail_type"] == "full_only_correct"]["image_index"].to_numpy()
weak_only_correct_idx = df_consistent[df_consistent["detail_type"] == "weak_only_correct"]["image_index"].to_numpy()
both_wrong_idx = df_consistent[df_consistent["detail_type"] == "both_wrong"]["image_index"].to_numpy()

# --- Lưu từng file npy ---
np.save("result/Consistency/both_correct_indices.npy", both_correct_idx)
np.save("result/Consistency/full_only_correct_indices.npy", full_only_correct_idx)
np.save("result/Consistency/weak_only_correct_indices.npy", weak_only_correct_idx)
np.save("result/Consistency/both_wrong_indices.npy", both_wrong_idx)

print("Đã lưu 5 file npy chứa index các ảnh consistent và chi tiết từng loại.")

# --- Tính tỷ lệ inconsistent ---
num_consistent = df["is_consistent"].sum()
total_samples = len(df)
print(f"Số ảnh consistent: {num_consistent} / {total_samples}")
print(f"Tỷ lệ consistent: {num_consistent / total_samples:.4f}")

# Tính tỷ lệ từng loại trên tập consistent
ratios_consistent = df_consistent["detail_type"].value_counts(normalize=True)
print("=== Tỷ lệ trên tập consistent ===")
print("both_correct:", ratios_consistent.get("both_correct", 0.0))
print("full_only_correct:", ratios_consistent.get("full_only_correct", 0.0))
print("weak_only_correct:", ratios_consistent.get("weak_only_correct", 0.0))
print("both_wrong:", ratios_consistent.get("both_wrong", 0.0))