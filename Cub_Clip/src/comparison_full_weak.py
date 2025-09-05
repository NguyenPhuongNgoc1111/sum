import numpy as np
import pandas as pd
from cub200_local import load_cub_2011_train_test_as_numpy
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs("result/Compare", exist_ok=True)

# --- Load predicted labels và class names ---
full_class_names = np.load("result/full_class_names.npy", allow_pickle=True).tolist()
predicted_full_labels = np.load("result/pred_full_class.npy", allow_pickle=True)

weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True).tolist()
predicted_weak_labels = np.load("result/pred_weak_class.npy", allow_pickle=True)

# --- Load ground truth ---
train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()
true_labels_full = [full_class_names[i] for i in train_labels_full]
true_labels_weak = [weak_class_names[i] for i in train_labels_weak]

# --- Tạo dataframe so sánh ---
df = pd.DataFrame({
    "true_full": true_labels_full,
    "pred_full": predicted_full_labels,
    "true_weak": true_labels_weak,
    "pred_weak": predicted_weak_labels
})

# --- Thêm 4 cột trạng thái True/False mới ---
df['is_both_correct'] = (df['pred_full'] == df['true_full']) & (df['pred_weak'] == df['true_weak'])
df['is_only_full_correct'] = (df['pred_full'] == df['true_full']) & (df['pred_weak'] != df['true_weak'])
df['is_only_weak_correct'] = (df['pred_full'] != df['true_full']) & (df['pred_weak'] == df['true_weak'])
df['is_both_wrong'] = (df['pred_full'] != df['true_full']) & (df['pred_weak'] != df['true_weak'])

# --- Xác định 4 trường hợp ---
both_correct_idx = df[(df["pred_full"] == df["true_full"]) & (df["pred_weak"] == df["true_weak"])].index.to_numpy()
only_full_correct_idx = df[(df["pred_full"] == df["true_full"]) & (df["pred_weak"] != df["true_weak"])].index.to_numpy()
only_weak_correct_idx = df[(df["pred_full"] != df["true_full"]) & (df["pred_weak"] == df["true_weak"])].index.to_numpy()
both_wrong_idx = df[(df["pred_full"] != df["true_full"]) & (df["pred_weak"] != df["true_weak"])].index.to_numpy()

# --- Lưu index vào file npy ---
np.save("result/Compare/both_correct_idx.npy", both_correct_idx)
np.save("result/Compare/only_full_correct_idx.npy", only_full_correct_idx)
np.save("result/Compare/only_weak_correct_idx.npy", only_weak_correct_idx)
np.save("result/Compare/both_wrong_idx.npy", both_wrong_idx)

# --- Xuất CSV để tham khảo ---
df.to_csv("result/Compare/comparison_full_weak.csv", index=False)

# --- In tỷ lệ từng trường hợp ---
total = len(df)
print("fullとweak両方正解している割合:", len(both_correct_idx)/total)
print("fullだけ正解している場合:", len(only_full_correct_idx)/total)
print("weakだけ正解している割合:", len(only_weak_correct_idx)/total)
print("どちらも不正解の割合:", len(both_wrong_idx)/total)




# os.makedirs("result/Compare/Visualize", exist_ok=True)

# # --- Load các index đã lưu ---
# both_correct_idx = np.load("both_correct_idx.npy")
# only_full_correct_idx = np.load("only_full_correct_idx.npy")
# only_weak_correct_idx = np.load("only_weak_correct_idx.npy")
# both_wrong_idx = np.load("both_wrong_idx.npy")

# # --- Tính tỷ lệ ---
# total_samples = len(both_correct_idx) + len(only_full_correct_idx) + len(only_weak_correct_idx) + len(both_wrong_idx)
# ratios = [
#     len(both_correct_idx) / total_samples,
#     len(only_full_correct_idx) / total_samples,
#     len(only_weak_correct_idx) / total_samples,
#     len(both_wrong_idx) / total_samples
# ]

# labels = ["Both Correct", "Only Full Correct", "Only Weak Correct", "Both Wrong"]

# # --- Vẽ biểu đồ pie ---
# plt.figure(figsize=(7,7))
# plt.pie(ratios, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#66b3ff','#99ff99','#ffcc99','#ff6666'])
# plt.title("Tỷ lệ dự đoán full & weak label")
# plt.show()

# # --- Hoặc biểu đồ bar ---
# plt.figure(figsize=(8,5))
# plt.bar(labels, ratios, color=['#66b3ff','#99ff99','#ffcc99','#ff6666'])
# plt.ylabel("Tỷ lệ")
# plt.title("Tỷ lệ dự đoán full & weak label")
# plt.ylim(0,1)
# plt.show()

