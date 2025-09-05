" File này để merge các file csv từ mỗi seed, Xem sự khác biệt giữa các seed và so sánh với ground truth"

import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from cub200_local import load_cub_2011_train_test_as_numpy
import sys
from datetime import datetime

seed_list = [1, 2, 3, 11, 42]

# === Logging
class Logger(object):
    def __init__(self, filename="result/log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger("result/log_accuracy_seed")

print("\n======================================= Summary ==================================")
print(f"\nRun started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# --- Load dự đoán từ các seed ---
merged_preds = {}
for seed_id in seed_list:
    merged_preds[seed_id] = np.load(os.path.join("result", f"weak_labels_seed{seed_id}.npy"), 
                                    allow_pickle=True)

# --- Load ground truth từ CUB-200-2011 ---
train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

# --- Lấy tên class theo thứ tự train ---
train_df = data_df[data_df['is_train'] == 1]
train_class_names = train_df['class'].values  # ground truth full
train_class_weak = np.array([name.split('_')[-1] for name in train_class_names])

# --- Danh sách nhãn hợp lệ ---
valid_labels = set(train_class_weak)

# --- Tạo DataFrame ---
all_results = []
num_images = len(merged_preds[1])
for i in range(num_images):
    preds = {}
    for seed in seed_list:
        preds[seed] = merged_preds[seed][i]

    unique_preds = set(preds.values())

    # need_human = True chỉ khi 3 seed khác nhau hoàn toàn và phải thuộc nhãn hợp lệ
    # --- Xét sự đồng thuận --- 
    if len(unique_preds) == 1 :                         #and final_label = list(unique_preds)[0] in valid_labels: (xét xem nó có thuộc nhãn hợp lệ không)
        # 3 seed đồng thuận + nhãn hợp lệ
        final_label = list(unique_preds)[0]
        need_human = False
    else:
        # Bất kỳ trường hợp nào khác -> cần con người
        final_label = None
        need_human = True

    # === Debug need_human column ===                   
    # dtype: bool
    # unique values: [False  True]



    all_results.append({
        "image_id": i,
        **{f"seed{seed}_label": preds[seed] for seed in seed_list},
        "final_label": final_label,
        "need_human": need_human,
        "ground_truth_weak": train_class_weak[i],
        #"ground_truth_full": train_class_names[i],
        # Accuracy: nếu nhãn không hợp lệ thì tính là Unknown
        **{f"seed{seed}_correct": (preds[seed] if preds[seed] in valid_labels else "Unknown") == train_class_weak[i] for seed in seed_list},
        "final_correct": final_label == train_class_weak[i] if final_label is not None else None
    })

df = pd.DataFrame(all_results)



# --- Lưu CSV ---
os.makedirs("result", exist_ok=True)
csv_path = os.path.join("result", "summary_weak_labels.csv")
df.to_csv(csv_path, index=False)

# --- Tổng số ảnh và độ tự tin tổng thể ---
total_images = len(df)
auto_labeled = (df['need_human'] == False).sum()  # need_human = False
vlm_confidence = auto_labeled / total_images

# # --- Confidence per class ---  
# "need_human = False / total_each_class"
# auto_per_class = df[df['need_human'] == False].groupby('ground_truth_weak').size()
# total_per_class = df.groupby('ground_truth_weak').size()
# confidence_per_class = (auto_per_class / total_per_class).fillna(0)
# print("\nConfidence per class (auto-labeled / total):")
# print(confidence_per_class.sort_values(ascending=False))

# --- Accuracy từng seed (with/without Unknown) ---
print("\n----------------------With Unknown -----------------------")
for seed in seed_list:
    acc_with_unknown = df[f'seed{seed}_correct'].mean()
    print(f"\nSeed{seed} Accuracy (with Unknown): {acc_with_unknown:.2%}")

print("\n----------------------Without Unknown -----------------------")
for seed in seed_list:
    acc_without_unknown = df[df[f'seed{seed}_label'].isin(valid_labels)][f'seed{seed}_correct'].mean()
    print(f"\nSeed{seed} Accuracy (without Unknown): {acc_without_unknown:.2%}")



# About the number of unknown
# --- Đếm số lượng "Unknown" cho từng seed ---
print("\n----------------------The number of Unknown -----------------------")
for seed in seed_list:
    num_unknown = (~df[f'seed{seed}_label'].isin(valid_labels)).sum()
    print(f"\nSeed{seed}: {num_unknown} predictions are 'Unknown'")

    # độ không tự tin cho từng class
    # unknown_per_class = df[~df[f'seed{seed}_label'].isin(valid_labels)].groupby('ground_truth_weak').size()
    # if not unknown_per_class.empty:
    #     print(f"\nSeed{seed} Unknown count per class:")
    #     print(unknown_per_class.sort_values(ascending=False))
    # else:
    #     print(f"Seed{seed} has no Unknown predictions.\n")

# --- Accuracy final_label ---
acc_final_without_unknown = df['final_correct'].dropna().mean()
final_correct_with_unknown = df['final_correct'].copy()
final_correct_with_unknown[df['final_correct'].isna()] = False
acc_final_with_unknown = final_correct_with_unknown.mean()

# --- Thống kê nhanh ---
# print(f"\nSaved final CSV file: {csv_path}")
print(f"\nTotal auto-labeled images : {df['need_human'].value_counts().get(False, 0)}, "
      f"Need human: {df['need_human'].value_counts().get(True, 0)}")
print(f"VLM confidence (all 5 seeds agree): {vlm_confidence:.2%}")


