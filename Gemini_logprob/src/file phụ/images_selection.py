import os
import numpy as np
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt

# ====== Cấu hình ======
seed_list = [1, 2, 3]                     # Danh sách seed (muốn thêm/bớt chỉ sửa list này)
result_dir = "result"                     # Thư mục chứa file dự đoán
file_pattern = "weak_labels_seed{}.npy"   # Pattern tên file
output_file = "result/image_selection/vlm_certainty.csv"       # File CSV đầu ra

# ====== Load dự đoán từ các seed ======
merged_preds = {}
for seed_id in seed_list:
    path = os.path.join(result_dir, file_pattern.format(seed_id))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file: {path}")
    preds = np.load(path, allow_pickle=True)
    merged_preds[seed_id] = preds

# Số ảnh (lấy từ 1 seed bất kỳ)
N = len(next(iter(merged_preds.values())))
# Kiểm tra tất cả seed có cùng số lượng ảnh
assert all(len(preds) == N for preds in merged_preds.values()), "Các file npy không cùng số lượng ảnh"

# ====== Tính certainty ======
# results = []
# for i in range(N):
#     preds = [merged_preds[seed_id][i] for seed_id in seed_list]
#     unique_labels = len(set(preds))

#     if unique_labels == 1:
#         # 100% đồng thuận -> bỏ qua
#         continue

#     # Đếm số lượng nhãn
#     count = Counter(preds)
#     majority_count = count.most_common(1)[0][1]  # số lần xuất hiện nhãn đa số
#     confidence = majority_count / len(preds)

#     results.append({
#         "image_id": i,  # Hoặc thay bằng tên ảnh nếu có mapping
#         **{f"seed{seed_id}_pred": merged_preds[seed_id][i] for seed_id in seed_list},
#         "unique_labels": unique_labels,
#         "confidence_score": round(confidence, 3),
#         "need_human": True
#     })

# ====== Tính confidence theo quy tắc riêng ======
results = []
for i in range(N):
    preds = [merged_preds[seed_id][i] for seed_id in seed_list]
    unique_labels = len(set(preds))

    if unique_labels == 1:
        confidence = 1.0
    elif unique_labels == len(seed_list):  # tất cả khác nhau
        confidence = 0.0
    else:  # 2 giống 1 khác
        # confidence = 2/3
        # Đếm số lượng nhãn
        count = Counter(preds)
        majority_count = count.most_common(1)[0][1]  # số lần xuất hiện nhãn đa số
        confidence = majority_count / len(preds)

    # Chỉ xuất những ảnh có confidence < 1
    if confidence < 1.0:
        results.append({
            "image_id": i,
            **{f"seed{seed_id}_pred": merged_preds[seed_id][i] for seed_id in seed_list},
            "confidence_score": round(confidence, 3),
            "need_human": True
        })


# ====== Xuất CSV ======
df = pd.DataFrame(results)
df = df.sort_values(by="confidence_score", ascending=True)
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"Đã lưu {len(df)} ảnh cần human vào {output_file}")


# # ====== Xuất npy ======

# selected_labels = merged_preds[1][df["image_id"].to_numpy()]  

# # Lưu ra file npy
# output_npy = "result/image_selection/vlm_certainty(125_label_name).npy"
# np.save(output_npy, selected_labels)

# print(f"Đã lưu {len(selected_labels)} ảnh cần human vào {output_npy}")


# ====== Lưu npy danh sách 125 ảnh (id ảnh) ======
selected_ids = df["image_id"].to_numpy()   # lấy toàn bộ id ảnh trong df

output_npy = "result/image_selection/vlm_certainty_(125_ids).npy"
np.save(output_npy, selected_ids)

print(f"Đã lưu {len(selected_ids)} id ảnh cần human vào {output_npy}")


# # ====== Lưu npy danh sách (id, nhãn) ======
# selected_pairs = list(zip(df["image_id"], df["label"]))  # tạo list các tuple (id, label)
# selected_pairs = np.array(selected_pairs, dtype=object)  # chuyển sang numpy array

# output_npy = "result/image_selection/vlm_certainty_(125)id_label.npy"
# np.save(output_npy, selected_pairs)

# print(f"Đã lưu {len(selected_pairs)} cặp (id, label) vào {output_npy}")



# # Trực quan hóa

# # Lấy danh sách confidence
# confidences = df['confidence_score']

# plt.figure(figsize=(6,4))
# plt.hist(confidences, bins=[0, 0.1, 0.7, 1], edgecolor='black', rwidth=0.8)
# plt.xticks([0, 2/3, 1], ['0 (all different)', '2/3 (2-1 split)', '1 (all same)'])
# plt.xlabel('Confidence Score')
# plt.ylabel('Number of Images')
# plt.title('Distribution of VLM Confidence')
# plt.show()



# plt.figure(figsize=(10,4))
# plt.scatter(df['image_id'], df['confidence_score'], alpha=0.6)
# plt.xlabel('Image ID')
# plt.ylabel('Confidence Score')
# plt.title('Confidence of VLM predictions per image')
# plt.show()


