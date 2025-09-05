import numpy as np
import pandas as pd
import glob
import os

seed_id = 1
input_dir = f"result/weak_batches_output/weak_batches_output_seed{seed_id}"

# Lấy danh sách file .npy đầy đủ, sắp xếp theo số batch
batch_files = sorted(
    [f for f in glob.glob(os.path.join(input_dir, f"seed{seed_id}_batch*.npy")) if not f.endswith(".tmp.npy")],
    key=lambda x: int(os.path.basename(x).split("_batch")[1].split(".npy")[0])
)

print(f"Tìm thấy {len(batch_files)} file batch cho seed {seed_id}")

# Gộp dữ liệu
all_labels = []
for f in batch_files:
    labels = np.load(f, allow_pickle=True).tolist()
    all_labels.extend(labels)

# Tạo DataFrame để xuất CSV
df = pd.DataFrame({
    "image_id": range(len(all_labels)),
    f"seed{seed_id}_label": all_labels
})

# Lưu CSV
output_csv = f"result/weak_labels_seed{seed_id}.csv"
df.to_csv(output_csv, index=False, encoding="utf-8-sig")

print(f"Đã gộp {len(all_labels)} ảnh thành {output_csv}")
