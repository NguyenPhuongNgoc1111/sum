import numpy as np
import glob
import os

seed_id = 1
input_dir = f"result/weak_batches_output/weak_batches_output_seed{seed_id}"

# Lấy tất cả file .npy, bỏ qua file .tmp.npy
batch_files = sorted(
    [f for f in glob.glob(os.path.join(input_dir, f"seed{seed_id}_batch*.npy")) if not f.endswith(".tmp.npy")],
    key=lambda x: int(os.path.basename(x).split("_batch")[1].split(".npy")[0])
)

print(f"Tìm thấy {len(batch_files)} file batch cho seed {seed_id}")

all_labels = []
for f in batch_files:
    labels = np.load(f, allow_pickle=True).tolist()
    all_labels.extend(labels)

output_file = f"result/weak_labels_seed{seed_id}.npy"
os.makedirs("result", exist_ok=True)
np.save(output_file, np.array(all_labels, dtype=object))

print(f"Đã gộp {len(batch_files)} file batch thành {output_file}")
print(f"Tổng số label: {len(all_labels)}")
