"Check lại kết quả accuracy các seed sau khi gộp lại với các nhãn đã dự đoán lại nhờ vào kết quả fewshot"

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import os
from cub200_local import load_cub_2011_train_test_as_numpy
from datetime import datetime
import sys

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

sys.stdout = Logger("result/fewshot_need_human/log_accuracy_seed1")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# === Plot confusion matrix
def plot_and_save_confusion_matrix(y_true, y_pred, class_names, normalize, save_path, title):
    label_indices = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=label_indices, normalize='true' if normalize else None)

    fig, ax = plt.subplots(figsize=(14, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=90, cmap=plt.cm.Blues, colorbar=True)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.show()

def main():
    OUTPUT_DIR = "result/fewshot_need_human"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "error_each_seed"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "Visualize"), exist_ok=True)

    # --- Load mảng dự đoán gốc seed1 ---
    pre_npy_path = os.path.join("result/fewshot_need_human", "weak_labels_seed1_pre.npy")
    pred_labels_orig = np.load(pre_npy_path, allow_pickle=True)


    # --- Load kết quả few-shot/chỉnh tay ---
    fewshot_npy_path = os.path.join(OUTPUT_DIR, "weak_labels_seed1_fewshot_only.npy")
    preds_fewshot_only = np.load(fewshot_npy_path, allow_pickle=True).item()

    # --- Gán nhãn few-shot vào mảng gốc ---
    for img_id, new_label in preds_fewshot_only.items():
        pred_labels_orig[img_id] = new_label

    # --- Lưu mảng seed1 cập nhật ---
    updated_npy_path = os.path.join(OUTPUT_DIR, "weak_labels_seed1_updated.npy")
    np.save(updated_npy_path, pred_labels_orig)
    print(f"💾 Đã lưu mảng nhãn seed1 cập nhật: {updated_npy_path}")

    # --- Load ground truth và weak class names ---
    weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True).tolist()
    unknown_label = "Unknown"
    if unknown_label not in weak_class_names:
        weak_class_names.append(unknown_label)
    unknown_index = len(weak_class_names) - 1

    _, _, train_labels_weak, _, _, _, _ = load_cub_2011_train_test_as_numpy()
    true_labels = train_labels_weak

    # --- Map predicted string → index, gán Unknown nếu không thuộc danh sách ---
    predicted_idx = [weak_class_names.index(lbl) if lbl in weak_class_names else unknown_index for lbl in pred_labels_orig]

    # --- Accuracy ---
    total = len(true_labels)
    correct = sum(p == t for p, t in zip(predicted_idx, true_labels))
    accuracy = correct / total
    print(f"Accuracy (with Unknown): {accuracy:.4f} ({correct}/{total})")

    mask_not_unknown = np.array(predicted_idx) != unknown_index
    correct_wo_unk = sum(
        p == t for p, t in zip(np.array(predicted_idx)[mask_not_unknown], np.array(true_labels)[mask_not_unknown])
    )
    total_wo_unk = mask_not_unknown.sum()
    accuracy_wo_unk = correct_wo_unk / total_wo_unk if total_wo_unk > 0 else 0
    print(f"Accuracy (without Unknown): {accuracy_wo_unk:.4f} ({correct_wo_unk}/{total_wo_unk})")

    # --- Xuất CSV ảnh lỗi ---
    image_ids = np.arange(len(pred_labels_orig))
    mask_unknown = np.array(predicted_idx) == unknown_index
    mask_invalid_class = ~np.isin(pred_labels_orig, weak_class_names[:-1]) & ~mask_unknown
    mask_wrong = (np.array(predicted_idx) != np.array(true_labels)) & ~mask_unknown & ~mask_invalid_class
    mask_all = mask_unknown | mask_invalid_class | mask_wrong

    df_errors = pd.DataFrame({
        "image_id": image_ids[mask_all],
        "true_label": [true_labels[i] for i in image_ids[mask_all]],
        "predicted_label": [pred_labels_orig[i] for i in image_ids[mask_all]],
        "error_type": np.where(mask_unknown[mask_all], "Unknown",
                               np.where(mask_invalid_class[mask_all], "InvalidClass", "WrongPrediction"))
    })
    df_errors.to_csv(os.path.join(OUTPUT_DIR, "error_each_seed", "Seed1_error_images.csv"), index=False, encoding="utf-8-sig")
    print(f"Saved {len(df_errors)} error images to result/error_each_seed/Seed1_error_images.csv")

    # --- Vẽ confusion matrix không có Unknown ---
    mask_valid = (np.array(predicted_idx) != unknown_index) & (np.array(true_labels) != unknown_index)
    plot_and_save_confusion_matrix(
        y_true=np.array(true_labels)[mask_valid],
        y_pred=np.array(predicted_idx)[mask_valid],
        class_names=[c for c in weak_class_names if c != "Unknown"],
        normalize=True,
        save_path=os.path.join(OUTPUT_DIR, "Visualize", "Seed1_confusion_matrix.png"),
        title="Confusion Matrix Seed 1 (Weak Labels)"
    )

if __name__ == "__main__":
    main()
