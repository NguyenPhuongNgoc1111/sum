import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import os
from cub200_local import load_cub_2011_train_test_as_numpy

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
    # --- Load predicted labels và class ---
    weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True).tolist()  # ✅ chuyển sang list
    predicted_weak_labels = np.load("result/weak_labels_seed1.npy", allow_pickle=True)

    # Thêm Unknown
    unknown_label = "Unknown"
    if unknown_label not in weak_class_names:
        weak_class_names.append(unknown_label)
    unknown_index = len(weak_class_names) - 1

    # --- Load ground truth ---
    _, _, train_labels_weak, _, _, _, _ = load_cub_2011_train_test_as_numpy()
    true_labels = train_labels_weak

    # Map predicted string → index, gán Unknown nếu không thuộc danh sách
    predicted_weak_labels_idx = []
    for label in predicted_weak_labels:
        try:
            idx = weak_class_names.index(label)
        except ValueError:
            idx = unknown_index
        predicted_weak_labels_idx.append(idx)

    # --- Accuracy ---
    correct = sum(p == t for p, t in zip(predicted_weak_labels_idx, true_labels))
    total = len(true_labels)
    accuracy = correct / total
    print(f"\nAccuracy (with Unknown): {accuracy:.4f} ({correct}/{total})")

    # --- Số nhãn Unknown ---
    unknown_count = predicted_weak_labels_idx.count(unknown_index)
    print(f"Number of completely misclassified labels (Unknown): {unknown_count} ({unknown_count/total:.2%})")

    # --- Xuất CSV ảnh lỗi ---
    image_ids = np.arange(len(predicted_weak_labels))  # dùng index làm ID ảnh
    mask_unknown = np.array(predicted_weak_labels_idx) == unknown_index
    mask_invalid_class = ~np.isin(predicted_weak_labels, weak_class_names[:-1]) & ~mask_unknown
    mask_wrong = (np.array(predicted_weak_labels_idx) != np.array(true_labels)) & ~mask_unknown & ~mask_invalid_class
    mask_all = mask_unknown | mask_invalid_class | mask_wrong

    df_errors = pd.DataFrame({
        "image_id": image_ids[mask_all],
        "true_label": [true_labels[i] for i in image_ids[mask_all]],
        "predicted_label": [predicted_weak_labels[i] for i in image_ids[mask_all]],
        "error_type": np.where(mask_unknown[mask_all], "Unknown",
                               np.where(mask_invalid_class[mask_all], "InvalidClass", "WrongPrediction"))
    })
    os.makedirs("result", exist_ok=True)
    df_errors.to_csv("result/error_images.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(df_errors)} error images to result/error_images.csv")

    # --- Vẽ confusion matrix với Unknown ---
    plot_and_save_confusion_matrix(
        y_true=true_labels,
        y_pred=predicted_weak_labels_idx,
        class_names=weak_class_names,
        normalize=True,
        save_path="result/confusion_matrix_weak_normalized_with_ukn.png",
        title="Confusion Matrix (Weak Labels, Normalized, With Unknown)"
    )


if __name__ == "__main__":
    main()
