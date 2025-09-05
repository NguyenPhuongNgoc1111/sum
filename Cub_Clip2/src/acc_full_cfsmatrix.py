import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os
from cub200_local import load_cub_2011_train_test_as_numpy
import sys
from datetime import datetime

os.makedirs("result/Visualize", exist_ok=True)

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

sys.stdout = Logger("result/log_accuracy")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# --- Hàm vẽ confusion matrix bằng seaborn ---
def plot_confusion_matrix_seaborn(y_true, y_pred, class_names, normalize, save_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=class_names, normalize='true' if normalize else None)
    plt.figure(figsize=(20, 18))
    sns.heatmap(
        cm,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap='Blues',
        cbar=True,
        square=True
    )
    plt.title(title, fontsize=16)
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(fontsize=6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.show()


def main():
    # --- Load predicted labels và class names ---
    full_class_names = np.load("result/full_class_names.npy", allow_pickle=True).tolist()
    predicted_full_labels = np.load("result/pred_full_class.npy", allow_pickle=True)

    # --- Load ground truth ---
    _, train_labels_full, _, _, _, _, _ = load_cub_2011_train_test_as_numpy()
    true_labels_full = [full_class_names[i] for i in train_labels_full]

    # --- Xử lý Unknown ---
    unknown_label = "Unknown"
    predicted_full_labels_idx = []
    for lbl in predicted_full_labels:
        if lbl in full_class_names:
            predicted_full_labels_idx.append(lbl)
        else:
            predicted_full_labels_idx.append(unknown_label)

    unknown_count = predicted_full_labels_idx.count(unknown_label)
    print(f"\nNumber of Unknown predictions: {unknown_count} ({unknown_count/len(predicted_full_labels_idx):.2%})")

    print("\n=========================== Full Label ===================================")

    # --- Accuracy ---
    correct = sum(p == t for p, t in zip(predicted_full_labels_idx, true_labels_full))
    total = len(true_labels_full)
    accuracy = correct / total
    print(f"Accuracy (including Unknown): {accuracy:.4f} ({correct}/{total})")

    # --- Accuracy bỏ Unknown ---
    mask_valid = np.array(predicted_full_labels_idx) != unknown_label
    correct_valid = sum(
        p == t for p, t in zip(
            np.array(predicted_full_labels_idx)[mask_valid],
            np.array(true_labels_full)[mask_valid]
        )
    )
    total_valid = mask_valid.sum()
    accuracy_valid = correct_valid / total_valid
    print(f"Accuracy (excluding Unknown): {accuracy_valid:.4f} ({correct_valid}/{total_valid})")

    # --- Vẽ confusion matrix chỉ với các nhãn hợp lệ ---
    plot_confusion_matrix_seaborn(
        y_true=np.array(true_labels_full)[mask_valid],
        y_pred=np.array(predicted_full_labels_idx)[mask_valid],
        class_names=full_class_names,
        normalize=True,
        save_path="result/Visualize/confusion_matrix_full.png",
        title="Confusion Matrix (Full Labels)"
    )


if __name__ == "__main__":
    main()
