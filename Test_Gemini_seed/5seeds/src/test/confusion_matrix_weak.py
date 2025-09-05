import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os
from cub200_local import load_cub_2011_train_test_as_numpy

def plot_and_save_confusion_matrix(y_true, y_pred, class_names, normalize, save_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=class_names, normalize='true' if normalize else None)

    fig, ax = plt.subplots(figsize=(14, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=90, cmap=plt.cm.Blues, colorbar=True)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.show()

def main():
    # Load data
    weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True)
    predicted_weak_labels = np.load("result/weak_labels_seed1.npy", allow_pickle=True)

    # Make true_labels from train_labels_weak
    _, _, train_labels_weak, _, _, _, _ = load_cub_2011_train_test_as_numpy()
    true_labels = [weak_class_names[i] for i in train_labels_weak]


    predicted_weak_labels = [weak_class_names[i] if isinstance(i, int) else i for i in predicted_weak_labels]
    

     # Lọc bỏ các sample mà predicted_labels không hợp lệ (không có trong weak_class_names)
    filtered_true = []
    filtered_pred = []
    for t, p in zip(true_labels, predicted_weak_labels):
        if p in weak_class_names:
            filtered_true.append(t)
            filtered_pred.append(p)

    print(f"Kept {len(filtered_true)} valid samples from {len(true_labels)} total.")

    # Accuracy với dữ liệu đã lọc
    correct = sum(p == t for p, t in zip(filtered_pred, filtered_true))
    total = len(filtered_true)
    accuracy = correct / total
    print(f"\nAccuracy (filtered): {accuracy:.4f} ({correct}/{total})")

    os.makedirs("result", exist_ok=True)
    
    # # Accuracy
    # correct = sum(p == t for p, t in zip(predicted_weak_labels, true_labels))
    # total = len(true_labels)
    # accuracy = correct / total
    # print(f"\nAccuracy: {accuracy:.4f} ({correct}/{total})")

    # os.makedirs("result", exist_ok=True)

    # # Raw Counts matrix
    # plot_and_save_confusion_matrix(
    #     y_true=true_labels,
    #     y_pred=predicted_labels,
    #     class_names=weak_class_names,
    #     normalize=False,
    #     save_path="result/confusion_matrix_raw.png",
    #     title="Confusion Matrix (Raw Counts)"
    # )

    # Normalized Matrix
    plot_and_save_confusion_matrix(
        y_true=true_labels,
        y_pred=predicted_weak_labels,
        class_names=weak_class_names,
        normalize=True,
        save_path="result/confusion_matrix_weak_seed1.png",
        title="Confusion Matrix Weak Seed 1"
    )

if __name__ == "__main__":
    main()
 