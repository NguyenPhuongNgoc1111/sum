import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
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
    
    weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True)
    predicted_weak_labels = np.load("result/weak_labels_seed1.npy", allow_pickle=True)

    # Add the class 'Unknown'
    unknown_label = "Unknown"
    if unknown_label not in weak_class_names:
        weak_class_names.append(unknown_label)
    unknown_index = len(weak_class_names) - 1

    # Load 
    _, _, train_labels_weak, _, _, _, _ = load_cub_2011_train_test_as_numpy()

    #  predicted_weak_labels : string → index
    predicted_weak_labels_idx = []
    for label in predicted_weak_labels:
        try:
            idx = weak_class_names.index(label)
        except ValueError:
            idx = unknown_index  # gán vào "Unknown"
        predicted_weak_labels_idx.append(idx)


    true_labels = train_labels_weak

    # Accuracy: những cái dự đoán sai, kể cả Unknown, đều tính là sai
    correct = sum(p == t for p, t in zip(predicted_weak_labels_idx, true_labels))
    total = len(true_labels)
    accuracy = correct / total
    print(f"\nAccuracy (with Unknown): {accuracy:.4f} ({correct}/{total})")

    # invalid label nums
    unknown_count = predicted_weak_labels_idx.count(unknown_index)
    print(f"Number of completely misclassified labels (Unknown): {unknown_count} ({unknown_count/total:.2%})")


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
