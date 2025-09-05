import numpy as np
import matplotlib.pyplot as plt
from cub200_local import load_cub_2011_train_test_as_numpy


def plot_accuracy_pie(true_labels, pred_labels, title, save_path):
    """
    So sánh true_labels và pred_labels → tính accuracy, vẽ pie chart.
    """
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    n_total = len(true_labels)
    n_correct = np.sum(true_labels == pred_labels)
    n_wrong = n_total - n_correct
    accuracy = n_correct / n_total

    # Pie chart
    sizes = [n_correct, n_wrong]
    labels = [f"Correct ({n_correct}/{n_total})", f"Wrong ({n_wrong}/{n_total})"]
    colors = ['dodgerblue', 'tomato']

    fig, ax = plt.subplots(figsize=(6,6))
    wedges, texts, autotexts = ax.pie(
        sizes,
        colors=colors,
        startangle=90,
        autopct='%1.1f%%',
        textprops={'fontsize': 13, 'color': 'white'},
        wedgeprops={'edgecolor': 'white'}
    )

    # Legend
    ax.legend(wedges, labels, title="Results", loc="upper right", fontsize=12)

    ax.set_title(f"{title}\nAccuracy = {accuracy*100:.2f}%", fontsize=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Saved: {save_path}")


# === Load data ===
seed = 1

# --- Weak labels ---
weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True)
predicted_weak_labels = np.load(f"result/weak_labels_seed{seed}.npy", allow_pickle=True)
_, _, train_labels_weak, _, _, train_labels_full, _ = load_cub_2011_train_test_as_numpy()

# Ground truth weak labels (string)
true_labels_weak = [weak_class_names[i] for i in train_labels_weak]

# Dự đoán weak labels (map int → string, giữ nguyên nếu là "Unknown")
predicted_weak_labels = [
    weak_class_names[i] if isinstance(i, int) else i
    for i in predicted_weak_labels
]


# --- Full labels ---
full_class_names = np.load("result/full_class_names.npy", allow_pickle=True)
predicted_full_labels = np.load(f"result/full_labels_seed{seed}.npy", allow_pickle=True)

# Ground truth full labels (string)
true_labels_full = [full_class_names[i] for i in train_labels_full]

# Dự đoán full labels
predicted_full_labels = [
    full_class_names[i] if isinstance(i, int) else i
    for i in predicted_full_labels
]


# === Vẽ biểu đồ ===
plot_accuracy_pie(true_labels_weak, predicted_weak_labels,
                  f"Weak Labels Accuracy Seed {seed}",
                  f"result/pie_accuracy_weak_seed{seed}.png")

plot_accuracy_pie(true_labels_full, predicted_full_labels,
                  f"Full Labels Accuracy Seed {seed}",
                  f"result/pie_accuracy_full_seed{seed}.png")
