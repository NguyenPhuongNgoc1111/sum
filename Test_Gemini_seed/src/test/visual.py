import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns

# Load data
df = pd.read_csv("result/weak_labels_3seed_final.csv")

# ====== PHẦN 1: Bảng tô màu ======
def highlight_disagreements(row):
    labels = row[["seed1_label", "seed2_label", "seed3_label"]].tolist()
    most_common = max(set(labels), key=labels.count)
    colors = []
    for label in labels:
        if label == most_common and row["need_human"] == False:
            colors.append("background-color: lightgreen")
        else:
            colors.append("background-color: lightcoral")
    colors += [""] * 2  # final_label, need_human
    return colors

styled_df = df.style.apply(highlight_disagreements, axis=1)
styled_df.to_html("result/Visualize/weak_labels_colored.html")
print("Saved colored table: result/Visualize/weak_labels_colored.html")

# ====== PHẦN 2: Biểu đồ số liệu ======
# Thống kê số ảnh cần human
count_human = df["need_human"].sum()
count_auto = len(df) - count_human
print(f"Auto label: {count_auto}, Need human: {count_human}")

plt.figure(figsize=(5,4))
sns.barplot(x=["Auto-label", "Need Human"], y=[count_auto, count_human], palette=["green", "red"])
plt.title("Số lượng ảnh gán nhãn tự động và cần annotator")
plt.savefig("result/Visualize/human_vs_auto_bar.png")
plt.close()

# Bar chart cho 1 ảnh (ví dụ ảnh id=0)
def plot_label_distribution(row):
    labels = [row["seed1_label"], row["seed2_label"], row["seed3_label"]]
    unique, counts = np.unique(labels, return_counts=True)
    plt.figure()
    sns.barplot(x=unique, y=counts)
    plt.title(f"Image {row['image_id']} label counts")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.show()

# plot_label_distribution(df.iloc[0])  # Bỏ comment nếu muốn thử