import numpy as np
import pandas as pd
import os
import sys
from datetime import datetime
from cub200_local import load_cub_2011_train_test_as_numpy

os.makedirs("result/true_false_confidence", exist_ok=True)

# === Logging
class Logger(object):
    def __init__(self, filename="result/true_false_confidence/log_prob_accuracy"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger("result/true_false_confidence/log_prob_accuracy")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

print("==================== all_confidence_seed1 ===================== ")

def main():
    # --- Load class names ---
    weak_class_names = np.load("result/weak_class_names.npy", allow_pickle=True).tolist()

    # --- Load ground truth ---
    _, _, train_labels_weak, _, _, _, _ = load_cub_2011_train_test_as_numpy()
    
    # --- Load predicted file ---
    predicted_info = np.load("result/all_confidences_seed1.npy", allow_pickle=True)  
    # mỗi row: [id, predicted_label, confidence]
    image_ids = predicted_info[:, 0].astype(int)
    predicted_labels = predicted_info[:, 1].tolist()

    # --- Ground truth (theo id ảnh trong predict) ---
    true_labels_idx = [train_labels_weak[i] for i in image_ids]
    true_labels = [weak_class_names[idx] for idx in true_labels_idx]

    # --- So sánh ---
    results = []
    for img_id, pred, true in zip(image_ids, predicted_labels, true_labels):
        results.append({
            "image_id": img_id,
            "true_label": true,
            "predicted_label": pred,
            "is_correct": pred == true
        })

    # --- Xuất CSV ---
    df = pd.DataFrame(results, columns=["image_id", "true_label", "predicted_label", "is_correct"])
    save_path = "result/true_false_confidence/all_confidences_accuracy.csv"
    df.to_csv(save_path, index=False, encoding="utf-8-sig")

    # --- Thống kê ---
    total = len(results)
    correct_count = sum(r["is_correct"] for r in results)
    wrong_count = total - correct_count

    print(f"Total compared: {total}")
    print(f"Correct: {correct_count}")
    print(f"Wrong: {wrong_count}")
    print(f"Accuracy: {correct_count/total:.4f}")
    print(f"Saved comparison CSV to {save_path}")

if __name__ == "__main__":
    main()

