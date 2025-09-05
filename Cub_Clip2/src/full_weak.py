import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
from tqdm import tqdm
import os
from datetime import datetime
import time
import sys
import random

SEED = 42 
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

os.makedirs("result", exist_ok=True)


# === Logging
class Logger(object):
    def __init__(self, filename="result/log_dual"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger("result/log_dual")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# --- CLIP classifier (dual: weak + full) ---
class CUB200_CLIP_Classifier:
    def __init__(self, full_class_names, full_to_weak_list):
        self.full_class_names = full_class_names
        self.full_to_weak_list = full_to_weak_list
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = "openai/clip-vit-large-patch14"

        # Load CLIP
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_id, use_fast=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_id)

        # === Tạo prompts: weak + full
        prompts = [
            f"a photo of a {full}, which is a kind of {weak}"
            for full, weak in zip(full_class_names, full_to_weak_list)
        ]
        text_tokens = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.device)

        # Embedding text
        label_emb = self.model.get_text_features(**text_tokens).detach().cpu().numpy()
        label_emb /= np.linalg.norm(label_emb, axis=1, keepdims=True)
        self.label_emb = label_emb

        # Lưu mapping prompt -> (weak, full)
        self.prompt_map = list(zip(full_to_weak_list, full_class_names))

    def classify_image(self, image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image_input = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)

        with torch.no_grad():
            img_emb = self.model.get_image_features(image_input).detach().cpu().numpy()

        img_emb /= np.linalg.norm(img_emb, axis=1, keepdims=True)
        scores = np.dot(img_emb, self.label_emb.T)

        pred_idx = np.argmax(scores)
        pred_score = scores[0, pred_idx]

        weak_label, full_label = self.prompt_map[pred_idx]

        return weak_label, full_label, pred_score


# --- Load dữ liệu ---
train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

# Lấy danh sách tên lớp
full_class_names = data_df.drop_duplicates("class")["class"].tolist()
full_to_weak_list = data_df.drop_duplicates("class")["suffix"].tolist()

# Khởi tạo classifier
cub_clip = CUB200_CLIP_Classifier(full_class_names, full_to_weak_list)


# --- Chạy classification ---
pred_weak_class = []
pred_full_class = []
pred_score = []

for i, img_array in enumerate(tqdm(train_images, desc="Classify........")):
    img_pil = Image.fromarray(img_array)
    weak_cls, full_cls, score = cub_clip.classify_image(img_pil)
    pred_weak_class.append(weak_cls)
    pred_full_class.append(full_cls)
    pred_score.append(score)

    print(f"Image {i}: Weak={weak_cls} | Full={full_cls} | Score={score:.3f}")


# --- Lưu kết quả ---
np.save("result/pred_weak_class.npy", np.array(pred_weak_class, dtype=object))
np.save("result/pred_full_class.npy", np.array(pred_full_class, dtype=object))
np.save("result/pred_score.npy", np.array(pred_score))

print(f"Done! Saved {len(pred_weak_class)} predictions to result/ folder")


# --- Evaluation (weak labels) ---
true_labels_raw = train_labels_weak
weak_class_names = data_df.drop_duplicates("suffix")["suffix"].tolist()
true_labels_weak = [weak_class_names[idx] for idx in true_labels_raw]

correct_predictions_weak = np.sum(np.array(pred_weak_class) == np.array(true_labels_weak))
accuracy_weak = (correct_predictions_weak / len(train_images)) * 100

print(f"\n--- Evaluation (weak) ---")
print(f"Number of correct predictions: {correct_predictions_weak}/{len(train_images)}")
print(f"Accuracy: {accuracy_weak:.2f}%")

# --- Evaluation (full labels) ---
true_labels_raw_full = train_labels_full
full_class_names = data_df.drop_duplicates("class")["class"].tolist()
true_labels_full = [full_class_names[idx] for idx in true_labels_raw_full]

correct_predictions_full = np.sum(np.array(pred_full_class) == np.array(true_labels_full))
accuracy_full = (correct_predictions_full / len(train_images)) * 100

print(f"\n--- Evaluation (weak) ---")
print(f"Number of correct predictions: {correct_predictions_full}/{len(train_images)}")
print(f"Accuracy: {accuracy_full:.2f}%")