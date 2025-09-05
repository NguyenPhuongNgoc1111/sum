import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
import os
from transformers import CLIPTokenizer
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
    def __init__(self, filename="result/log_full"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger("result/log_full")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# --- CLIP classifier ---
class CUB200_CLIP_Classifier:
    def __init__(self, class_names):
        self.class_names = class_names
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = "openai/clip-vit-large-patch14"

        # Load CLIP model
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_id, use_fast=True)

        # Tokenize text labels
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_id)
        prompts = [f"a photo of a {cls}" for cls in class_names]
        text_tokens = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.device)

        # Get text embeddings
        label_emb = self.model.get_text_features(**text_tokens).detach().cpu().numpy()
        label_emb /= np.linalg.norm(label_emb, axis=1, keepdims=True)
        self.label_emb = label_emb

    def classify_image(self, image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image_input = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)

        # Tính embedding ảnh mà không cần gradient
        with torch.no_grad():
            img_emb = self.model.get_image_features(image_input).detach().cpu().numpy()
        
        # Chuẩn hóa vector
        img_emb /= np.linalg.norm(img_emb, axis=1, keepdims=True)

        # Cosine similarity với label embedding
        scores = np.dot(img_emb, self.label_emb.T)
        pred_idx = np.argmax(scores)
        pred_score = scores[0, pred_idx]  # confidence score

        return self.class_names[pred_idx], pred_score

# Load
train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()
full_class_names = data_df.drop_duplicates('class')['class'].tolist()

# Khởi tạo CLIP classifier
cub_clip = CUB200_CLIP_Classifier(full_class_names)

# Danh sách lưu kết quả
pred_full_class = []
pred_full_score = []

# Loop qua từng ảnh
for i, img_array in enumerate(tqdm(train_images, desc="Classify........")):
    img_pil = Image.fromarray(img_array)
    pred_class, score = cub_clip.classify_image(img_pil)
    pred_full_class.append(pred_class)
    pred_full_score.append(score)

    print(f"Image {i}: Predicted class = {pred_class} | Score = {score:.3f}")

# Lưu kết quả vào npy
np.save("result/pred_full_class.npy", np.array(pred_full_class, dtype=object))
np.save("result/pred_full_score.npy", np.array(pred_full_score ))

print(f"Done! Saved {len(pred_full_class)} predictions to result/pred_full_class.npy and result/pred_full_score.npy")

# Map nhãn toàn bộ dataset từ index sang tên class đầy đủ
true_labels_raw = train_labels_full
true_labels = [full_class_names[idx] for idx in true_labels_raw]

# Đếm số lượng dự đoán đúng
correct_predictions = np.sum(np.array(pred_full_class) == np.array(true_labels))

# Tính độ chính xác
accuracy = (correct_predictions / len(train_images)) * 100

# print("\n--- Compare True label vs Predicted label (first 10 images) ---")
# for i in range(min(10, len(true_labels))):
#     print(f"Image {i}: True = {true_labels[i]} | Pred = {pred_full_class[i]} | Score = {pred_full_score[i]:.3f}")

print(f"\n--- Evaluation ---")
print(f"Number of correct predictions: {correct_predictions}/{len(train_images)}")
print(f"Accuracy: {accuracy:.2f}%")


# num_images = 10


# pred_full_class = []
# pred_full_score = []

# # Loop qua 10 ảnh đầu tiên
# for i, img_array in enumerate(tqdm(train_images[:num_images], desc="Classify........")):
#     img_pil = Image.fromarray(img_array)
#     pred_class, score = cub_clip.classify_image(img_pil)
#     pred_full_class.append(pred_class)
#     pred_full_score.append(score)

#     print(f"Image {i}: Predicted class = {pred_class} | Score = {score:.3f}")

# # Lưu kết quả
# np.save("result/pred_full_class.npy", np.array(pred_full_class, dtype=object))
# np.save("result/pred_full_score.npy", np.array(pred_full_score))

# # Lấy nhãn thực tế 10 ảnh đầu
# true_labels_raw = train_labels_full[:num_images]
# true_labels = [full_class_names[idx] for idx in true_labels_raw]

# # Đếm dự đoán đúng
# correct_predictions = np.sum(np.array(pred_full_class) == np.array(true_labels))
# accuracy = (correct_predictions / num_images) * 100

# # In kết quả
# print(f"\n--- Evaluation (first {num_images} images) ---")
# for i in range(num_images):
#     print(f"Image {i}: True = {true_labels[i]} | Pred = {pred_full_class[i]} | Score = {pred_full_score[i]:.3f}")

# print(f"\nNumber of correct predictions: {correct_predictions}/{num_images}")
# print(f"Accuracy: {accuracy:.2f}%")

