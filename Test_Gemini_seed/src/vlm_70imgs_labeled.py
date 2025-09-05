from google import genai
import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
import pandas as pd
from tqdm import tqdm
from io import BytesIO
import time
import os
import glob
import sys
import random
from datetime import datetime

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

sys.stdout = Logger("result/log_5924")
print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ===  numpy → bytes JPEG ===
def to_uint8_image_bytes(img_array):
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img_array)
    im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)
    buffered = BytesIO()
    im.save(buffered, format="JPEG")
    return buffered.getvalue()

# === Classify ============
def classify_single_seed(client, image_bytes, few_shot_examples, seed, image_id, valid_labels, max_retries=5):
    attempt = 0

    class_list_str = " / ".join(valid_labels)

    while attempt < max_retries:
        try:
            contents = []

            # # ========== Shuffle================
            # shuffled_examples = few_shot_examples.copy()
            # random.shuffle(shuffled_examples)


            # Few-shot examples
            for ex in few_shot_examples:
                contents.append(genai.types.Part.from_bytes(data=ex["image_bytes"], mime_type="image/jpeg"))
                contents.append(f"This image belongs to class: {ex['label']}")

            # Predict image
            contents.append(genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))

            # Prompt
            prompt = (
                f"Classify the image into one of the following {len(valid_labels)} classes:\n"
                f"({class_list_str})\n"
                "Output only the class name."
            )
            contents.append(prompt)

            # API
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=contents,
                config=genai.types.GenerateContentConfig(temperature=0.0, seed=seed),
            )

            label = response.text.strip() if response and hasattr(response, "text") else None

            if label:
                # Bug Unknown
                if any(label.lower() == v.lower() for v in valid_labels):
                    return label
                else:
                    return "Unknown"
            else:
                return "Empty_Response"

        except Exception as e:
            attempt += 1
            print(f"[Seed {seed}] Image {image_id} - Attempt {attempt}/{max_retries} error: {e}")
            wait_time = 60 if "quota" in str(e).lower() else min(5 * attempt, 60)
            time.sleep(wait_time)

    return "API_Overloaded"


# === Merge batch
def merge_seed_batches_to_npy(seed_id, expected_batches=None, expected_images=None):
    all_labels = []
    batch_files = sorted(
       [
            f for f in glob.glob(f"result/weak_batches_output_5924/weak_batches_output_5924_seed{seed_id}/seed{seed_id}_batch*.npy")
            if not f.endswith(".tmp.npy")
        ],
        key=lambda x: int(os.path.basename(x).split("_batch")[1].split(".npy")[0])
    )

    print(f"[Seed {seed_id}] Found {len(batch_files)} batch files")
    if expected_batches is not None and len(batch_files) != expected_batches:
        print(f"Warning: Expected {expected_batches} batches but found {len(batch_files)}.")

    for f in batch_files:
        labels = np.load(f, allow_pickle=True).tolist()
        all_labels.extend(labels)

    if expected_images is not None and len(all_labels) != expected_images:
        print(f"Warning: Merged labels count = {len(all_labels)}, but expected {expected_images}.")

    # Save npy
    os.makedirs("result", exist_ok=True)
    merged_file_npy = f"result/weak_batches_output_5924_seed{seed_id}.npy"
    np.save(merged_file_npy, np.array(all_labels, dtype=object))

    # # Save  csv
    # merged_file_csv = f"result/weak_labels_seed{seed_id}.csv"
    # pd.DataFrame({"image_id": range(len(all_labels)), "label": all_labels}).to_csv(merged_file_csv, index=False)

    print(f"[Seed {seed_id}] Saved merged .npy → {merged_file_npy}")
    # print(f"[Seed {seed_id}] Saved merged .csv → {merged_file_csv}")
    return all_labels

# === Main ===
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = genai.Client(api_key="AIzaSyCyJPBrUku8pD3aYnJPIB34tPI4rhXIeUk")

    # Load data
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()
    
    # Fewshot file
    support_info = np.load("result/support_manual.npy", allow_pickle=True)
    support_ids = [item['id'] for item in support_info]

    weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()
    # class_list_str = " / ".join(weak_class_names)

    # few-shot examples
    few_shot_examples = []
    for item in support_info:
        img_bytes = to_uint8_image_bytes(train_images[item['id']])
        few_shot_examples.append({
            "image_bytes": img_bytes,
            "label": item['label']
        })

    # 5924 imgs
    all_ids = list(range(len(train_images)))
    remaining_ids = [i for i in all_ids if i not in support_ids]

    batch_size = 100
    num_batches = (len(remaining_ids) + batch_size - 1) // batch_size

    os.makedirs("result/weak_batches_output_5924", exist_ok=True)
    for seed_id in [1]: 
        os.makedirs(f"result/weak_batches_output_5924/weak_batches_output_5924_seed{seed_id}", exist_ok=True)

    for seed_id in [1]:
        print(f"\n=== Processing all batches for seed {seed_id} ===")
        for batch_idx in range(num_batches):
            batch_file_path = f"result/weak_batches_output_5924/weak_batches_output_5924_seed{seed_id}/seed{seed_id}_batch{batch_idx+1}.npy"
            if os.path.exists(batch_file_path):
                print(f"Seed {seed_id} batch {batch_idx+1} already done, skipping...")
                continue

            start = batch_idx * batch_size
            end = min((batch_idx + 1) * batch_size, len(remaining_ids))
            batch_ids = remaining_ids[start:end]
            predicted_labels = []

            for img_id in tqdm(batch_ids, desc=f"Seed {seed_id} batch {batch_idx+1}"):
                image_bytes = to_uint8_image_bytes(train_images[img_id])

                
                pred = classify_single_seed(client, image_bytes, few_shot_examples, seed=seed_id, image_id=img_id, valid_labels=weak_class_names)
                predicted_labels.append(pred)
                if pred == "API_Overloaded":
                    print(f"Seed {seed_id} - Image {img_id}: API overloaded, need retry.")
                np.save(batch_file_path + ".tmp.npy", np.array(predicted_labels, dtype=object))
                time.sleep(1)  # overload API

            np.save(batch_file_path, np.array(predicted_labels, dtype=object))
            print(f"Saved seed{seed_id} batch{batch_idx+1}")

    # Merge
    for seed_id in [1]:
        _ = merge_seed_batches_to_npy(seed_id)

if __name__ == "__main__":
    main()
