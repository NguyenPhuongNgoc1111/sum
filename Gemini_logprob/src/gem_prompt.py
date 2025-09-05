import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
import json
import sys
import time
import os
import glob
from tqdm import tqdm
from io import BytesIO
from google import genai
from datetime import datetime

# ==================== CONFIGURATION ====================
CONFIG = {
    "SEEDS": [1, 11, 42],
    "BATCH_SIZE": 100,
    "MAX_RETRIES": 5,
    "API_SLEEP_SECONDS": 1,
    "RETRY_SLEEP_SECONDS": 10,
    "BASE_RESULT_DIR": "result",
    "WEAK_BATCHES_DIR": "weak_batches_output",
    "MODEL_NAME": "gemini-2.0-flash"
}

save_dir = os.path.join("result", "prompt_confident_or_not")
os.makedirs(save_dir, exist_ok= True)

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

os.makedirs("result", exist_ok=True)
sys.stdout = Logger(os.path.join(save_dir,"log"))

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ==================== Hàm gọi Gemini ====================
def classify_image(client, image_array, prompt, seed, image_id, max_retries):
    attempt = 0
    while attempt < max_retries:
        try:
            # convert ảnh sang JPEG
            if image_array.dtype != np.uint8:
                image_array = (image_array * 255).clip(0, 255).astype(np.uint8)

            im = Image.fromarray(image_array)
            im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)
            buf = BytesIO()
            im.save(buf, format="JPEG")
            image_bytes = buf.getvalue()

            response_raw = client.models.generate_content(
                model=CONFIG["MODEL_NAME"],
                contents=[
                    genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    f"{prompt}\n[Seed: {seed}]"
                ],
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    seed=seed,
                    response_mime_type="text/plain",
                )
            )

            response = {
                "image_id": int(image_id),
                "seed": seed,
                "label": response_raw.text.strip()
            }
            return response

        except Exception as e:
            attempt += 1
            print(f"[Seed {seed}] Image {image_id} - Attempt {attempt} error: {e}")
            time.sleep(CONFIG["RETRY_SLEEP_SECONDS"] * (2 ** attempt))
            if attempt >= max_retries:
                return {
                    "image_id": int(image_id),
                    "seed": seed,
                    "label": "API_Overloaded"
                }
            continue

# ==================== Main ====================
def main():
    client = genai.Client(api_key="AIzaSyCyJPBrUku8pD3aYnJPIB34tPI4rhXIeUk") 

    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

    weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()
    class_list_str = " / ".join(weak_class_names)

    prompt = f"""Your task is to assess your confidence about classifying this image. Do not provide a classification.

Consider the following list of {len(weak_class_names)} classes:
{class_list_str}

Can you confidently assign one of the labels from this list to the image?

- If you are highly confident, respond with only one word: Confident

- If you have any hesitation (e.g., the image is blurry, the subject is obscured, or it does not fit any class well), respond with only one word: Not Confident

Do not provide any other explanation or text."""

    batch_size = CONFIG["BATCH_SIZE"]
    num_batches = (len(train_images) + batch_size - 1) // batch_size

    for seed_id in CONFIG["SEEDS"]:
        confident_ids = []
        not_confident_ids = []
        all_labels = []

        print(f"\n=== Processing all batches for seed {seed_id} ===")

        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = min((batch_idx + 1) * batch_size, len(train_images))
            print(f"Seed {seed_id} batch {batch_idx+1}/{num_batches} (images {start} to {end-1})")

            for i in tqdm(range(start, end), desc=f"Seed {seed_id} batch {batch_idx+1}"):
                im_array = train_images[i]
                response = classify_image(client, im_array, prompt, seed=seed_id, image_id=i, max_retries=CONFIG["MAX_RETRIES"])

                label = response["label"]
                all_labels.append([i, label])

                if label == "Confident":
                    confident_ids.append(i)
                elif label == "Not Confident":
                    not_confident_ids.append(i)

                time.sleep(CONFIG["API_SLEEP_SECONDS"])

        # === Save results ===

        np.save(os.path.join(save_dir,f"all_labels_seed{seed_id}.npy"), np.array(all_labels, dtype=object))
        np.save(os.path.join(save_dir,f"confident_ids_seed{seed_id}.npy"), np.array(confident_ids, dtype=int))
        np.save(os.path.join(save_dir,f"not_confident_ids_seed{seed_id}.npy"), np.array(not_confident_ids, dtype=int))

        print(f"\n[Seed {seed_id}] Confident count: {len(confident_ids)}")
        print(f"[Seed {seed_id}] Not Confident count: {len(not_confident_ids)}")
        print(f"[Seed {seed_id}] Total processed: {len(all_labels)}/{len(train_images)}")

    print("\nDone.")

if __name__ == "__main__":
    main()
