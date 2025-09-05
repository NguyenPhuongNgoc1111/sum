
from google import genai
import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from io import BytesIO
import time
import os
import glob
import sys
from datetime import datetime
import json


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

sys.stdout = Logger("result/log_probs")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# # ===== Config =====
# PROJECT_ID = "gen-lang-client-0942722340"
# MODEL_ID = "gemini-2.5-flash"
OUTPUT_DIR = "result/logprobs_output"

# # ===== Init Vertex AI client =====
# client = genai.Client(
#     vertexai=True,
#     project=PROJECT_ID,
#     location="global" 
# )

# ===== Extract logprobs helper =====
def extract_logprobs(response):
    log_data = []
    if response.candidates and response.candidates[0].logprobs_result:
        logprobs_result = response.candidates[0].logprobs_result
        for i, chosen in enumerate(logprobs_result.chosen_candidates):
            token_info = {
                "token": chosen.token,
                "logp": chosen.log_probability,
                "alternatives": []
            }
            if i < len(logprobs_result.top_candidates):
                for alt in logprobs_result.top_candidates[i].candidates:
                    if alt.token != chosen.token:
                        token_info["alternatives"].append({
                            "token": alt.token,
                            "logp": alt.log_probability
                        })
            log_data.append(token_info)
    return log_data

# ===== Classify image with logprobs =====
def classify_image(client, image_array, prompt, seed, image_id, max_retries=5):
    attempt = 0
    while attempt < max_retries:
        try:
            # Convert np.array → JPEG
            if image_array.dtype != np.uint8:
                image_array = (image_array * 255).clip(0, 255).astype(np.uint8)
            im = Image.fromarray(image_array)
            im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)
            buf = BytesIO()
            im.save(buf, format="JPEG")
            image_bytes = buf.getvalue()

            # Call Gemini
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[
                    genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    f"{prompt}\n[Seed: {seed}]"
                ],
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    seed=seed,
                    response_mime_type="application/json",
                    response_schema={"type": "STRING"},
                    response_logprobs=True,
                    logprobs=3,
                ),
            )

            # Parse output
            label = response.text.strip() if hasattr(response, "text") else "Unknown"
            return {
                "image_id": int(image_id),
                "seed": seed,
                "label": label,
                "logprobs": extract_logprobs(response)
            }

        except Exception as e:
            attempt += 1
            print(f"[Seed {seed}] Image {image_id} - Attempt {attempt} error: {e}")
            time.sleep(10)

    return {"image_id": int(image_id), "seed": seed, "label": "API_Overloaded", "logprobs": []}

# ===== Main pipeline =====
def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = genai.Client(api_key="AIzaSyCyJPBrUku8pD3aYnJPIB34tPI4rhXIeUk")

    # Load data
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()
    weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()
    prompt = f"Classify the image into one of the following {len(weak_class_names)} classes:\n({ ' / '.join(weak_class_names) })\nOutput only the class name."

    # Load danh sách id 125 ảnh
    image_ids = np.load("result/image_selection/vlm_certainty_(125_ids).npy")   # 125 ids 

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for seed_id in [1, 2, 3]:
        results = []
        for i in tqdm(image_ids, desc=f"Seed {seed_id}"):
            im_array = train_images[i]
            result = classify_image(client, im_array, prompt, seed=seed_id, image_id=i)
            results.append(result)

            # checkpoint mỗi ảnh
            with open(f"{OUTPUT_DIR}/seed{seed_id}_partial.json", "w") as f:
                json.dump(results, f, indent=2)

            time.sleep(2)  # giảm overload API

        # Save full kết quả cho seed này
        with open(f"{OUTPUT_DIR}/seed{seed_id}_results.json", "w") as f:
            json.dump(results, f, indent=2)

    print("Done all seeds.")

if __name__ == "__main__":
    main()
