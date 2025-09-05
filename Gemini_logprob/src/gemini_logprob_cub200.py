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
import math
from io import BytesIO
from google import genai
from datetime import datetime


# ==================== CONFIGURATION ====================
CONFIG = {
    "SEEDS": [1],
    "BATCH_SIZE": 100,
    "CONFIDENCE_THRESHOLD": 0.90,
    "MAX_RETRIES": 5,
    "API_SLEEP_SECONDS": 1,
    "RETRY_SLEEP_SECONDS": 10,
    "BASE_RESULT_DIR": "result",
    "WEAK_BATCHES_DIR": "weak_batches_output",
    "MODEL_NAME": "gemini-2.0-flash"
}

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
sys.stdout = Logger("result/log")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ==================== Hàm phân loại ảnh ====================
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

            # không dùng schema, để model trả text tự do
            response_raw = client.models.generate_content(
                model= CONFIG["MODEL_NAME"] ,
                contents=[
                    genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    f"{prompt}\n[Seed: {seed}]"
                ],
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    seed=seed,
                    response_mime_type="text/plain",
                    response_logprobs=True,
                    logprobs=3,
                )
            )
            # simplify dict để dễ log/save
            response = {
                "image_id": int(image_id),
                "seed": seed,
                "label": response_raw.text.strip(),
                "logprobs": response_raw.candidates[0].logprobs_result if hasattr(response_raw.candidates[0], "logprobs_result") else []
            }

            return response, response_raw

        except Exception as e:
            attempt += 1
            print(f"[Seed {seed}] Image {image_id} - Attempt {attempt} error: {e}")
            time.sleep(CONFIG["RETRY_SLEEP_SECONDS"] * (2 ** attempt))
            if attempt >= max_retries:
            # trong except, khi attempt >= max_retries:
                return {
                    "image_id": int(image_id),
                    "seed": seed,
                    "label": "API_Overloaded",
                    "logprobs": []
                }, None
            continue


# ==================== Hàm trích xuất logprobs ====================
def extract_logprobs(response):
    log_data = []
    if response.candidates and response.candidates[0].logprobs_result:
        logprobs_result = response.candidates[0].logprobs_result
        if hasattr(logprobs_result, 'chosen_candidates') and hasattr(logprobs_result, 'top_candidates'):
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

# ==================== Confidence score =====================

def get_final_label_confidence(response_raw):
    """
    Lấy label mà model output ra trực tiếp và tính xác suất confidence từ logprobs.
    """
    # kiểm tra response_raw tồn tại và có candidate + logprobs
    if response_raw is None or not (response_raw.candidates and response_raw.candidates[0].logprobs_result):
        return None, None

    final_label = response_raw.text.strip()
    logprobs_result = response_raw.candidates[0].logprobs_result

    # lấy logprob trung bình của tất cả token đã chọn
    avg_logprob = np.mean([t.log_probability for t in logprobs_result.chosen_candidates])
    confidence = math.exp(avg_logprob)  # đổi từ logprob sang xác suất

    return final_label, confidence



# ==================== Hàm gộp batch npy ====================
def merge_seed_batches_to_npy(seed_id, expected_batches=None, expected_images=None):
    all_labels = []
    batch_files = sorted(
        [
            f for f in glob.glob(f"result/weak_batches_output/weak_batches_output_seed{seed_id}/seed{seed_id}_batch*.npy")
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
        print(f"Warning: Merged label count = {len(all_labels)}, but expected {expected_images}.")

    os.makedirs("result", exist_ok=True)
    merged_file_npy = f"result/weak_labels_seed{seed_id}.npy"
    np.save(merged_file_npy, np.array(all_labels, dtype=object))

    print(f"[Seed {seed_id}] Saved merged .npy file → {merged_file_npy}")
    return all_labels

# ==================== Xử lý chính ====================
def main():
    client = genai.Client(api_key="AIzaSyCyJPBrUku8pD3aYnJPIB34tPI4rhXIeUk") 

    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

    weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()
    class_list_str = " / ".join(weak_class_names)
    prompt = f"Classify the image into one of the following {len(weak_class_names)} classes:\n({class_list_str})\nOutput only the class name."

    batch_size = CONFIG["BATCH_SIZE"]
    num_batches = (len(train_images) + batch_size - 1) // batch_size


    for seed_id in CONFIG["SEEDS"]:
        os.makedirs(f"result/weak_batches_output/weak_batches_output_seed{seed_id}", exist_ok=True)
        os.makedirs(f"result/logprobs_output/seed{seed_id}", exist_ok=True)
        
        accepted_count_per_seed = 0
        none_cfd_score = 0
        high_confidence_data = []
        low_confidence_data = []
        all_confidence_data = []
        all_labels = []

        print(f"\n=== Processing all batches for seed {seed_id} ===")

        for batch_idx in range(num_batches):
        # Chuẩn bị thư mục batch và đường dẫn lưu
            batch_dir = os.path.join(CONFIG["BASE_RESULT_DIR"], CONFIG["WEAK_BATCHES_DIR"], f"weak_batches_output_seed{seed_id}")
            os.makedirs(batch_dir, exist_ok=True)

            batch_file_path_npy = os.path.join(batch_dir, f"seed{seed_id}_batch{batch_idx+1}.npy")
            batch_file_path_json = os.path.join(CONFIG["BASE_RESULT_DIR"], "logprobs_output", f"seed{seed_id}", f"batch{batch_idx+1}.json")
            os.makedirs(os.path.dirname(batch_file_path_json), exist_ok=True)

            if os.path.exists(batch_file_path_npy):
                print(f"Seed {seed_id} batch {batch_idx+1} finished, skipping...")
                labels_from_file = np.load(batch_file_path_npy, allow_pickle=True).tolist()
                all_labels.extend(labels_from_file)
                continue

            start = batch_idx * batch_size
            end = min((batch_idx + 1) * batch_size, len(train_images))
            print(f"Seed {seed_id} batch {batch_idx+1}/{num_batches} (images from {start} to {end - 1})")

            batch_labels_for_npy = []
            batch_results_for_json = []

            for i in tqdm(range(start, end), desc=f"Seed {seed_id} batch {batch_idx+1}"):
                im_array = train_images[i]

                response, response_raw = classify_image(client, im_array, prompt, seed=seed_id, image_id=i, max_retries=CONFIG["MAX_RETRIES"])

                if response["label"] == "API_Overloaded":
                    label_to_save = "API_Overloaded"
                    confidence_score = None
                    cleaned_label = "API_Overloaded"
                else:
                    final_label, confidence_score = get_final_label_confidence(response_raw)
                    cleaned_label = final_label.strip('"') if final_label else "UNKNOWN"
                    label_to_save = cleaned_label

                # Luôn lưu nhãn model trả về
                batch_labels_for_npy.append([i, label_to_save])
                all_labels.append([i, label_to_save])

                # Ghi JSON chi tiết
                pred_result = {
                    "image_id": int(i),
                    "seed": seed_id,
                    "final_label": cleaned_label,
                    "confidence_score": confidence_score,
                    "logprobs": extract_logprobs(response_raw) if response_raw else []
                }
                batch_results_for_json.append(pred_result)

                # Thống kê confidence
                if confidence_score is None:
                    none_cfd_score += 1
                else:
                    if confidence_score >= CONFIG["CONFIDENCE_THRESHOLD"]:
                        high_confidence_data.append([i, cleaned_label, confidence_score])
                        accepted_count_per_seed += 1
                    else:
                        low_confidence_data.append([i, cleaned_label, confidence_score])

                all_confidence_data.append([i, cleaned_label, confidence_score])

                time.sleep(CONFIG["API_SLEEP_SECONDS"])

            # Save batch
            np.save(batch_file_path_npy, np.array(batch_labels_for_npy, dtype=object))
            with open(batch_file_path_json, "w", encoding="utf-8") as f:
                json.dump(batch_results_for_json, f, ensure_ascii=False, indent=2)
                
        # === Save final aggregated results for this seed ===
        print("\nMerging all batch files for final output...")
        merge_seed_batches_to_npy(
            seed_id=seed_id,
            expected_batches=num_batches,
            expected_images=len(train_images)
        )

        np.save(f"result/high_confidence_seed{seed_id}.npy", np.array(high_confidence_data, dtype=object))
        np.save(f"result/low_confidence_seed{seed_id}.npy", np.array(low_confidence_data, dtype=object))
        np.save(f"result/all_confidences_seed{seed_id}.npy", np.array(all_confidence_data, dtype=object))

        print(f"\n[Seed {seed_id}] Tổng số ảnh có confidence ≥ {CONFIG['CONFIDENCE_THRESHOLD']}: {len(high_confidence_data)}")
        print(f"[Seed {seed_id}] Tổng số ảnh có confidence < {CONFIG['CONFIDENCE_THRESHOLD']}: {len(low_confidence_data)}")
        print(f"[Seed {seed_id}] Tổng số ảnh không tính được logprob: {none_cfd_score}")
        print(f"[Seed {seed_id}] Tổng số ảnh model đã trả về nhãn: {len(all_labels)}/{len(train_images)}")

    print("\nDone")


if __name__ == "__main__":
    main()
