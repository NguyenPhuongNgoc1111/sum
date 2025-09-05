from google import genai
import torch
import numpy as np
from PIL import Image
from cub200_local import load_cub_2011_train_test_as_numpy
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from io import BytesIO
import time
import os
import glob
import sys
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

sys.stdout = Logger("result/log")

print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# === Hàm classify 1 ảnh với 1 seed có retry ===
def classify_single_seed(client, image_bytes, prompt, seed, image_id, max_retries=5):
    attempt = 0
    while attempt < max_retries:
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[
                    genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    f"{prompt}\n[Seed: {seed}]"
                ],
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    seed=seed
                ),
            )
            label = response.text.strip() if response and hasattr(response, "text") else None
            return label if label else "Unknown"
        
        except Exception as e:
            attempt += 1
            err_msg = str(e)
            error_log = f"[Seed {seed}] Image {image_id} - Attempt {attempt}/{max_retries} error: {err_msg}"
            print(error_log)

            # Chọn thời gian chờ tùy lỗi
            if "quota" in err_msg.lower():
                wait_time = 60
            elif any(code in err_msg for code in ["502", "503"]) or "bad gateway" in err_msg.lower():
                wait_time = min(5 * attempt, 60)  # Tăng dần, tối đa 60s
            else:
                wait_time = 10

            print(f"Retrying in {wait_time}s...\n")
            time.sleep(wait_time)

    # Nếu retry hết mà vẫn lỗi → trả về "API_Overloaded" để phân biệt
    return "API_Overloaded"



# === Hàm gộp batch npy thành 1 npy + csv duy nhất per seed (có kiểm tra an toàn) ===
def merge_seed_batches_to_npy(seed_id, expected_batches=None, expected_images=None):
    all_labels = []
    batch_files = sorted(
        [
            f for f in glob.glob(f"result/weak_batches_output/weak_batches_output_seed{seed_id}/seed{seed_id}_batch*.npy")
            if not f.endswith(".tmp.npy")  # bỏ file tạm
        ],
        key=lambda x: int(os.path.basename(x).split("_batch")[1].split(".npy")[0])
    )

    print(f"[Seed {seed_id}] Found {len(batch_files)} batch files")
    if expected_batches is not None and len(batch_files) != expected_batches:
        print(f"⚠ Warning: Expected {expected_batches} batches but found {len(batch_files)}.")

    for f in batch_files:
        labels = np.load(f, allow_pickle=True).tolist()
        all_labels.extend(labels)

    if expected_images is not None and len(all_labels) != expected_images:
        print(f"⚠ Warning: Merged labels count = {len(all_labels)}, but expected {expected_images}.")

    # Save as npy
    os.makedirs("result", exist_ok=True)
    merged_file_npy = f"result/weak_labels_seed{seed_id}.npy"
    np.save(merged_file_npy, np.array(all_labels, dtype=object))

    ## Save as csv
    #merged_file_csv = f"result/weak_labels_seed{seed_id}.csv"
    #pd.DataFrame({"image_id": range(len(all_labels)), "label": all_labels}).to_csv(merged_file_csv, index=False)

    print(f"[Seed {seed_id}] Saved merged .npy → {merged_file_npy}")
    #print(f"[Seed {seed_id}] Saved merged .csv → {merged_file_csv}")
    return all_labels



# === Main processing ===
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = genai.Client(api_key="AIzaSyCyJPBrUku8pD3aYnJPIB34tPI4rhXIeUk")

    # Load data
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

    weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()
    class_list_str = " / ".join(weak_class_names)
    prompt = f"Classify the image into one of the following {len(weak_class_names)} classes:\n({class_list_str})\nOutput only the class name."

    batch_size = 100
    num_batches = (len(train_images) + batch_size - 1) // batch_size


    os.makedirs("result/weak_batches_output", exist_ok=True)
    for seed_id in [1, 2, 3, 11, 42]:
        os.makedirs(f"result/weak_batches_output/weak_batches_output_seed{seed_id}", exist_ok=True)


    for seed_id in [1, 2, 3, 11, 42]:
        print(f"\n=== Processing all batches for seed {seed_id} ===")
        for batch_idx in range(num_batches):
            batch_file_path = f"result/weak_batches_output/weak_batches_output_seed{seed_id}/seed{seed_id}_batch{batch_idx+1}.npy"

            # Resume nếu batch đã xử lý
            if os.path.exists(batch_file_path):
                print(f"Seed {seed_id} batch {batch_idx+1} already done, skipping...")
                continue

            start = batch_idx * batch_size
            end = min((batch_idx + 1) * batch_size, len(train_images))
            print(f"Seed {seed_id} batch {batch_idx+1}/{num_batches} (images {start} to {end - 1})")

            predicted_labels = []

            for idx_in_batch, i in enumerate(tqdm(range(start, end), desc=f"Seed {seed_id} batch {batch_idx+1}")):
                im_array = train_images[i]
                if im_array.dtype != np.uint8:
                    im_array = (im_array * 255).clip(0, 255).astype(np.uint8)

                im = Image.fromarray(im_array)
                im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)
                buffered = BytesIO()
                im.save(buffered, format="JPEG")
                image_bytes = buffered.getvalue()

                pred = classify_single_seed(client, image_bytes, prompt, seed=seed_id, image_id=i)
                predicted_labels.append(pred)

                # Nếu API bị quá tải, log riêng
                if pred == "API_Overloaded":
                    print(f"Seed {seed_id} - Image {i}: API overloaded, need retry.")

                # Checkpoint ngay mỗi ảnh
                np.save(batch_file_path + ".tmp.npy", np.array(predicted_labels, dtype=object))

                # Giảm delay xuống còn 2 giây
                time.sleep(2)

            # Lưu file hoàn chỉnh
            np.save(batch_file_path, np.array(predicted_labels, dtype=object))
            print(f"Saved seed{seed_id} batch{batch_idx+1}")



    # Gộp batch .npy thành 1 file cho từng seed
    merged_preds = {}
    for seed_id in [1, 2, 3, 11, 42]:
        merged_preds[seed_id] = merge_seed_batches_to_npy(seed_id)



#========================= Check Unknow======================= (Able to be deleted....just bug)

    # Sau khi đã merge_preds cho từng seed
    num_images = len(merged_preds[1])

    # Đếm số ảnh có "Unknown" cho từng seed
    for seed_id in [1, 2, 3, 11, 42]:
        unknown_count = sum(label == "Unknown" for label in merged_preds[seed_id])
        print(f"Seed {seed_id}: {unknown_count} images labeled as 'Unknown' out of {num_images}")

    # Đếm số ảnh 3 seed đồng nhất nhãn (loại bỏ Unknown)
    consistent_count = 0
    for i in range(num_images):
        labels = [merged_preds[seed][i] for seed in [1, 2, 3, 11, 42]]
        unique_labels = set(labels)
        if len(unique_labels) == 1 and "Unknown" not in unique_labels:
            consistent_count += 1

    print(f"Number of images with consistent labels (all 5 seeds agree and not 'Unknown'): {consistent_count}")
    print(f"Number of images with inconsistent or uncertain labels (need human): {num_images - consistent_count}")


#========================= Check Unknow=======================

    # Tạo CSV tổng hợp với cột final_label và need_human
    all_results = []
    for i in range(len(merged_preds[1])):
        preds = {seed: merged_preds[seed][i] for seed in [1, 2, 3, 11, 42]}
        unique_preds = set(preds.values())
        if len(unique_preds) == 1 and "Unknown" not in unique_preds:
            final_label = preds[1]
            need_human = False
        else:
            final_label = None
            need_human = True

        all_results.append({
            "image_id": i,
            "seed1_label": preds[1],
            "seed2_label": preds[2],
            "seed3_label": preds[3],
            "seed11_label": preds[11],
            "seed42_label": preds[42],
            "final_label": final_label,
            "need_human": need_human,
        })

    df = pd.DataFrame(all_results)
    os.makedirs("result", exist_ok=True)
    df.to_csv("result/vlm_preds_weak_labels_allseed_final.csv", index=False)
    print("\nSaved final CSV file")
    print(f"Total auto-labeled images : {df['need_human'].value_counts().get(False, 0)}, Need human: {df['need_human'].value_counts().get(True, 0)}")


if __name__ == "__main__":
    main()
