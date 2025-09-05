" Few shot : Dạy Gemini các ảnh chính xác"


import os
import time
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from google import genai
import torch  # giữ lại nếu bạn thật sự cần dùng torch ở nơi khác
from cub200_local import load_cub_2011_train_test_as_numpy


# =========================
#        CONFIG
# =========================
MODEL_NAME = "gemini-2.0-flash"
SEED = 1
TEMPERATURE = 0.0
MAX_RETRIES = 5
BASE_SLEEP = 2.0           # ngủ giữa các ảnh (giảm để chạy nhanh hơn)
CHECKPOINT_EVERY = 20      # lưu checkpoint mỗi N ảnh
OUTPUT_DIR = "result/fewshot_need_human"
INPUT_CSV = "result/vlm_preds_weak_labels_allseed_final.csv"
COMPARE_CSV = os.path.join(OUTPUT_DIR, "compare_seed1_vs_fewshot.csv")
CHECKPOINT_CSV = "vlm_preds_fewshot_need_human.csv"

# Few-shot
SELECTED_IMAGE_IDS = [109, 137, 216, 301, 348]
CORRECT_LABELS     = ["Ani", "Auklet", "Auklet", "Blackbird", "Blackbird"]


# =========================
#   UTILS
# # =========================
# def require_api_key():
#     api_key = os.getenv("GOOGLE_API_KEY")
#     if not api_key:
#         raise RuntimeError("Missing GOOGLE_API_KEY. Please `export GOOGLE_API_KEY=...` before running.")
#     return api_key


def to_uint8_image_bytes(im_array: np.ndarray) -> bytes:
    """Convert HxWxC numpy array in [0,1] or [0,255] to JPEG bytes."""
    if im_array.dtype != np.uint8:
        im_array = (im_array * 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(im_array)
    im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)
    buff = BytesIO()
    im.save(buff, format="JPEG")
    return buff.getvalue()


def normalize_label(label: str) -> str:
    """Simple cleanup for model output."""
    return (label or "").strip().replace("\n", " ").replace("\r", " ").strip()


def snap_to_known_class(pred: str, class_list: list[str]) -> str:
    """
    Map model output to the closest class by exact or case-insensitive match.
    Nếu không khớp, trả về 'Unknown'.
    """
    if not pred:
        return "Unknown"
    pred_clean = normalize_label(pred)

    # exact match
    if pred_clean in class_list:
        return pred_clean

    # case-insensitive exact
    lower_map = {c.lower(): c for c in class_list}
    if pred_clean.lower() in lower_map:
        return lower_map[pred_clean.lower()]

    # rất thận trọng: tách chuỗi, lấy từ đầu nếu có dấu ':' hay '->'
    candidate = pred_clean.split(":")[0].split("->")[0].strip()
    if candidate in class_list:
        return candidate
    if candidate.lower() in lower_map:
        return lower_map[candidate.lower()]

    return "Unknown"


# =========================
#  MULTIMODAL FEW-SHOT
# =========================
def build_few_shot_contents_for_gemini(examples: list[dict], target_image_bytes: bytes,
                                       class_list: list[str]) -> list:
    """
    Trả về danh sách contents (ảnh+văn bản) đúng format cho Gemini:
    [ex1_image, "Label: ...", ex2_image, "Label: ...", ..., instruction_text, target_image, "Answer with one label..."]
    """
    # Few-shot pairs
    contents = []
    for ex in examples:
        contents.append(genai.types.Part.from_bytes(data=ex["image_bytes"], mime_type="image/jpeg"))
        contents.append(f"Label: {ex['label']}")

    # Instruction: giới hạn class
    class_list_str = " / ".join(class_list)
    instruction = (
        "You are a fine-grained bird classifier.\n"
        "Using the above few-shot examples (each image followed by its label), "
        "classify the NEXT image.\n"
        f"Choose ONLY one label from this list:\n{class_list_str}\n"
        "Output ONLY the label (no punctuation, no extra text)."
    )
    contents.append(instruction)

    # Target image + final instruction
    contents.append(genai.types.Part.from_bytes(data=target_image_bytes, mime_type="image/jpeg"))
    contents.append("Return only the label from the list.")
    return contents


def classify_with_retries(client: genai.Client, contents: list, seed: int,
                          max_retries: int = 5, image_id: int | str = "?") -> str:
    """
    Gọi Gemini kèm backoff. Trả về text hoặc 'API_Overloaded' khi thất bại.
    """
    attempt = 0
    while attempt < max_retries:
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=genai.types.GenerateContentConfig(
                    temperature=TEMPERATURE,
                    seed=seed,
                ),
            )
            label = resp.text if (resp and hasattr(resp, "text")) else ""
            return normalize_label(label) or "Unknown"
        except Exception as e:
            attempt += 1
            wait = min(60.0, (2 ** attempt))  # exponential backoff: 2s, 4s, 8s, ...
            print(f"[Seed {seed}] Image {image_id} attempt {attempt}/{max_retries} error: {e} → sleep {wait:.1f}s")
            time.sleep(wait)
    return "API_Overloaded"


# =========================
#         MAIN
# =========================
def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = genai.Client(api_key="AIzaSyBYyD9N0UYfc8quXOkAoO-wAbt-7pcSuFs")

    # Load kết quả bước 1
    df = pd.read_csv(INPUT_CSV)

    # Lọc need_human và giữ seed1_label
    need_human_df = df[df["need_human"] == True].copy()
    need_human_df = need_human_df[["image_id", "seed1_label", "need_human"]].reset_index(drop=True)
    need_human_df["final_label"] = None

    print(f"Tổng số ảnh cần dự đoán lại: {len(need_human_df)}")

    # Load dataset dưới dạng numpy
    (train_images, train_labels_full, train_labels_weak,
     test_images, test_labels_full, test_labels_weak, data_df) = load_cub_2011_train_test_as_numpy()

    # Danh sách lớp yếu (weak class names)
    weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()

    # Xây few-shot (ảnh + nhãn chuẩn)
    id_to_label = dict(zip(SELECTED_IMAGE_IDS, CORRECT_LABELS))
    # indexes trong need_human_df tương ứng các ảnh few-shot (nằm trong need_human)
    few_shot_rows = need_human_df[need_human_df["image_id"].isin(SELECTED_IMAGE_IDS)]
    if few_shot_rows.empty:
        print("⚠️ Không tìm thấy ảnh few-shot trong need_human_df. Vẫn tiếp tục nhưng không có ví dụ few-shot.")
    else:
        need_human_df.loc[few_shot_rows.index, "final_label"] = \
            need_human_df.loc[few_shot_rows.index, "image_id"].map(id_to_label)

    # Tạo list examples (ảnh bytes + nhãn) từ toàn bộ SELECTED_IMAGE_IDS (kể cả khi không thuộc need_human_df)
    # Vì bạn thực chất muốn dùng ảnh gốc làm ví dụ
    few_shot_examples = []
    for img_id in SELECTED_IMAGE_IDS:
        try:
            img_bytes = to_uint8_image_bytes(train_images[img_id])
            few_shot_examples.append({"image_bytes": img_bytes, "label": id_to_label[img_id]})
        except Exception as e:
            print(f"⚠️ Lỗi tạo few-shot image cho ID {img_id}: {e}")

    # Output dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(OUTPUT_DIR, CHECKPOINT_CSV)

    # Ảnh còn lại cần dự đoán (loại bỏ những ảnh đã set final_label ở few-shot)
    remaining_mask = need_human_df["final_label"].isna()
    remaining_df = need_human_df[remaining_mask].copy()

    processed = 0
    for idx, row in tqdm(remaining_df.iterrows(), total=len(remaining_df), desc="Classifying"):
        img_id = int(row["image_id"])
        img_bytes = to_uint8_image_bytes(train_images[img_id])

        contents = build_few_shot_contents_for_gemini(
            examples=few_shot_examples,
            target_image_bytes=img_bytes,
            class_list=weak_class_names
        )

        raw_pred = classify_with_retries(
            client=client,
            contents=contents,
            seed=SEED,
            max_retries=MAX_RETRIES,
            image_id=img_id
        )

        pred_label = snap_to_known_class(raw_pred, weak_class_names)
        need_human_df.at[idx, "final_label"] = pred_label

        processed += 1
        if processed % CHECKPOINT_EVERY == 0:
            need_human_df.to_csv(checkpoint_path, index=False)
            print(f"Checkpoint saved: {checkpoint_path}")

        # throttle nhẹ nếu cần
        time.sleep(BASE_SLEEP)

    # Lưu lần cuối
    need_human_df.to_csv(checkpoint_path, index=False)
    print(f"Hoàn tất. Lưu: {checkpoint_path}")

    # So sánh seed1 vs final
    df_compare = need_human_df.copy()
    df_compare["changed"] = df_compare["seed1_label"] != df_compare["final_label"]
    df_compare.loc[df_compare["changed"], "changed_to"] = (
        df_compare["seed1_label"].astype(str) + " → " + df_compare["final_label"].astype(str)
    )
    df_compare.to_csv(COMPARE_CSV, index=False)

    total_changed = int(df_compare["changed"].sum())
    total_images = int(len(df_compare))
    ratio = (total_changed / total_images) if total_images else 0.0

    print(f"Tổng ảnh need_human: {total_images}")
    print(f"Số ảnh đổi nhãn sau few-shot: {total_changed}")
    print(f"Tỷ lệ đổi nhãn: {ratio:.2%}")



    # ===== Xuất file npy chỉ gồm ảnh đã dự đoán lại + ảnh few-shot chỉnh nhãn =====
    preds_fewshot_only = {}

    for _, row in need_human_df.iterrows():
        img_id = int(row["image_id"])
        if pd.notna(row["final_label"]):
            preds_fewshot_only[img_id] = row["final_label"]

    # Lưu ra npy
    fewshot_npy_path = os.path.join(OUTPUT_DIR, "weak_labels_seed1_fewshot_only.npy")
    np.save(fewshot_npy_path, preds_fewshot_only)
    print(f"Đã lưu file npy chứa ảnh đã dự đoán lại (và ảnh few-shot chỉnh nhãn): {fewshot_npy_path}")



if __name__ == "__main__":
    main()
