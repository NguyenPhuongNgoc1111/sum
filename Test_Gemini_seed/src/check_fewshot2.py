import os
import numpy as np
from PIL import Image
from io import BytesIO
from cub200_local import load_cub_2011_train_test_as_numpy
from google import genai

# === Convert numpy image -> bytes JPEG ===
def to_uint8_image_bytes(img_array):
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img_array)
    im.thumbnail([256, 256], Image.Resampling.LANCZOS)
    buffered = BytesIO()
    im.save(buffered, format="JPEG")
    return buffered.getvalue()

def debug_contents_checked():
    # Load dataset
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()

    # Load support set
    support_info = np.load("result/support_manual.npy", allow_pickle=True)

    # Tạo thư mục debug
    os.makedirs("debug_contents_checked/support", exist_ok=True)
    os.makedirs("debug_contents_checked/query", exist_ok=True)

    # Build few-shot examples
    few_shot_examples = []
    print("\n=== SUPPORT SET ===")
    for idx, item in enumerate(support_info):
        img_bytes = to_uint8_image_bytes(train_images[item['id']])
        few_shot_examples.append({"image_bytes": img_bytes, "label": item['label']})

        # Lưu ảnh support ra file
        out_path = f"debug_contents_checked/support/example_{idx:03d}_{item['label'].replace(' ', '_')}.jpg"
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        print(f"[SUPPORT] idx={idx} ID={item['id']} Label={item['label']} Saved -> {out_path}")

    # Query image
    query_id = 0
    query_bytes = to_uint8_image_bytes(train_images[query_id])
    query_path = f"debug_contents_checked/query/query_{query_id}.jpg"
    with open(query_path, "wb") as f:
        f.write(query_bytes)
    print(f"\n[QUERY] ID={query_id} Saved -> {query_path}")

    # Build contents y hệt như khi gọi Gemini
    contents = []
    # Map để check thứ tự
    debug_map = []

    for idx, ex in enumerate(few_shot_examples):
        contents.append(genai.types.Part.from_bytes(data=ex["image_bytes"], mime_type="image/jpeg"))
        contents.append(f"This image belongs to class: {ex['label']}")
        debug_map.append((f"support_{idx}", ex['label']))

    # Query image
    contents.append(genai.types.Part.from_bytes(data=query_bytes, mime_type="image/jpeg"))
    contents.append("Classify the image into one of the following classes: (Sparrow / Warbler / Finch)\nOutput only the class name.")
    debug_map.append(("query", "UNKNOWN"))

    # In ra thứ tự và nhãn
    print("\n=== DEBUG CONTENTS ORDER ===")
    for idx, (role, label) in enumerate(debug_map):
        print(f"[{idx}] ROLE={role}, LABEL={label}")
    print("=== END DEBUG ORDER ===\n")

    # In chi tiết từng part
    print("=== CONTENTS PARTS ===")
    for idx, c in enumerate(contents):
        if isinstance(c, genai.types.Part):
            # Lưu thông tin mime_type
            print(f"[{idx}] IMAGE PART -> mime_type={c.mime_type} (image saved separately)")
        else:
            print(f"[{idx}] TEXT PART -> {c}")
    print("=== END CONTENTS PARTS ===")

if __name__ == "__main__":
    debug_contents_checked()
