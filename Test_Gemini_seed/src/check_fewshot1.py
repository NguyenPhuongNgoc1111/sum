import numpy as np
from PIL import Image
from io import BytesIO
import os
from cub200_local import load_cub_2011_train_test_as_numpy

# === Hàm convert ảnh numpy -> bytes JPEG ===
def to_uint8_image_bytes(img_array):
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img_array)
    im.thumbnail([256, 256], Image.Resampling.LANCZOS)  # resize nhỏ cho dễ debug
    buffered = BytesIO()
    im.save(buffered, format="JPEG")
    return buffered.getvalue()

def main():
    # Load dataset (giống như main code)
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df = load_cub_2011_train_test_as_numpy()
    
    # Load support set (70 ảnh gán nhãn thủ công)
    support_info = np.load("result/support_manual.npy", allow_pickle=True)

    # Tạo thư mục debug
    os.makedirs("debug_fewshot", exist_ok=True)

    print("\n=== DEBUG FEW-SHOT EXAMPLES ===")
    for idx, item in enumerate(support_info):
        img_bytes = to_uint8_image_bytes(train_images[item['id']])

        # Lưu ảnh ra file để check trực quan
        out_path = f"debug_fewshot/example_{idx:03d}_{item['label'].replace(' ', '_')}.jpg"
        with open(out_path, "wb") as f:
            f.write(img_bytes)

        # In thông tin nhãn
        print(f"[{idx}] Image ID = {item['id']}, Label = {item['label']}, Saved -> {out_path}")

    print("\nTổng số few-shot examples:", len(support_info))
    print("Check thư mục ./debug_fewshot để xem ảnh và nhãn\n")

if __name__ == "__main__":
    main()
