# vlm_uncertainty_from_logprob.py
import os
import json
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# ===================== Config =====================
SEEDS = [1, 2, 3]
LOGPROB_THRESHOLD = 0.7
DIST_THRESHOLD = 0.5
TTA_DISAGREE_WEIGHT = 1.0
DIST_WEIGHT = 1.0
LOGPROB_WEIGHT = 1.0
UNCERTAINTY_THRESHOLD = 1.5
NUM_TTA = 2  # flip / original

# ===================== Helper Functions =====================
def tta_images(image):
    """Tạo biến thể TTA: flip"""
    return [image, image.transpose(Image.FLIP_LEFT_RIGHT)][:NUM_TTA]

def compute_embedding_distance(embedding, class_centroids):
    """Khoảng cách embedding đến class gần nhất"""
    return min(np.linalg.norm(embedding - c) for c in class_centroids)

def load_seed_logprob(seed_file):
    """Load JSON logprob của seed"""
    with open(seed_file) as f:
        return json.load(f)

def get_logprob_max(logprobs):
    """Lấy logprob max của label"""
    if not logprobs:
        return 0.0
    return max([token['logp'] for token in logprobs])

# ===================== Main Pipeline =====================
def main():
    OUTPUT_CSV = "result/final_uncertainty_labels.csv"
    LOGPROB_DIR = "result/logprobs_output"

    os.makedirs("result", exist_ok=True)

    # Load JSON của 3 seed
    all_seeds_data = {}
    for seed in SEEDS:
        seed_file = os.path.join(LOGPROB_DIR, f"seed{seed}_results.json")
        all_seeds_data[seed] = {item['image_id']: item for item in load_seed_logprob(seed_file)}

    # Giả lập dataset embedding + image array
    # Thay bằng embedding thật nếu có
    class_centroids = [np.random.rand(512) for _ in range(70)]
    image_ids = list(all_seeds_data[SEEDS[0]].keys())

    results = []

    for img_id in tqdm(image_ids, desc="Processing images"):
        tta_preds = []
        for seed in SEEDS:
            seed_item = all_seeds_data[seed][img_id]
            # Giả lập embedding
            embedding = np.random.rand(512)
            dist = compute_embedding_distance(embedding, class_centroids)
            logprob_max = get_logprob_max(seed_item['logprobs'])
            tta_preds.append({
                'pred': seed_item['label'],
                'logprob': logprob_max,
                'embedding_distance': dist
            })

        # TTA disagree
        unique_preds = set([p['pred'] for p in tta_preds])
        tta_disagree = len(unique_preds) > 1

        # Tín hiệu tổng hợp
        logprob_max_overall = max([p['logprob'] for p in tta_preds])
        embedding_dist_max = max([p['embedding_distance'] for p in tta_preds])
        U_total = ((1 - logprob_max_overall) * LOGPROB_WEIGHT +
                   embedding_dist_max * DIST_WEIGHT +
                   tta_disagree * TTA_DISAGREE_WEIGHT)

        need_human = U_total > UNCERTAINTY_THRESHOLD
        final_label = None if need_human else tta_preds[0]['pred']

        results.append({
            'image_id': img_id,
            'final_label': final_label,
            'need_human': need_human,
            'logprob_max': logprob_max_overall,
            'embedding_dist_max': embedding_dist_max,
            'tta_disagree': tta_disagree,
            'uncertainty_score': U_total
        })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved final CSV with {len(df)} images to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
