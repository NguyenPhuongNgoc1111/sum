######## RUN OK  

import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

# Đường dẫn gốc đến thư mục CUB_200_2011 đã giải nén
root = './dataset/cub/CUB_200_2011'

def load_cub_2011_train_test_as_numpy(image_size: int = 256):
    images_file = os.path.join(root, 'images.txt')
    labels_file = os.path.join(root, 'image_class_labels.txt')
    split_file = os.path.join(root, 'train_test_split.txt')
    images_folder = os.path.join(root, 'images')

    # Đọc dữ liệu từ các file .txt
    images_df = pd.read_csv(images_file, sep=' ', names=['img_id', 'filepath'])
    labels_df = pd.read_csv(labels_file, sep=' ', names=['img_id', 'target'])
    split_df = pd.read_csv(split_file, sep=' ', names=['img_id', 'is_train'])

    # Tạo thông tin weak label (từ hậu tố tên class)
    images_df['class'] = images_df['filepath'].apply(lambda x: x.split('/')[0].split('.')[-1])
    images_df['suffix'] = images_df['class'].apply(lambda x: x.split('_')[-1])
    images_df['suffix_id'] = pd.factorize(images_df['suffix'])[0]

    # Gộp lại thành dataframe chính
    data_df = images_df.merge(labels_df, on='img_id').merge(split_df, on='img_id')
    data_df['target'] = data_df['target'] - 1  # class label từ 0 đến 199

    # Hàm load và resize ảnh
    def load_images(filepaths):
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size)
        ])
        image_list = []
        for filepath in tqdm(filepaths, desc="Loading Images", leave=False, ncols=50):
            img_path = os.path.join(images_folder, filepath)
            img = Image.open(img_path).convert("RGB")
            img = transform(img)
            img_array = np.array(img)
            image_list.append(img_array)
        return np.array(image_list)

    # Chia tập train và test
    train_df = data_df[data_df['is_train'] == 1]
    test_df = data_df[data_df['is_train'] == 0]

    # Load ảnh và nhãn
    train_images = load_images(train_df['filepath'])
    train_labels_full = train_df['target'].values
    train_labels_weak = train_df['suffix_id'].values

    test_images = load_images(test_df['filepath'])
    test_labels_full = test_df['target'].values
    test_labels_weak = test_df['suffix_id'].values

    return train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df


# Chạy thử nếu chạy trực tiếp file
if __name__ == '__main__':
    train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df= load_cub_2011_train_test_as_numpy()
    print("Train images:", train_images.shape)
    print("Train labels (full):", train_labels_full.shape)
    print("Train labels (weak):", train_labels_weak.shape)
    print("Test images:", test_images.shape)
    print("Test labels (full):", test_labels_full.shape)
    print("Test labels (weak):", test_labels_weak.shape)




# Train images: (5994, 256, 256, 3)                 
# Train labels (full): (5994,)
# Train labels (weak): (5994,)
# Test images: (5794, 256, 256, 3)
# Test labels (full): (5794,)
# Test labels (weak): (5794,)

