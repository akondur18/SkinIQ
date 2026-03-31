import kagglehub
import os
import shutil
from sklearn.model_selection import train_test_split


path = kagglehub.dataset_download("haroonalam16/20-skin-diseases-dataset")
base_dir = os.path.join(path, "Dataset")
output_base = "./data/skin_dataset"

classes = os.listdir(base_dir)
for cls in classes:
    cls_path = os.path.join(base_dir, cls)
    images = os.listdir(cls_path)
    images = [os.path.join(cls_path, img) for img in images]

    for img in images:
        if os.path.isfile(img):  # ✅ skip directories
            split = random.choices(splits, weights=split_weights, k=1)[0]
            split_dir = os.path.join(output_dir, split, cls)
            os.makedirs(split_dir, exist_ok=True)
            shutil.copy(img, split_dir)


print("Dataset organized in './data/skin_dataset'")
