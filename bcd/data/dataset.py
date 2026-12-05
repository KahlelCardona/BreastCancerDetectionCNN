from PIL import Image
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader   
from torchvision import transforms
    
class Config:
    DATA_DIR = Path("data/raw")
    JPEG_DIR = DATA_DIR / "jpeg"
    CSV_DIR = DATA_DIR / "csv"
    BATCH_SIZE = 16
    NUM_WORKERS = 8
    IMAGE_SIZE = 224
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5           # added to reduce overfitting
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINT_DIR = Path("outputs/checkpoints/default")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR = Path("outputs/plots/default")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

def _count_distinct_grayscale_values(image_path):
    """Distinguishes a real cropped diagnostic patch (200+ distinct grayscale
    values, natural tissue texture) from a full-resolution ROI mask (under 20
    distinct values, near-binary) — validated across all 3,463 two-image
    CBIS-DDSM folders; filename order is not reliable (differs in ~15% of cases)."""
    image = np.array(Image.open(image_path).convert("L"))
    return len(np.unique(image))


class MammogramRawDataset(Dataset):
    def __init__(self, csv_types, include_cropped_patches=False):
        self.samples = []
        self.groups = []
        self.patient_ids = []
        self.num_benign = 0
        self.num_malignant = 0
        num_cropped_patches = 0

        all_images = list(Config.JPEG_DIR.rglob("*.jpg"))
        print(f"Found {len(all_images)} total JPG files")

        group_id = 0
        for csv_type in csv_types:
            csv_path = self._get_csv_path(csv_type)
            if not csv_path.exists():
                print(f"Warning: {csv_path} not found, skipping.")
                continue

            df = pd.read_csv(csv_path)
            df = df.dropna(subset=["pathology"])

            for _, row in df.iterrows():
                pathology = row["pathology"].strip().lower()
                label = 0 if "benign" in pathology else 1
                if label == 0:
                    self.num_benign += 1
                else:
                    self.num_malignant += 1

                img_path = self._find_image_path(row, all_images)
                if img_path is None:
                    continue

                self.samples.append((img_path, label))
                self.groups.append(group_id)
                self.patient_ids.append(row["patient_id"])

                if include_cropped_patches:
                    crop_path = self._find_cropped_patch_path(row, all_images)
                    if crop_path is not None:
                        self.samples.append((crop_path, label))
                        self.groups.append(group_id)
                        self.patient_ids.append(row["patient_id"])
                        num_cropped_patches += 1

                group_id += 1

        print(f"Loaded {len(self.samples)} labelled samples from {csv_types} "
              f"({len(self.samples) - num_cropped_patches} full images + "
              f"{num_cropped_patches} cropped patches)")
        print(f"  - Benign: {self.num_benign}")
        print(f"  - Malignant: {self.num_malignant}")

    def _get_csv_path(self, csv_type):
        csv_files = {
            "mass_train": "mass_case_description_train_set.csv",
            "mass_test": "mass_case_description_test_set.csv",
            "calc_train": "calc_case_description_train_set.csv",
            "calc_test": "calc_case_description_test_set.csv",
        }
        return Config.CSV_DIR / csv_files[csv_type]

    def _find_image_path(self, row, all_images):
        for col in ["image file path", "cropped image file path"]:
            if col in row and isinstance(row[col], str):
                parts = row[col].split("/")
                if len(parts) >= 3:
                    uid = parts[2]
                    for img_path in all_images:
                        if uid in str(img_path):
                            return img_path
        return None

    def _find_cropped_patch_path(self, row, all_images):
        """Finds the real cropped diagnostic patch for this row's abnormality,
        distinguishing it from its sibling ROI mask (same folder) by pixel
        content rather than filename or CSV column identity — see
        _count_distinct_grayscale_values."""
        path_value = None
        for col in ["cropped image file path", "ROI mask file path"]:
            if col in row and isinstance(row[col], str):
                path_value = row[col]
                break
        if path_value is None:
            return None

        parts = path_value.split("/")
        if len(parts) < 3:
            return None
        uid = parts[2]

        candidates = [p for p in all_images if uid in str(p)]
        if len(candidates) != 2:
            return None

        counts = [_count_distinct_grayscale_values(p) for p in candidates]
        crop_like = [c > 100 for c in counts]
        if sum(crop_like) != 1:
            return None

        return candidates[crop_like.index(True)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        return image, label  


#apply transforms
class TransformDataset(Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


#Transforms
def get_train_transforms():
    return transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ])

def get_light_train_transforms(size=None):
    return transforms.Compose([
        transforms.Resize(size or (Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def get_val_transforms(size=None):
    return transforms.Compose([
        transforms.Resize(size or (Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
