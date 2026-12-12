import os
import sys
import torch
from torch.utils.data import DataLoader


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)


# ============================================================
# IMPORT
# ============================================================

from data.datasets import BrainMRIDataset


# ============================================================
# PATHS
# ============================================================

CSV_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits",
    "train.csv"
)

IMAGE_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "images",
    "train"
)


# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAME = "meningioma"
CLASS_LABEL = 1
BATCH_SIZE = 16


# ============================================================
# DATASET
# ============================================================

dataset = BrainMRIDataset(
    CSV_PATH,
    IMAGE_DIR,
    class_label=CLASS_LABEL
)


# ============================================================
# DATALOADER
# ============================================================

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# ============================================================
# TEST
# ============================================================

print()
print("=" * 50)
print("MENINGIOMA DATALOADER TEST")
print("=" * 50)

print("Class        :", CLASS_NAME)
print("Class label  :", CLASS_LABEL)
print("Dataset size :", len(dataset))
print("Batch size   :", BATCH_SIZE)
print("Batches      :", len(loader))


# Get one batch
batch = next(iter(loader))

images = batch["image"]
labels = batch["label"]


print()
print("Batch image shape :", images.shape)
print("Batch label shape :", labels.shape)
print("Image dtype       :", images.dtype)
print("Image min         :", images.min().item())
print("Image max         :", images.max().item())
print("Unique labels     :", labels.unique().tolist())


# ============================================================
# ASSERTIONS
# ============================================================

assert len(dataset) == 567

assert images.shape == (
    BATCH_SIZE,
    1,
    128,
    128
)

assert images.dtype == torch.float32

# CSV label = 1
# Dataset converts it to PyTorch index = 0
assert labels.unique().tolist() == [0]


print()
print("✓ Meningioma DataLoader test passed!")