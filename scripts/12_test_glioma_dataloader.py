import os
import sys
import torch
from torch.utils.data import DataLoader

# Project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from data.datasets import BrainMRIDataset


# Paths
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


# -----------------------------
# Configuration
# -----------------------------

CLASS_LABEL = 2       # Glioma
BATCH_SIZE = 16


# -----------------------------
# Dataset
# -----------------------------

dataset = BrainMRIDataset(
    CSV_PATH,
    IMAGE_DIR,
    class_label=CLASS_LABEL
)


# -----------------------------
# DataLoader
# -----------------------------

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# -----------------------------
# Test
# -----------------------------

print("\nGLIOMA DATALOADER TEST")
print("=" * 45)

print("Dataset size :", len(dataset))
print("Batch size   :", BATCH_SIZE)
print("Batches      :", len(loader))

batch = next(iter(loader))

images = batch["image"]
labels = batch["label"]

print("\nBatch image shape :", images.shape)
print("Batch label shape :", labels.shape)
print("Image dtype       :", images.dtype)
print("Image min         :", images.min().item())
print("Image max         :", images.max().item())
print("Unique labels     :", labels.unique().tolist())

assert images.shape == (BATCH_SIZE, 1, 128, 128)
assert images.dtype == torch.float32
assert labels.unique().tolist() == [1]

print("\n✓ Glioma DataLoader test passed!")