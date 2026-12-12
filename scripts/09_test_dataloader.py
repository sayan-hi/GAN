# import os

# import torch
# from torch.utils.data import Dataset, DataLoader
# from PIL import Image
# import pandas as pd


# # ==================================================
# # CONFIGURATION
# # ==================================================

# CSV_FILE = "data/splits/train.csv"
# IMAGE_DIR = "data/processed/images/train"

# BATCH_SIZE = 16


# # ==================================================
# # DATASET
# # ==================================================

# class BrainMRIDataset(Dataset):

#     def __init__(self, csv_file, image_dir):

#         self.df = pd.read_csv(csv_file)
#         self.image_dir = image_dir

#     def __len__(self):

#         return len(self.df)

#     def __getitem__(self, index):

#         row = self.df.iloc[index]

#         # --------------------------------------------------
#         # Image filename
#         # --------------------------------------------------

#         filename = os.path.splitext(
#             row["file"]
#         )[0] + ".png"

#         image_path = os.path.join(
#             self.image_dir,
#             filename
#         )

#         # --------------------------------------------------
#         # Load image
#         # --------------------------------------------------

#         image = Image.open(
#             image_path
#         ).convert("L")

#         # --------------------------------------------------
#         # Convert to tensor
#         # --------------------------------------------------

#         image = torch.from_numpy(
#             __import__("numpy").array(
#                 image,
#                 dtype="float32"
#             )
#         )

#         # PNG is [0,255]
#         image = image / 255.0

#         # [0,1] → [-1,1]
#         image = image * 2.0 - 1.0

#         # H,W → 1,H,W
#         image = image.unsqueeze(0)

#         # --------------------------------------------------
#         # Label
#         # --------------------------------------------------

#         label = torch.tensor(
#             int(row["label"]) - 1,
#             dtype=torch.long
#         )

#         return {
#             "image": image,
#             "label": label,
#             "pid": row["pid"],
#             "filename": row["file"]
#         }


# # ==================================================
# # CREATE DATASET
# # ==================================================

# dataset = BrainMRIDataset(
#     CSV_FILE,
#     IMAGE_DIR
# )


# print("=" * 60)
# print("DATASET TEST")
# print("=" * 60)

# print("Dataset size:", len(dataset))


# # ==================================================
# # TEST ONE SAMPLE
# # ==================================================

# sample = dataset[0]

# print()
# print("ONE SAMPLE")
# print("-" * 60)

# print("Image shape :", sample["image"].shape)
# print("Image dtype :", sample["image"].dtype)
# print("Image min   :", sample["image"].min().item())
# print("Image max   :", sample["image"].max().item())
# print("Label       :", sample["label"].item())
# print("PID         :", sample["pid"])
# print("Filename    :", sample["filename"])


# # ==================================================
# # DATALOADER
# # ==================================================

# loader = DataLoader(
#     dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=True,
#     num_workers=0
# )


# # ==================================================
# # TEST ONE BATCH
# # ==================================================

# batch = next(iter(loader))

# print()
# print("=" * 60)
# print("DATALOADER TEST")
# print("=" * 60)

# print("Batch image shape :", batch["image"].shape)
# print("Batch dtype       :", batch["image"].dtype)
# print("Batch min         :", batch["image"].min().item())
# print("Batch max         :", batch["image"].max().item())
# print("Batch labels      :", batch["label"])
# print("Batch PIDs        :", batch["pid"])
# print("Batch filenames   :", batch["filename"])


# # ==================================================
# # ASSERTIONS
# # ==================================================

# assert batch["image"].shape == (
#     BATCH_SIZE,
#     1,
#     128,
#     128
# )

# assert batch["image"].dtype == torch.float32

# assert batch["image"].min() >= -1.0

# assert batch["image"].max() <= 1.0


# print()
# print("=" * 60)
# print("ALL DATASET TESTS PASSED")
# print("=" * 60)

import sys
import os

import torch
from torch.utils.data import DataLoader


# --------------------------------------------------
# Add project root
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(PROJECT_ROOT)


# --------------------------------------------------
# Import Dataset
# --------------------------------------------------

from data.datasets import BrainMRIDataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CSV_FILE = "data/splits/train.csv"
IMAGE_DIR = "data/processed/images/train"

BATCH_SIZE = 16


# --------------------------------------------------
# Dataset
# --------------------------------------------------

dataset = BrainMRIDataset(
    CSV_FILE,
    IMAGE_DIR
)


print("=" * 60)
print("DATASET TEST")
print("=" * 60)

print("Dataset size:", len(dataset))


# --------------------------------------------------
# One sample
# --------------------------------------------------

sample = dataset[0]

print()
print("ONE SAMPLE")
print("-" * 60)

print("Image shape :", sample["image"].shape)
print("Image dtype :", sample["image"].dtype)
print("Image min   :", sample["image"].min().item())
print("Image max   :", sample["image"].max().item())
print("Label       :", sample["label"].item())
print("PID         :", sample["pid"])
print("Filename    :", sample["filename"])


# --------------------------------------------------
# DataLoader
# --------------------------------------------------

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


batch = next(iter(loader))


print()
print("=" * 60)
print("DATALOADER TEST")
print("=" * 60)

print("Batch image shape :", batch["image"].shape)
print("Batch dtype       :", batch["image"].dtype)
print("Batch min         :", batch["image"].min().item())
print("Batch max         :", batch["image"].max().item())
print("Batch labels      :", batch["label"])


# --------------------------------------------------
# Assertions
# --------------------------------------------------

assert batch["image"].shape == (
    BATCH_SIZE,
    1,
    128,
    128
)

assert batch["image"].dtype == torch.float32

assert batch["image"].min() >= -1.0

assert batch["image"].max() <= 1.0


print()
print("=" * 60)
print("ALL DATASET TESTS PASSED")
print("=" * 60)