import os
import sys

# Project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from data.datasets import BrainMRIDataset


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


print("\nCLASS DATASET TEST")
print("=" * 40)


# Full dataset
full_dataset = BrainMRIDataset(
    CSV_PATH,
    IMAGE_DIR
)

print("Full dataset :", len(full_dataset))


# Glioma
glioma_dataset = BrainMRIDataset(
    CSV_PATH,
    IMAGE_DIR,
    class_label=2
)

print("Glioma        :", len(glioma_dataset))


# Meningioma
meningioma_dataset = BrainMRIDataset(
    CSV_PATH,
    IMAGE_DIR,
    class_label=1
)

print("Meningioma    :", len(meningioma_dataset))


# Pituitary
pituitary_dataset = BrainMRIDataset(
    CSV_PATH,
    IMAGE_DIR,
    class_label=3
)

print("Pituitary     :", len(pituitary_dataset))


print("=" * 40)

print("\nExpected:")
print("Full dataset : 2418")
print("Glioma       : 1105")
print("Meningioma   : 567")
print("Pituitary    : 746")


print("\nTEST COMPLETE")