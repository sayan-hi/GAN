import os
import pandas as pd

from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Paths
# --------------------------------------------------

METADATA_FILE = "data/processed/metadata.csv"
SPLIT_DIR = "data/splits"


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RANDOM_STATE = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


# --------------------------------------------------
# Load metadata
# --------------------------------------------------

df = pd.read_csv(METADATA_FILE)

print("=" * 60)
print("PATIENT-LEVEL DATASET SPLIT")
print("=" * 60)

print("Total images   :", len(df))
print("Total patients :", df["pid"].nunique())


# --------------------------------------------------
# Create patient-level dataframe
# --------------------------------------------------

patients = (
    df[["pid", "class_name"]]
    .drop_duplicates()
    .reset_index(drop=True)
)


print()
print("Patient distribution:")
print(
    patients["class_name"]
    .value_counts()
)


# --------------------------------------------------
# First split:
# Train = 80%
# Temporary = 20%
# --------------------------------------------------

train_patients, temp_patients = train_test_split(
    patients,
    test_size=(1 - TRAIN_RATIO),
    stratify=patients["class_name"],
    random_state=RANDOM_STATE
)


# --------------------------------------------------
# Second split:
# Validation = 10%
# Test = 10%
#
# temp = 20%
# Therefore:
# validation = 50% of temp
# test       = 50% of temp
# --------------------------------------------------

val_patients, test_patients = train_test_split(
    temp_patients,
    test_size=0.50,
    stratify=temp_patients["class_name"],
    random_state=RANDOM_STATE
)


# --------------------------------------------------
# Get PID sets
# --------------------------------------------------

train_pids = set(train_patients["pid"])
val_pids = set(val_patients["pid"])
test_pids = set(test_patients["pid"])


# --------------------------------------------------
# Safety checks
# --------------------------------------------------

print()
print("=" * 60)
print("CHECKING PATIENT OVERLAP")
print("=" * 60)

print(
    "Train ∩ Validation:",
    len(train_pids & val_pids)
)

print(
    "Train ∩ Test:",
    len(train_pids & test_pids)
)

print(
    "Validation ∩ Test:",
    len(val_pids & test_pids)
)


# --------------------------------------------------
# Assign each image to split
# --------------------------------------------------

def assign_split(pid):

    if pid in train_pids:
        return "train"

    if pid in val_pids:
        return "val"

    if pid in test_pids:
        return "test"

    raise ValueError(f"Unknown PID: {pid}")


df["split"] = df["pid"].apply(assign_split)


# --------------------------------------------------
# Create output directory
# --------------------------------------------------

os.makedirs(SPLIT_DIR, exist_ok=True)


# --------------------------------------------------
# Save image-level split files
# --------------------------------------------------

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "val"].copy()
test_df = df[df["split"] == "test"].copy()

train_df.to_csv(
    os.path.join(SPLIT_DIR, "train.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(SPLIT_DIR, "val.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(SPLIT_DIR, "test.csv"),
    index=False
)


# --------------------------------------------------
# Save patient-level split files
# --------------------------------------------------

train_patients.to_csv(
    os.path.join(SPLIT_DIR, "train_patients.csv"),
    index=False
)

val_patients.to_csv(
    os.path.join(SPLIT_DIR, "val_patients.csv"),
    index=False
)

test_patients.to_csv(
    os.path.join(SPLIT_DIR, "test_patients.csv"),
    index=False
)


# --------------------------------------------------
# Print split summary
# --------------------------------------------------

print()
print("=" * 60)
print("SPLIT SUMMARY")
print("=" * 60)

print()
print("TRAIN")
print("Patients:", train_df["pid"].nunique())
print("Images  :", len(train_df))

print()
print("VALIDATION")
print("Patients:", val_df["pid"].nunique())
print("Images  :", len(val_df))

print()
print("TEST")
print("Patients:", test_df["pid"].nunique())
print("Images  :", len(test_df))


# --------------------------------------------------
# Class distribution by patients
# --------------------------------------------------

print()
print("=" * 60)
print("PATIENT CLASS DISTRIBUTION")
print("=" * 60)

patient_split_distribution = pd.crosstab(
    patients["class_name"],
    pd.cut(
        patients["pid"].map(
            lambda x:
            0 if x in train_pids
            else 1 if x in val_pids
            else 2
        ),
        bins=[-1, 0, 1, 2],
        labels=["train", "val", "test"]
    )
)

print(patient_split_distribution)


# --------------------------------------------------
# Class distribution by images
# --------------------------------------------------

print()
print("=" * 60)
print("IMAGE CLASS DISTRIBUTION")
print("=" * 60)

print()
print("TRAIN:")
print(train_df["class_name"].value_counts())

print()
print("VALIDATION:")
print(val_df["class_name"].value_counts())

print()
print("TEST:")
print(test_df["class_name"].value_counts())


# --------------------------------------------------
# Final verification
# --------------------------------------------------

assert len(train_df) + len(val_df) + len(test_df) == len(df)

assert len(train_pids & val_pids) == 0
assert len(train_pids & test_pids) == 0
assert len(val_pids & test_pids) == 0

assert (
    train_df["pid"].nunique()
    + val_df["pid"].nunique()
    + test_df["pid"].nunique()
    == df["pid"].nunique()
)


print()
print("=" * 60)
print("PATIENT-LEVEL SPLIT SUCCESSFUL")
print("=" * 60)

print()
print("Files created:")
print("  data/splits/train.csv")
print("  data/splits/val.csv")
print("  data/splits/test.csv")
print()
print("  data/splits/train_patients.csv")
print("  data/splits/val_patients.csv")
print("  data/splits/test_patients.csv")