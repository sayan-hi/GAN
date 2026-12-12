import os
import h5py
import numpy as np
import pandas as pd
from PIL import Image


# ==================================================
# CONFIGURATION
# ==================================================

METADATA_DIR = "data/splits"
RAW_DIR = "data/raw"
OUTPUT_DIR = "data/processed/images"

TARGET_SIZE = 128


# ==================================================
# PROCESS ONE IMAGE
# ==================================================

def preprocess_image(mat_path):

    with h5py.File(mat_path, "r") as f:

        cjdata = f["cjdata"]

        # Dataset orientation already verified
        image = cjdata["image"][:].T

    # Convert to float32
    image = image.astype(np.float32)

    # ----------------------------------------------
    # Normalize to [0, 1]
    # ----------------------------------------------

    image_min = image.min()
    image_max = image.max()

    image = (image - image_min) / (
        image_max - image_min + 1e-8
    )

    # ----------------------------------------------
    # Resize to 128 × 128
    # ----------------------------------------------

    image_pil = Image.fromarray(
        image,
        mode="F"
    )

    image_pil = image_pil.resize(
        (TARGET_SIZE, TARGET_SIZE),
        Image.Resampling.BILINEAR
    )

    image = np.array(
        image_pil,
        dtype=np.float32
    )

    # ----------------------------------------------
    # [0,1] → [-1,1]
    # ----------------------------------------------

    image = image * 2.0 - 1.0

    return image


# ==================================================
# PROCESS ONE SPLIT
# ==================================================

def process_split(split_name):

    csv_path = os.path.join(
        METADATA_DIR,
        f"{split_name}.csv"
    )

    output_split_dir = os.path.join(
        OUTPUT_DIR,
        split_name
    )

    os.makedirs(
        output_split_dir,
        exist_ok=True
    )

    df = pd.read_csv(csv_path)

    print()
    print("=" * 60)
    print(f"PROCESSING {split_name.upper()}")
    print("=" * 60)

    print("Images:", len(df))

    processed = 0

    for _, row in df.iterrows():

        filename = row["file"]

        mat_path = os.path.join(
            RAW_DIR,
            filename
        )

        image = preprocess_image(mat_path)

        # Convert [-1,1] → [0,255]
        # only for PNG storage
        image_uint8 = (
            (image + 1.0) / 2.0 * 255.0
        )

        image_uint8 = np.clip(
            image_uint8,
            0,
            255
        ).astype(np.uint8)

        output_filename = (
            os.path.splitext(filename)[0]
            + ".png"
        )

        output_path = os.path.join(
            output_split_dir,
            output_filename
        )

        Image.fromarray(
            image_uint8,
            mode="L"
        ).save(output_path)

        processed += 1

        if processed % 500 == 0:
            print(
                f"Processed: "
                f"{processed}/{len(df)}"
            )

    print(
        f"Completed {split_name}: "
        f"{processed} images"
    )


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("=" * 60)
    print("FULL DATASET PREPROCESSING")
    print("=" * 60)

    print(
        f"Target resolution: "
        f"{TARGET_SIZE} × {TARGET_SIZE}"
    )

    print(
        "Normalization: [0,1] → [-1,1]"
    )

    # Process all three splits
    process_split("train")
    process_split("val")
    process_split("test")

    print()
    print("=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)

    print()
    print("Output:")
    print("data/processed/images/train")
    print("data/processed/images/val")
    print("data/processed/images/test")