from pathlib import Path
import hashlib

import pandas as pd
import numpy as np
from PIL import Image


REFERENCE_DIR = Path("data/reference_images")

REFERENCES = {
    "meningioma": [
        "584.png",
        "673.png",
        "6.png",
        "450.png",
        "32.png"
    ],

    "glioma": [
        "1879.png",
        "209.png",
        "1999.png",
        "740.png",
        "1997.png"
    ],

    "pituitary": [
        "994.png",
        "1383.png",
        "1323.png",
        "1421.png",
        "1010.png"
    ]
}

CLASS_LABELS = {
    "meningioma": 1,
    "glioma": 2,
    "pituitary": 3
}


# Load dataset splits.

train_df = pd.read_csv(
    "data/splits/train.csv",
    dtype={"pid": str}
)

val_df = pd.read_csv(
    "data/splits/val.csv",
    dtype={"pid": str}
)

test_df = pd.read_csv(
    "data/splits/test.csv",
    dtype={"pid": str}
)

val_patients = set(val_df["pid"])
test_patients = set(test_df["pid"])


# Verification containers.

selected_patients = set()
image_hashes = set()
errors = []
valid_count = 0

class_counts = {
    name: 0 for name in REFERENCES
}


print("=" * 65)
print("FINAL MRI REFERENCE IMAGE VERIFICATION")
print("=" * 65)


for class_name, filenames in REFERENCES.items():

    print(f"\nCLASS: {class_name.upper()}")
    print("-" * 65)

    for filename in filenames:

        path = REFERENCE_DIR / filename

        try:

            # 1. File existence.

            assert path.is_file(), "File missing"


            # 2. Training split membership.

            mat_filename = path.stem + ".mat"

            rows = train_df[
                train_df["file"] == mat_filename
            ]

            assert len(rows) == 1, (
                "Invalid training membership"
            )

            row = rows.iloc[0]

            assert row["split"] == "train", (
                "Not a training image"
            )


            # 3. Class verification.

            assert row["class_name"] == class_name, (
                "Class name mismatch"
            )

            assert int(row["label"]) == CLASS_LABELS[class_name], (
                "Class label mismatch"
            )


            # 4. Patient-level verification.

            pid = row["pid"]

            assert pd.notna(pid), "Missing patient ID"

            assert pid not in selected_patients, (
                "Duplicate patient"
            )

            assert pid not in val_patients, (
                "Validation patient leakage"
            )

            assert pid not in test_patients, (
                "Test patient leakage"
            )


            # 5. Image integrity.

            with Image.open(path) as image:

                image.load()

                assert image.format == "PNG", (
                    "Invalid image format"
                )

                assert image.mode == "L", (
                    "Image is not grayscale"
                )

                array = np.array(image)


            # 6. Image properties.

            assert array.shape == (128, 128), (
                "Invalid image dimensions"
            )

            assert array.dtype == np.uint8, (
                "Invalid image datatype"
            )

            assert array.max() > array.min(), (
                "Constant image"
            )


            # 7. Duplicate pixel detection.

            image_hash = hashlib.sha256(
                array.tobytes()
            ).hexdigest()

            assert image_hash not in image_hashes, (
                "Duplicate image pixels"
            )


            # Register successfully verified image.

            selected_patients.add(pid)
            image_hashes.add(image_hash)

            valid_count += 1
            class_counts[class_name] += 1

            print(
                f"[PASS] {filename:12s} | "
                f"PID: {pid:12s} | "
                f"Shape: {array.shape} | "
                f"Range: {array.min()}-{array.max()}"
            )

        except Exception as error:

            errors.append(
                f"{filename}: {error}"
            )

            print(f"[FAIL] {filename}: {error}")


# Final verification summary.

print("\n" + "=" * 65)
print("CLASS DISTRIBUTION")
print("=" * 65)

for class_name, count in class_counts.items():

    print(f"{class_name:15s}: {count}")


print("\n" + "=" * 65)
print("FINAL VERIFICATION SUMMARY")
print("=" * 65)

print("Expected images      :", 15)
print("Valid images         :", valid_count)
print("Unique patients      :", len(selected_patients))
print("Unique image hashes  :", len(image_hashes))
print("Failed images        :", len(errors))

print(
    "Validation overlap   :",
    len(selected_patients & val_patients)
)

print(
    "Test overlap         :",
    len(selected_patients & test_patients)
)

verified = (
    valid_count == 15
    and len(selected_patients) == 15
    and len(image_hashes) == 15
    and all(count == 5 for count in class_counts.values())
    and not errors
    and not (selected_patients & val_patients)
    and not (selected_patients & test_patients)
)

print("REFERENCE DATA VERIFIED:", verified)

if errors:

    print("\nERROR DETAILS")

    for error in errors:
        print(error)

assert verified, "Reference verification failed"

print("\nALL REFERENCE IMAGE TESTS PASSED")