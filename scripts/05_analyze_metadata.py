import pandas as pd


# --------------------------------------------------
# Load metadata
# --------------------------------------------------

METADATA_FILE = "data/processed/metadata.csv"

df = pd.read_csv(METADATA_FILE)


# --------------------------------------------------
# Basic information
# --------------------------------------------------

print("=" * 60)
print("DATASET ANALYSIS")
print("=" * 60)

print("Total images :", len(df))
print("Unique PIDs  :", df["pid"].nunique())


# --------------------------------------------------
# Resolution distribution
# --------------------------------------------------

print()
print("=" * 60)
print("RESOLUTION DISTRIBUTION")
print("=" * 60)

resolution_counts = (
    df.groupby(["image_height", "image_width"])
      .size()
      .reset_index(name="count")
)

print(resolution_counts)


# --------------------------------------------------
# Resolution × Class
# --------------------------------------------------

print()
print("=" * 60)
print("RESOLUTION × CLASS")
print("=" * 60)

resolution_class = pd.crosstab(
    [
        df["image_height"],
        df["image_width"]
    ],
    df["class_name"]
)

print(resolution_class)


# --------------------------------------------------
# Images per patient
# --------------------------------------------------

print()
print("=" * 60)
print("IMAGES PER PATIENT")
print("=" * 60)

images_per_patient = df.groupby("pid").size()

print("Minimum images/patient:", images_per_patient.min())
print("Maximum images/patient:", images_per_patient.max())
print("Average images/patient:", round(images_per_patient.mean(), 2))

print()
print("Distribution:")
print(images_per_patient.describe())


# --------------------------------------------------
# Patient → Class consistency
# --------------------------------------------------

print()
print("=" * 60)
print("PATIENT-CLASS CONSISTENCY")
print("=" * 60)

patient_class_counts = (
    df.groupby("pid")["class_name"]
      .nunique()
)

mixed_class_patients = patient_class_counts[
    patient_class_counts > 1
]

print(
    "Patients with multiple classes:",
    len(mixed_class_patients)
)

if len(mixed_class_patients) > 0:
    print()
    print("WARNING: These patients contain multiple classes:")

    for pid in mixed_class_patients.index:
        print(
            pid,
            df[df["pid"] == pid]["class_name"].unique()
        )
else:
    print("All patients belong to exactly one class.")


# --------------------------------------------------
# Patient distribution by class
# --------------------------------------------------

print()
print("=" * 60)
print("PATIENT COUNT BY CLASS")
print("=" * 60)

patient_class = (
    df.groupby(["pid", "class_name"])
      .size()
      .reset_index(name="image_count")
)

print(
    patient_class["class_name"]
    .value_counts()
)


# --------------------------------------------------
# Final summary
# --------------------------------------------------

print()
print("=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)