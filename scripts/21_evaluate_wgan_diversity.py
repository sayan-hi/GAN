import os
import sys

import torch
import numpy as np
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)


from models.wgan import Generator, NZ


# ============================================================
# CONFIG
# ============================================================

CLASS_NAME = "glioma"

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "wgan",
    CLASS_NAME+"_v2",
    f"wgan_{CLASS_NAME}_epoch_005.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "wgan_diversity",
    CLASS_NAME
)

NUM_SAMPLES = 64

GRID_SIZE = 8

SEED = 42

SSIM_DUPLICATE_THRESHOLD = 0.95

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# FUNCTIONS
# ============================================================

def normalize_for_ssim(images):
    """
    Convert [-1, 1] tensors to [0, 1].
    """
    return (
        images + 1.0
    ) / 2.0


def compute_pairwise_ssim(images):
    """
    Compute SSIM for every unique pair.
    """

    values = []

    n = images.shape[0]

    for i in range(n):

        for j in range(i + 1, n):

            score = structural_similarity(
                images[i],
                images[j],
                data_range=1.0
            )

            values.append(score)

    return np.array(values)


def compute_pairwise_mse(images):
    """
    Compute pairwise MSE.
    """

    values = []

    n = images.shape[0]

    for i in range(n):

        for j in range(i + 1, n):

            mse = np.mean(
                (
                    images[i]
                    - images[j]
                ) ** 2
            )

            values.append(mse)

    return np.array(values)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("WGAN DIVERSITY / MODE-COLLAPSE DIAGNOSTIC")
    print("=" * 60)

    print(
        "Class      :",
        CLASS_NAME
    )

    print(
        "Checkpoint :",
        CHECKPOINT_PATH
    )

    print(
        "Device     :",
        DEVICE
    )

    print(
        "Samples    :",
        NUM_SAMPLES
    )


    # ========================================================
    # CHECKPOINT
    # ========================================================

    if not os.path.exists(
        CHECKPOINT_PATH
    ):

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT_PATH}"
        )


    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    # ========================================================
    # RANDOM SEED
    # ========================================================

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


    # ========================================================
    # LOAD GENERATOR
    # ========================================================

    generator = Generator().to(
        DEVICE
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    generator.load_state_dict(
        checkpoint[
            "generator_state_dict"
        ]
    )

    generator.eval()


    print(
        "\nCheckpoint epoch:",
        checkpoint.get(
            "epoch",
            "unknown"
        )
    )


    # ========================================================
    # GENERATE SAMPLES
    # ========================================================

    noise = torch.randn(
        NUM_SAMPLES,
        NZ,
        1,
        1,
        device=DEVICE
    )

    with torch.no_grad():

        generated = generator(
            noise
        )


    print(
        "Generated shape:",
        generated.shape
    )


    # ========================================================
    # CONVERT TO NUMPY
    # ========================================================

    images = normalize_for_ssim(
        generated
    )

    images = images.cpu().numpy()

    # [N, 1, H, W]
    # →
    # [N, H, W]

    images = images[:, 0]


    # ========================================================
    # BASIC STATISTICS
    # ========================================================

    per_image_mean = images.mean(
        axis=(1, 2)
    )

    per_image_std = images.std(
        axis=(1, 2)
    )


    print("\n" + "-" * 60)
    print("IMAGE STATISTICS")
    print("-" * 60)

    print(
        "Mean intensity:",
        per_image_mean.mean()
    )

    print(
        "Mean image std:",
        per_image_std.mean()
    )

    print(
        "Min image mean:",
        per_image_mean.min()
    )

    print(
        "Max image mean:",
        per_image_mean.max()
    )

    print(
        "Min image std:",
        per_image_std.min()
    )

    print(
        "Max image std:",
        per_image_std.max()
    )


    # ========================================================
    # PIXEL-WISE DIVERSITY
    # ========================================================

    pixel_variance = np.var(
        images,
        axis=0
    )

    mean_pixel_variance = (
        pixel_variance.mean()
    )

    mean_pixel_std = np.sqrt(
        mean_pixel_variance
    )


    print("\n" + "-" * 60)
    print("PIXEL DIVERSITY")
    print("-" * 60)

    print(
        "Mean pixel variance:",
        mean_pixel_variance
    )

    print(
        "Mean pixel std:",
        mean_pixel_std
    )


    # ========================================================
    # PAIRWISE SSIM
    # ========================================================

    print("\nCalculating pairwise SSIM...")

    ssim_values = compute_pairwise_ssim(
        images
    )


    print("\n" + "-" * 60)
    print("PAIRWISE SSIM")
    print("-" * 60)

    print(
        "Number of pairs:",
        len(ssim_values)
    )

    print(
        "Mean SSIM:",
        ssim_values.mean()
    )

    print(
        "Median SSIM:",
        np.median(ssim_values)
    )

    print(
        "Min SSIM:",
        ssim_values.min()
    )

    print(
        "Max SSIM:",
        ssim_values.max()
    )


    # ========================================================
    # NEAR DUPLICATES
    # ========================================================

    duplicate_pairs = np.sum(
        ssim_values
        >= SSIM_DUPLICATE_THRESHOLD
    )

    total_pairs = len(
        ssim_values
    )

    duplicate_percentage = (
        duplicate_pairs
        / total_pairs
        * 100.0
    )


    print("\n" + "-" * 60)
    print("NEAR-DUPLICATE ANALYSIS")
    print("-" * 60)

    print(
        "Threshold:",
        SSIM_DUPLICATE_THRESHOLD
    )

    print(
        "Near-duplicate pairs:",
        duplicate_pairs,
        "/",
        total_pairs
    )

    print(
        "Near-duplicate percentage:",
        duplicate_percentage,
        "%"
    )


    # ========================================================
    # PAIRWISE MSE
    # ========================================================

    mse_values = compute_pairwise_mse(
        images
    )


    print("\n" + "-" * 60)
    print("PAIRWISE MSE")
    print("-" * 60)

    print(
        "Mean MSE:",
        mse_values.mean()
    )

    print(
        "Median MSE:",
        np.median(mse_values)
    )

    print(
        "Min MSE:",
        mse_values.min()
    )

    print(
        "Max MSE:",
        mse_values.max()
    )


    # ========================================================
    # SAVE CONTACT SHEET
    # ========================================================

    contact_path = os.path.join(
        OUTPUT_DIR,
        "diversity_contact_sheet.png"
    )

    fig, axes = plt.subplots(
        GRID_SIZE,
        GRID_SIZE,
        figsize=(12, 12)
    )

    for i, ax in enumerate(
        axes.flat
    ):

        ax.imshow(
            images[i],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        ax.axis("off")

        ax.set_title(
            str(i + 1),
            fontsize=8
        )

    plt.tight_layout()

    plt.savefig(
        contact_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


    # ========================================================
    # SAVE SSIM HISTOGRAM
    # ========================================================

    ssim_hist_path = os.path.join(
        OUTPUT_DIR,
        "pairwise_ssim_histogram.png"
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        ssim_values,
        bins=30
    )

    plt.axvline(
        SSIM_DUPLICATE_THRESHOLD,
        linestyle="--"
    )

    plt.xlabel(
        "Pairwise SSIM"
    )

    plt.ylabel(
        "Number of pairs"
    )

    plt.title(
        f"{CLASS_NAME.capitalize()} WGAN "
        "Pairwise SSIM"
    )

    plt.tight_layout()

    plt.savefig(
        ssim_hist_path,
        dpi=150
    )

    plt.close()


    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 60)
    print("DIVERSITY DIAGNOSTIC COMPLETE")
    print("=" * 60)

    print(
        "Contact sheet:",
        contact_path
    )

    print(
        "SSIM histogram:",
        ssim_hist_path
    )


if __name__ == "__main__":
    main()