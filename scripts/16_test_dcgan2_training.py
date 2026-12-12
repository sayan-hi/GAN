import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from data.datasets import BrainMRIDataset
from models.dcgan2 import Generator, Discriminator, NZ, weights_init


# ============================================================
# CONFIG
# ============================================================

CSV_FILE = os.path.join(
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

BATCH_SIZE = 16
LR = 0.0002
BETA1 = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("DCGAN-2 ONE-BATCH TRAINING TEST")
    print("=" * 60)

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = BrainMRIDataset(
        csv_file=CSV_FILE,
        image_dir=IMAGE_DIR
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    print("Dataset size:", len(dataset))
    print("Batch size:", BATCH_SIZE)

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)

    G.apply(weights_init)
    D.apply(weights_init)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.BCELoss()

    # --------------------------------------------------------
    # Optimizers
    # --------------------------------------------------------

    optimizer_G = optim.Adam(
        G.parameters(),
        lr=LR,
        betas=(BETA1, 0.999)
    )

    optimizer_D = optim.Adam(
        D.parameters(),
        lr=LR,
        betas=(BETA1, 0.999)
    )

    # --------------------------------------------------------
    # Get ONE batch
    # --------------------------------------------------------

    real_batch = next(iter(dataloader))

    real_images = real_batch["image"].to(DEVICE)

    batch_size = real_images.size(0)

    print("\nReal image shape:", real_images.shape)
    print(
        "Real image range:",
        real_images.min().item(),
        "to",
        real_images.max().item()
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    real_labels = torch.ones(
        batch_size,
        1,
        device=DEVICE
    )

    fake_labels = torch.zeros(
        batch_size,
        1,
        device=DEVICE
    )

    # ========================================================
    # TRAIN DISCRIMINATOR
    # ========================================================

    D.zero_grad()

    # Real images
    output_real = D(real_images)

    loss_D_real = criterion(
        output_real,
        real_labels
    )

    loss_D_real.backward()

    # Fake images
    noise = torch.randn(
        batch_size,
        NZ,
        1,
        1,
        device=DEVICE
    )

    fake_images = G(noise)

    output_fake = D(
        fake_images.detach()
    )

    loss_D_fake = criterion(
        output_fake,
        fake_labels
    )

    loss_D_fake.backward()

    loss_D = loss_D_real + loss_D_fake

    optimizer_D.step()

    # ========================================================
    # TRAIN GENERATOR
    # ========================================================

    G.zero_grad()

    output_fake_for_G = D(fake_images)

    loss_G = criterion(
        output_fake_for_G,
        real_labels
    )

    loss_G.backward()

    optimizer_G.step()

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n" + "-" * 60)

    print(
        "Discriminator real output:",
        output_real.mean().item()
    )

    print(
        "Discriminator fake output:",
        output_fake.mean().item()
    )

    print(
        "D real loss:",
        loss_D_real.item()
    )

    print(
        "D fake loss:",
        loss_D_fake.item()
    )

    print(
        "Total D loss:",
        loss_D.item()
    )

    print(
        "G loss:",
        loss_G.item()
    )

    print(
        "Fake image shape:",
        fake_images.shape
    )

    print(
        "Fake image range:",
        fake_images.min().item(),
        "to",
        fake_images.max().item()
    )

    # --------------------------------------------------------
    # Finite-value checks
    # --------------------------------------------------------

    assert torch.isfinite(loss_D), \
        "Discriminator loss contains NaN/Inf!"

    assert torch.isfinite(loss_G), \
        "Generator loss contains NaN/Inf!"

    assert torch.isfinite(fake_images).all(), \
        "Generator produced NaN/Inf!"

    print("\n" + "=" * 60)
    print("DCGAN-2 ONE-BATCH TRAINING TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()