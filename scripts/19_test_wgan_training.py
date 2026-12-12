import os
import sys
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)


from data.datasets import BrainMRIDataset

from models.wgan import (
    Generator,
    Critic,
    NZ,
    weights_init
)

from training.wgan_utils import gradient_penalty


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

LR = 0.001

BETA1 = 0.0
BETA2 = 0.9

LAMBDA_GP = 10.0

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("WGAN ONE-BATCH TRAINING TEST")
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

    print(
        "Dataset size:",
        len(dataset)
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    G = Generator().to(DEVICE)
    C = Critic().to(DEVICE)

    G.apply(weights_init)
    C.apply(weights_init)

    # --------------------------------------------------------
    # Optimizers
    # --------------------------------------------------------

    optimizer_G = optim.Adam(
        G.parameters(),
        lr=LR,
        betas=(BETA1, BETA2)
    )

    optimizer_C = optim.Adam(
        C.parameters(),
        lr=LR,
        betas=(BETA1, BETA2)
    )

    # --------------------------------------------------------
    # Get ONE batch
    # --------------------------------------------------------

    batch = next(iter(dataloader))

    real_images = batch[
        "image"
    ].to(DEVICE)

    batch_size = real_images.size(0)

    print(
        "\nReal image shape:",
        real_images.shape
    )

    print(
        "Real image range:",
        real_images.min().item(),
        "to",
        real_images.max().item()
    )

    # ========================================================
    # CRITIC UPDATE
    # ========================================================

    C.zero_grad()

    # --------------------------------------------------------
    # Real images
    # --------------------------------------------------------

    critic_real = C(
        real_images
    )

    # --------------------------------------------------------
    # Fake images
    # --------------------------------------------------------

    noise = torch.randn(
        batch_size,
        NZ,
        1,
        1,
        device=DEVICE
    )

    fake_images = G(noise)

    critic_fake = C(
        fake_images.detach()
    )

    # --------------------------------------------------------
    # Wasserstein critic objective
    #
    # We minimize:
    #
    # E[C(fake)] - E[C(real)]
    #
    # --------------------------------------------------------

    wasserstein_loss = (
        critic_fake.mean()
        - critic_real.mean()
    )

    # --------------------------------------------------------
    # Gradient penalty
    # --------------------------------------------------------

    gp = gradient_penalty(
        C,
        real_images,
        fake_images.detach(),
        DEVICE
    )

    # --------------------------------------------------------
    # Total critic loss
    # --------------------------------------------------------

    critic_loss = (
        wasserstein_loss
        + LAMBDA_GP * gp
    )

    critic_loss.backward()

    optimizer_C.step()

    # ========================================================
    # GENERATOR UPDATE
    # ========================================================

    G.zero_grad()

    # Recompute fake score
    #
    # Important:
    # fake_images already has generator graph.
    # Critic is used to obtain generator gradient.
    # ========================================================

    critic_fake_for_G = C(
        fake_images
    )

    generator_loss = (
        -critic_fake_for_G.mean()
    )

    generator_loss.backward()

    optimizer_G.step()

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n" + "-" * 60)

    print(
        "Critic real mean:",
        critic_real.mean().item()
    )

    print(
        "Critic fake mean:",
        critic_fake.mean().item()
    )

    print(
        "Wasserstein loss:",
        wasserstein_loss.item()
    )

    print(
        "Gradient penalty:",
        gp.item()
    )

    print(
        "Lambda × GP:",
        (LAMBDA_GP * gp).item()
    )

    print(
        "Total critic loss:",
        critic_loss.item()
    )

    print(
        "Generator loss:",
        generator_loss.item()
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

    # ========================================================
    # VALIDATION
    # ========================================================

    assert fake_images.shape == (
        batch_size,
        1,
        128,
        128
    ), "Fake image shape incorrect!"

    assert torch.isfinite(
        critic_loss
    ), "Critic loss contains NaN/Inf!"

    assert torch.isfinite(
        generator_loss
    ), "Generator loss contains NaN/Inf!"

    assert torch.isfinite(
        gp
    ), "Gradient penalty contains NaN/Inf!"

    assert torch.isfinite(
        fake_images
    ).all(), "Fake images contain NaN/Inf!"

    print("\n" + "=" * 60)
    print("WGAN ONE-BATCH TRAINING TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()