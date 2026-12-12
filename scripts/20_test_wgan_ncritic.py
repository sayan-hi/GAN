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
from models.wgan import Generator, Critic, NZ, weights_init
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

N_CRITIC = 5

LR = 0.0002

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
    print("WGAN N_CRITIC=5 ONE-BATCH TRAINING TEST")
    print("=" * 60)

    print("Device:", DEVICE)
    print("N_CRITIC:", N_CRITIC)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LR)
    print("Lambda GP:", LAMBDA_GP)


    # ========================================================
    # DATASET
    # ========================================================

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

    real_images = next(
        iter(dataloader)
    )["image"].to(DEVICE)

    batch_size = real_images.size(0)

    print("\nDataset size:", len(dataset))

    print(
        "Real shape:",
        real_images.shape
    )

    print(
        "Real range:",
        real_images.min().item(),
        "to",
        real_images.max().item()
    )


    # ========================================================
    # MODELS
    # ========================================================

    G = Generator().to(DEVICE)
    C = Critic().to(DEVICE)

    G.apply(weights_init)
    C.apply(weights_init)


    # ========================================================
    # OPTIMIZERS
    # ========================================================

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


    # ========================================================
    # CRITIC × N_CRITIC
    # ========================================================

    print(
        "\nStarting critic updates..."
    )

    critic_losses = []
    gp_values = []

    for critic_step in range(N_CRITIC):

        optimizer_C.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # Real
        # ----------------------------------------------------

        critic_real = C(
            real_images
        )

        # ----------------------------------------------------
        # Fake
        # ----------------------------------------------------

        noise = torch.randn(
            batch_size,
            NZ,
            1,
            1,
            device=DEVICE
        )

        fake_images = G(
            noise
        )

        critic_fake = C(
            fake_images.detach()
        )

        # ----------------------------------------------------
        # Wasserstein loss
        # ----------------------------------------------------

        wasserstein_loss = (
            critic_fake.mean()
            - critic_real.mean()
        )

        # ----------------------------------------------------
        # Gradient penalty
        # ----------------------------------------------------

        gp = gradient_penalty(
            C,
            real_images,
            fake_images.detach(),
            DEVICE
        )

        # ----------------------------------------------------
        # Total critic loss
        # ----------------------------------------------------

        critic_loss = (
            wasserstein_loss
            + LAMBDA_GP * gp
        )

        critic_loss.backward()

        optimizer_C.step()

        critic_losses.append(
            critic_loss.item()
        )

        gp_values.append(
            gp.item()
        )

        print(
            f"Critic step "
            f"{critic_step + 1}/{N_CRITIC} | "
            f"C Loss: {critic_loss.item():.4f} | "
            f"GP: {gp.item():.4f}"
        )


    # ========================================================
    # GENERATOR UPDATE
    # ========================================================

    print(
        "\nStarting generator update..."
    )

    optimizer_G.zero_grad(
        set_to_none=True
    )

    noise = torch.randn(
        batch_size,
        NZ,
        1,
        1,
        device=DEVICE
    )

    fake_images = G(
        noise
    )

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
        "Average critic loss:",
        sum(critic_losses) / len(critic_losses)
    )

    print(
        "Average gradient penalty:",
        sum(gp_values) / len(gp_values)
    )

    print(
        "Generator loss:",
        generator_loss.item()
    )

    print(
        "Fake shape:",
        fake_images.shape
    )

    print(
        "Fake range:",
        fake_images.min().item(),
        "to",
        fake_images.max().item()
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    assert len(critic_losses) == N_CRITIC

    assert len(gp_values) == N_CRITIC

    assert fake_images.shape == (
        batch_size,
        1,
        128,
        128
    )

    assert torch.isfinite(
        fake_images
    ).all()

    assert torch.isfinite(
        generator_loss
    )

    assert all(
        torch.isfinite(
            torch.tensor(x)
        )
        for x in critic_losses
    )

    assert all(
        torch.isfinite(
            torch.tensor(x)
        )
        for x in gp_values
    )

    print("\n" + "=" * 60)
    print("WGAN N_CRITIC=5 TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()