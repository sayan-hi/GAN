import os
import sys
import torch

# Project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from models.dcgan2 import Generator, Discriminator, NZ


def main():

    print("=" * 60)
    print("DCGAN-2 ARCHITECTURE SMOKE TEST")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    # Create models
    G = Generator().to(device)
    D = Discriminator().to(device)

    # Random latent vector
    batch_size = 4

    z = torch.randn(
        batch_size,
        NZ,
        1,
        1,
        device=device
    )

    print("\nInput noise shape:", z.shape)

    # Generator
    fake_images = G(z)

    print("Generator output shape:", fake_images.shape)
    print(
        "Generator output range:",
        fake_images.min().item(),
        "to",
        fake_images.max().item()
    )

    # Discriminator
    scores = D(fake_images)

    print("Discriminator output shape:", scores.shape)
    print(
        "Discriminator output range:",
        scores.min().item(),
        "to",
        scores.max().item()
    )

    # Parameter counts
    g_params = sum(
        p.numel() for p in G.parameters()
    )

    d_params = sum(
        p.numel() for p in D.parameters()
    )

    print("\nGenerator parameters:", f"{g_params:,}")
    print("Discriminator parameters:", f"{d_params:,}")

    # Shape checks
    assert fake_images.shape == (
        batch_size, 1, 128, 128
    ), "Generator output shape is incorrect!"

    assert scores.shape == (
        batch_size, 1
    ), "Discriminator output shape is incorrect!"

    assert torch.isfinite(fake_images).all(), \
        "Generator produced NaN/Inf!"

    assert torch.isfinite(scores).all(), \
        "Discriminator produced NaN/Inf!"

    print("\n" + "=" * 60)
    print("ALL DCGAN-2 SMOKE TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()