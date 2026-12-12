import os
import sys
import torch

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(
    0,
    PROJECT_ROOT
)

from models.wgan import (
    Generator,
    Critic,
    NZ,
    weights_init
)

from training.wgan_utils import gradient_penalty


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def main():

    print("=" * 60)
    print("WGAN GRADIENT PENALTY TEST")
    print("=" * 60)

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    G = Generator().to(DEVICE)
    C = Critic().to(DEVICE)

    G.apply(weights_init)
    C.apply(weights_init)

    # --------------------------------------------------------
    # Fake noise
    # --------------------------------------------------------

    batch_size = 4

    noise = torch.randn(
        batch_size,
        NZ,
        1,
        1,
        device=DEVICE
    )

    # Generate fake images
    fake_images = G(noise)

    # --------------------------------------------------------
    # Random real images
    # --------------------------------------------------------

    real_images = torch.randn(
        batch_size,
        1,
        128,
        128,
        device=DEVICE
    )

    real_images = torch.tanh(
        real_images
    )

    print(
        "\nReal shape:",
        real_images.shape
    )

    print(
        "Fake shape:",
        fake_images.shape
    )

    # --------------------------------------------------------
    # Gradient penalty
    # --------------------------------------------------------

    gp = gradient_penalty(
        C,
        real_images,
        fake_images,
        DEVICE
    )

    print(
        "\nGradient penalty:",
        gp.item()
    )

    # --------------------------------------------------------
    # Check
    # --------------------------------------------------------

    assert gp.ndim == 0, \
        "Gradient penalty should be scalar!"

    assert torch.isfinite(gp), \
        "Gradient penalty contains NaN/Inf!"

    assert gp.item() >= 0, \
        "Gradient penalty cannot be negative!"

    print(
        "\nGradient penalty is valid."
    )

    print("\n" + "=" * 60)
    print("WGAN GRADIENT PENALTY TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()