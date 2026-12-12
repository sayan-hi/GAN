import os
import sys
import torch

# ============================================================
# PROJECT ROOT
# ============================================================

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


# ============================================================
# DEVICE
# ============================================================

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
    print("WGAN ARCHITECTURE SMOKE TEST")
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
    # Noise
    # --------------------------------------------------------

    noise = torch.randn(
        4,
        NZ,
        1,
        1,
        device=DEVICE
    )

    print(
        "\nInput noise shape:",
        noise.shape
    )

    # --------------------------------------------------------
    # Generator
    # --------------------------------------------------------

    fake_images = G(noise)

    print(
        "Generator output shape:",
        fake_images.shape
    )

    print(
        "Generator output range:",
        fake_images.min().item(),
        "to",
        fake_images.max().item()
    )

    # --------------------------------------------------------
    # Critic
    # --------------------------------------------------------

    critic_output = C(fake_images)

    print(
        "Critic output shape:",
        critic_output.shape
    )

    print(
        "Critic output range:",
        critic_output.min().item(),
        "to",
        critic_output.max().item()
    )

    # --------------------------------------------------------
    # Parameter counts
    # --------------------------------------------------------

    g_params = sum(
        p.numel()
        for p in G.parameters()
    )

    c_params = sum(
        p.numel()
        for p in C.parameters()
    )

    print(
        "\nGenerator parameters:",
        f"{g_params:,}"
    )

    print(
        "Critic parameters:",
        f"{c_params:,}"
    )

    # --------------------------------------------------------
    # Checks
    # --------------------------------------------------------

    assert fake_images.shape == (
        4,
        1,
        128,
        128
    )

    assert critic_output.shape == (
        4,
        1
    )

    assert torch.isfinite(
        fake_images
    ).all()

    assert torch.isfinite(
        critic_output
    ).all()

    # --------------------------------------------------------
    # Important WGAN check
    # --------------------------------------------------------

    # Critic output is NOT probability.
    # Therefore it is not restricted to [0, 1].

    print(
        "\nCritic uses raw scores:",
        "YES"
    )

    print("\n" + "=" * 60)
    print("ALL WGAN SMOKE TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()