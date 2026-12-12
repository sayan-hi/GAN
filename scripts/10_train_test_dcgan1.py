import torch
import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)
from models.dcgan1 import (
    Generator,
    Discriminator,
    NZ
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")


# ============================================================
# CREATE MODELS
# ============================================================

G = Generator().to(device)
D = Discriminator().to(device)


# Weight initialization
G.apply(__import__("models.dcgan1", fromlist=["weights_init"]).weights_init)
D.apply(__import__("models.dcgan1", fromlist=["weights_init"]).weights_init)


# ============================================================
# TEST GENERATOR
# ============================================================

BATCH_SIZE = 4

z = torch.randn(
    BATCH_SIZE,
    NZ,
    1,
    1,
    device=device
)

fake_images = G(z)


print("=" * 60)
print("DCGAN-1 GENERATOR TEST")
print("=" * 60)

print("Noise shape :", z.shape)
print("Output shape:", fake_images.shape)
print("Output min  :", fake_images.min().item())
print("Output max  :", fake_images.max().item())


# ============================================================
# TEST DISCRIMINATOR
# ============================================================

scores = D(fake_images)


print()
print("=" * 60)
print("DCGAN-1 DISCRIMINATOR TEST")
print("=" * 60)

print("Input shape :", fake_images.shape)
print("Score shape :", scores.shape)
print("Score min   :", scores.min().item())
print("Score max   :", scores.max().item())


# ============================================================
# PARAMETER COUNT
# ============================================================

g_params = sum(
    p.numel()
    for p in G.parameters()
)

d_params = sum(
    p.numel()
    for p in D.parameters()
)


print()
print("=" * 60)
print("PARAMETERS")
print("=" * 60)

print("Generator parameters   :", f"{g_params:,}")
print("Discriminator parameters:", f"{d_params:,}")


# ============================================================
# ASSERTIONS
# ============================================================

assert fake_images.shape == (
    BATCH_SIZE,
    1,
    128,
    128
)

assert scores.shape == (
    BATCH_SIZE,
    1
)

assert fake_images.min() >= -1.0
assert fake_images.max() <= 1.0

assert scores.min() >= 0.0
assert scores.max() <= 1.0


print()
print("=" * 60)
print("ALL DCGAN-1 TESTS PASSED")
print("=" * 60)