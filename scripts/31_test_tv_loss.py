import os
import sys

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import torch

from style_transfer.tv_loss import (
    TotalVariationLoss
)


torch.manual_seed(42)
torch.set_num_threads(2)


print("=" * 60)
print("TOTAL VARIATION LOSS TEST")
print("=" * 60)


criterion = TotalVariationLoss()


# ============================================================
# TEST 1: CONSTANT IMAGE
# ============================================================

image = torch.full(
    (1, 1, 128, 128),
    0.5
)

loss = criterion(image)

print(
    "\nConstant image loss:",
    loss.item()
)

assert loss.item() == 0.0

print("[PASS] Constant image")


# ============================================================
# TEST 2: MATHEMATICAL CORRECTNESS
# ============================================================

image = torch.tensor(
    [
        [
            [
                [0.2, 0.8],
                [0.4, 0.6]
            ]
        ]
    ],
    dtype=torch.float32
)

loss, details = criterion(
    image,
    return_details=True
)

expected_horizontal = 0.20

expected_vertical = 0.04

expected_total = 0.24

print(
    "\nHorizontal loss:",
    details["horizontal"].item()
)

print(
    "Vertical loss:",
    details["vertical"].item()
)

print(
    "Total loss:",
    loss.item()
)

print(
    "Expected loss:",
    expected_total
)

assert abs(
    details["horizontal"].item()
    -
    expected_horizontal
) < 1e-6

assert abs(
    details["vertical"].item()
    -
    expected_vertical
) < 1e-6

assert abs(
    loss.item()
    -
    expected_total
) < 1e-6

print("[PASS] Mathematical correctness")


# ============================================================
# TEST 3: CHECKERBOARD IMAGE
# ============================================================

image = torch.tensor(
    [
        [
            [
                [0.0, 1.0],
                [1.0, 0.0]
            ]
        ]
    ]
)

loss = criterion(image)

print(
    "\nCheckerboard image loss:",
    loss.item()
)

assert loss.item() == 2.0

print("[PASS] High-variation image")


# ============================================================
# TEST 4: SMOOTH VS NOISY IMAGE
# ============================================================

smooth_image = torch.linspace(
    0.0,
    1.0,
    128
).view(
    1, 1, 1, 128
).repeat(
    1, 1, 128, 1
)

noisy_image = torch.rand(
    1, 1, 128, 128
)

smooth_loss = criterion(
    smooth_image
)

noisy_loss = criterion(
    noisy_image
)

print(
    "\nSmooth image loss:",
    smooth_loss.item()
)

print(
    "Noisy image loss:",
    noisy_loss.item()
)

assert noisy_loss.item() > smooth_loss.item()

print("[PASS] Smooth vs noisy image")


# ============================================================
# TEST 5: BATCH INDEPENDENCE
# ============================================================

images = torch.rand(
    2, 1, 128, 128
)

batch_loss = criterion(images)

individual_loss = (
    criterion(images[0:1])
    +
    criterion(images[1:2])
) / 2

assert torch.allclose(
    batch_loss,
    individual_loss,
    atol=1e-6
)

print("[PASS] Batch consistency")


# ============================================================
# TEST 6: GRADIENT PROPAGATION
# ============================================================

image = torch.rand(
    1, 1, 128, 128,
    requires_grad=True
)

loss = criterion(image)

loss.backward()

assert image.grad is not None

assert torch.isfinite(
    image.grad
).all()

assert image.grad.abs().sum().item() > 0

print(
    "\nImage gradient shape:",
    image.grad.shape
)

print(
    "Image gradient mean:",
    image.grad.abs().mean().item()
)

print("[PASS] Image gradient propagation")


# ============================================================
# TEST 7: INVALID INPUT VALIDATION
# ============================================================

invalid_images = [
    torch.rand(128, 128),

    torch.empty(0, 1, 128, 128),

    torch.rand(1, 1, 1, 128),

    torch.ones(
        1, 1, 128, 128,
        dtype=torch.int64
    ),

    torch.full(
        (1, 1, 128, 128),
        float("nan")
    ),

    torch.full(
        (1, 1, 128, 128),
        1.5
    ),
]

for invalid_image in invalid_images:

    try:

        criterion(invalid_image)

    except (ValueError, TypeError):

        pass

    else:

        raise AssertionError(
            "Invalid input was not rejected."
        )

print("[PASS] Invalid input validation")


# ============================================================
# TEST 8: OPTIMIZATION SMOKE TEST
# ============================================================

image = torch.rand(
    1, 1, 128, 128,
    requires_grad=True
)

optimizer = torch.optim.SGD(
    [image],
    lr=10.0
)

initial_loss = criterion(
    image
).item()

for step in range(20):

    optimizer.zero_grad()

    loss = criterion(image)

    loss.backward()

    optimizer.step()

    with torch.no_grad():

        image.clamp_(0.0, 1.0)

final_loss = criterion(
    image
).item()

print(
    "\nInitial TV loss:",
    initial_loss
)

print(
    "Final TV loss:",
    final_loss
)

assert final_loss < initial_loss

assert image.min().item() >= 0.0

assert image.max().item() <= 1.0

print("[PASS] Optimization smoke test")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("ALL TOTAL VARIATION LOSS TESTS PASSED")
print("=" * 60)