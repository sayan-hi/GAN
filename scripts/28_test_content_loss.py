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

from style_transfer.content_loss import (
    ContentLoss
)

from style_transfer.vgg19_features import (
    VGG19FeatureExtractor
)


torch.manual_seed(42)
torch.set_num_threads(2)


print("=" * 60)
print("CONTENT LOSS TEST")
print("=" * 60)


criterion = ContentLoss()


# ============================================================
# TEST 1: IDENTICAL FEATURES
# ============================================================

target = torch.rand(
    1, 512, 16, 16
)

generated = target.clone()

loss = criterion(
    generated,
    target
)

print(
    "\nIdentical features loss:",
    loss.item()
)

assert loss.item() == 0.0

print("[PASS] Identical features")


# ============================================================
# TEST 2: KNOWN MATHEMATICAL RESULT
# ============================================================

target = torch.tensor(
    [2.0, 4.0, 6.0]
).view(1, 1, 1, 3)

generated = torch.tensor(
    [2.0, 5.0, 4.0]
).view(1, 1, 1, 3)

loss = criterion(
    generated,
    target
)

expected = 5.0 / 3.0

print(
    "\nCalculated loss:",
    loss.item()
)

print(
    "Expected loss:",
    expected
)

assert abs(
    loss.item() - expected
) < 1e-6

print("[PASS] Mathematical correctness")


# ============================================================
# TEST 3: DIFFERENT FEATURES
# ============================================================

target = torch.rand(
    1, 512, 16, 16
)

generated = target + 0.5

loss = criterion(
    generated,
    target
)

print(
    "\nDifferent features loss:",
    loss.item()
)

assert abs(
    loss.item() - 0.25
) < 1e-6

print("[PASS] Different features")


# ============================================================
# TEST 4: GRADIENT PROPAGATION
# ============================================================

target = torch.rand(
    1, 512, 16, 16,
    requires_grad=True
)

generated = torch.rand(
    1, 512, 16, 16,
    requires_grad=True
)

loss = criterion(
    generated,
    target
)

loss.backward()

assert generated.grad is not None

assert torch.isfinite(
    generated.grad
).all()

assert generated.grad.abs().sum().item() > 0

assert target.grad is None

print("\n[PASS] Generated feature gradient")
print("[PASS] Target features remain fixed")


# ============================================================
# TEST 5: VGG19 INTEGRATION
# ============================================================

print("\nLoading VGG19 feature extractor...")

extractor = VGG19FeatureExtractor()

content_image = torch.rand(
    1, 1, 128, 128
)

generated_image = torch.rand(
    1, 1, 128, 128,
    requires_grad=True
)


# Extract fixed content target.

with torch.no_grad():

    target_features = extractor(
        content_image
    )["conv4_2"]


# Extract generated features.

generated_features = extractor(
    generated_image
)["conv4_2"]


# Calculate content loss.

loss = criterion(
    generated_features,
    target_features
)

print(
    "\nVGG19 content loss:",
    loss.item()
)

assert torch.isfinite(loss)

assert loss.item() > 0


# Backpropagate to generated MRI pixels.

loss.backward()

assert generated_image.grad is not None

assert torch.isfinite(
    generated_image.grad
).all()

assert generated_image.grad.abs().sum().item() > 0

assert all(
    p.grad is None
    for p in extractor.parameters()
)

print(
    "Image gradient shape:",
    generated_image.grad.shape
)

print(
    "Image gradient mean:",
    generated_image.grad.abs().mean().item()
)

print("[PASS] VGG19 integration")
print("[PASS] MRI pixel gradient")
print("[PASS] VGG19 parameters remain frozen")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("ALL CONTENT LOSS TESTS PASSED")
print("=" * 60)