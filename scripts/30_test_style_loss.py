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

from style_transfer.style_loss import (
    StyleLoss
)

from style_transfer.vgg19_features import (
    VGG19FeatureExtractor
)


torch.manual_seed(42)
torch.set_num_threads(2)


print("=" * 60)
print("STYLE LOSS TEST")
print("=" * 60)


# ============================================================
# TEST 1: MATHEMATICAL CORRECTNESS
# ============================================================

criterion = StyleLoss(
    layer_weights={
        "test_layer": 1.0
    }
)

target_features = {
    "test_layer": torch.ones(
        1, 1, 1, 2
    )
}

generated_features = {
    "test_layer": torch.full(
        (1, 1, 1, 2),
        2.0
    )
}

target_grams = criterion.prepare_targets(
    target_features
)

loss = criterion(
    generated_features,
    target_grams
)

expected = 9.0

print("\nCalculated style loss:", loss.item())
print("Expected style loss:", expected)

assert abs(
    loss.item() - expected
) < 1e-6

print("[PASS] Mathematical correctness")


# ============================================================
# TEST 2: IDENTICAL FEATURES
# ============================================================

features = {
    "test_layer": torch.rand(
        1, 32, 16, 16
    )
}

target_grams = criterion.prepare_targets(
    features
)

loss = criterion(
    features,
    target_grams
)

print("\nIdentical features loss:", loss.item())

assert loss.item() == 0.0

print("[PASS] Identical features")


# ============================================================
# TEST 3: WEIGHTED MULTI-LAYER LOSS
# ============================================================

criterion = StyleLoss(
    layer_weights={
        "layer1": 0.25,
        "layer2": 0.75
    }
)

target_features = {
    "layer1": torch.ones(1, 1, 1, 2),
    "layer2": torch.ones(1, 1, 1, 2),
}

generated_features = {
    "layer1": torch.full(
        (1, 1, 1, 2), 2.0
    ),

    "layer2": torch.full(
        (1, 1, 1, 2), 3.0
    ),
}

target_grams = criterion.prepare_targets(
    target_features
)

loss, details = criterion(
    generated_features,
    target_grams,
    return_details=True
)

expected = (
    0.25 * 9.0
    +
    0.75 * 64.0
)

print("\nLayer 1 loss:", details["layer1"].item())
print("Layer 2 loss:", details["layer2"].item())
print("Weighted loss:", loss.item())
print("Expected loss:", expected)

assert abs(
    loss.item() - expected
) < 1e-6

print("[PASS] Weighted multi-layer loss")


# ============================================================
# TEST 4: GRADIENT PROPAGATION
# ============================================================

criterion = StyleLoss(
    layer_weights={
        "test_layer": 1.0
    }
)

target = torch.rand(
    1, 32, 16, 16,
    requires_grad=True
)

generated = torch.rand(
    1, 32, 16, 16,
    requires_grad=True
)

target_grams = criterion.prepare_targets({
    "test_layer": target
})

loss = criterion(
    {"test_layer": generated},
    target_grams
)

loss.backward()

assert generated.grad is not None

assert torch.isfinite(
    generated.grad
).all()

assert generated.grad.abs().sum().item() > 0

assert target.grad is None

assert not target_grams[
    "test_layer"
].requires_grad

print("\n[PASS] Generated feature gradient")
print("[PASS] Fixed style targets")


# ============================================================
# TEST 5: VGG19 INTEGRATION
# ============================================================

print("\nLoading VGG19 feature extractor...")

extractor = VGG19FeatureExtractor()

criterion = StyleLoss()

style_image = torch.rand(
    1, 1, 128, 128
)

generated_image = torch.rand(
    1, 1, 128, 128,
    requires_grad=True
)


# Extract fixed style features.

with torch.no_grad():

    style_features = (
        extractor.get_style_features(
            style_image
        )
    )


# Precompute target Gram Matrices.

target_grams = criterion.prepare_targets(
    style_features
)


# Extract generated image features.

generated_features = (
    extractor.get_style_features(
        generated_image
    )
)


# Calculate total and individual style losses.

loss, layer_losses = criterion(
    generated_features,
    target_grams,
    return_details=True
)


print("\nINDIVIDUAL STYLE LOSSES")
print("-" * 60)

for name, layer_loss in layer_losses.items():

    weight = criterion.layer_weights[name]

    print(
        f"{name:10s} | "
        f"Loss: {layer_loss.item():.8f} | "
        f"Weight: {weight:.2f}"
    )

    assert torch.isfinite(layer_loss)

    assert layer_loss.item() >= 0


print("\nTotal style loss:", loss.item())

assert torch.isfinite(loss)

assert loss.item() > 0

assert len(layer_losses) == 5


# Verify weighted sum.

expected = sum(
    criterion.layer_weights[name] * value
    for name, value in layer_losses.items()
)

assert torch.allclose(
    loss,
    expected
)

print("[PASS] VGG19 style loss integration")
print("[PASS] Weighted loss consistency")


# ============================================================
# TEST 6: END-TO-END GRADIENT FLOW
# ============================================================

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

assert all(
    not gram.requires_grad
    for gram in target_grams.values()
)

print(
    "\nImage gradient shape:",
    generated_image.grad.shape
)

print(
    "Image gradient mean:",
    generated_image.grad.abs().mean().item()
)

print("[PASS] MRI pixel gradient")
print("[PASS] Frozen VGG19 parameters")
print("[PASS] Target Gram Matrices remain fixed")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("ALL STYLE LOSS TESTS PASSED")
print("=" * 60)