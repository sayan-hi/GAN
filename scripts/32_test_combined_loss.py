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

from style_transfer.combined_loss import CombinedLoss

from style_transfer.vgg19_features import (
    VGG19FeatureExtractor
)


torch.manual_seed(42)
torch.set_num_threads(2)


print("=" * 60)
print("COMBINED LOSS TEST")
print("=" * 60)


# ============================================================
# TEST 1: MATHEMATICAL CORRECTNESS
# ============================================================

criterion = CombinedLoss(
    content_weight=5.0,
    style_weight=100.0,
    tv_weight=0.001,
    layer_weights={
        "conv1_1": 1.0
    }
)


content_features = {
    "conv4_2": torch.ones(1, 1, 1, 2)
}

style_features = {
    "conv1_1": torch.ones(1, 1, 1, 2)
}

generated_features = {
    "conv4_2": torch.full(
        (1, 1, 1, 2), 2.0
    ),

    "conv1_1": torch.full(
        (1, 1, 1, 2), 2.0
    )
}

generated_image = torch.tensor(
    [[[[0.0, 1.0],
       [1.0, 0.0]]]]
)


targets = criterion.prepare_targets(
    content_features,
    style_features
)

loss, details = criterion(
    generated_image,
    generated_features,
    targets,
    return_details=True
)


expected = (
    5.0 * 1.0
    +
    100.0 * 9.0
    +
    0.001 * 2.0
)


print("\nContent loss:", details["content_loss"].item())
print("Style loss:", details["style_loss"].item())
print("TV loss:", details["tv_loss"].item())

print("\nCalculated combined loss:", loss.item())
print("Expected combined loss:", expected)


assert abs(
    loss.item() - expected
) < 1e-4

print("[PASS] Mathematical correctness")


# ============================================================
# TEST 2: INVALID WEIGHTS
# ============================================================

invalid_weights = [
    (-1.0, 100.0, 0.001),
    (5.0, -100.0, 0.001),
    (5.0, 100.0, -0.001),
    (0.0, 0.0, 0.0),
    (float("nan"), 100.0, 0.001),
    (5.0, float("inf"), 0.001),
]

for weights in invalid_weights:

    try:

        CombinedLoss(
            content_weight=weights[0],
            style_weight=weights[1],
            tv_weight=weights[2]
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Invalid weights were not rejected."
        )

print("[PASS] Invalid weight validation")


# ============================================================
# TEST 3: VGG19 INTEGRATION
# ============================================================

print("\nLoading VGG19 feature extractor...")

extractor = VGG19FeatureExtractor()

criterion = CombinedLoss()


content_image = torch.rand(
    1, 1, 128, 128
)

style_image = torch.rand(
    1, 1, 128, 128
)

generated_image = torch.rand(
    1, 1, 128, 128,
    requires_grad=True
)


# Extract fixed target features.

with torch.no_grad():

    content_features = extractor(
        content_image
    )

    style_features = extractor(
        style_image
    )


targets = criterion.prepare_targets(
    content_features,
    style_features
)


# Extract generated image features.

generated_features = extractor(
    generated_image
)


# Calculate combined loss.

loss, details = criterion(
    generated_image,
    generated_features,
    targets,
    return_details=True
)


print("\nRAW LOSSES")
print("-" * 60)

for name in (
    "content_loss",
    "style_loss",
    "tv_loss"
):

    print(
        f"{name:20s}: "
        f"{details[name].item():.10f}"
    )

    assert torch.isfinite(details[name])

    assert details[name].item() >= 0


print("\nWEIGHTED LOSSES")
print("-" * 60)

for name in (
    "weighted_content",
    "weighted_style",
    "weighted_tv"
):

    value = details[name].item()

    percentage = (
        value / loss.item()
    ) * 100

    print(
        f"{name:20s}: "
        f"{value:.10f} "
        f"({percentage:.4f}%)"
    )


print("\nTotal combined loss:", loss.item())


expected = (
    details["weighted_content"]
    +
    details["weighted_style"]
    +
    details["weighted_tv"]
)


assert torch.allclose(
    loss,
    expected
)

assert torch.isfinite(loss)

assert loss.item() > 0


print("[PASS] VGG19 integration")
print("[PASS] Weighted loss consistency")


# ============================================================
# TEST 4: GRADIENT MAGNITUDE ANALYSIS
# ============================================================

print("\nGRADIENT MAGNITUDE ANALYSIS")
print("-" * 60)


raw_gradients = {}
weighted_gradients = {}


for name, raw_key, weight in (

    (
        "Content",
        "content_loss",
        criterion.content_weight
    ),

    (
        "Style",
        "style_loss",
        criterion.style_weight
    ),

    (
        "TV",
        "tv_loss",
        criterion.tv_weight
    ),

):

    gradient = torch.autograd.grad(
        details[raw_key],
        generated_image,
        retain_graph=True
    )[0]

    weighted_gradient = weight * gradient

    raw_gradients[name] = gradient

    weighted_gradients[name] = weighted_gradient


    assert torch.isfinite(gradient).all()

    assert gradient.abs().sum().item() > 0


    print(f"\n{name}:")

    print(
        "  Raw gradient mean:",
        f"{gradient.abs().mean().item():.10e}"
    )

    print(
        "  Weighted gradient mean:",
        f"{weighted_gradient.abs().mean().item():.10e}"
    )

    print(
        "  Weighted gradient L2 norm:",
        f"{weighted_gradient.norm().item():.10e}"
    )


print("\n[PASS] Individual gradient analysis")


# ============================================================
# TEST 5: COMBINED GRADIENT PROPAGATION
# ============================================================

loss.backward()


assert generated_image.grad is not None

assert torch.isfinite(
    generated_image.grad
).all()

assert generated_image.grad.abs().sum().item() > 0


expected_gradient = (
    weighted_gradients["Content"]
    +
    weighted_gradients["Style"]
    +
    weighted_gradients["TV"]
)


assert torch.allclose(
    generated_image.grad,
    expected_gradient,
    atol=1e-6,
    rtol=1e-4
)


assert all(
    p.grad is None
    for p in extractor.parameters()
)


assert not targets[
    "content"
].requires_grad


assert all(
    not gram.requires_grad
    for gram in targets["style"].values()
)


print(
    "\nCombined gradient shape:",
    generated_image.grad.shape
)

print(
    "Combined gradient mean:",
    generated_image.grad.abs().mean().item()
)


print("[PASS] Combined gradient correctness")
print("[PASS] MRI pixel gradient")
print("[PASS] Frozen VGG19 parameters")
print("[PASS] Fixed content and style targets")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("ALL COMBINED LOSS TESTS PASSED")
print("=" * 60)