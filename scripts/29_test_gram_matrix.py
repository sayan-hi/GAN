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

from style_transfer.gram_matrix import (
    gram_matrix
)

from style_transfer.vgg19_features import (
    VGG19FeatureExtractor
)


torch.manual_seed(42)
torch.set_num_threads(2)


print("=" * 60)
print("GRAM MATRIX TEST")
print("=" * 60)


# ============================================================
# TEST 1: MATHEMATICAL CORRECTNESS
# ============================================================

features = torch.tensor(
    [
        [
            [[1.0, 2.0]],
            [[3.0, 4.0]]
        ]
    ]
)

gram = gram_matrix(features)

expected = torch.tensor(
    [
        [
            [1.25, 2.75],
            [2.75, 6.25]
        ]
    ]
)

print("\nCalculated Gram Matrix:")
print(gram)

print("\nExpected Gram Matrix:")
print(expected)

assert torch.allclose(
    gram,
    expected,
    atol=1e-6
)

print("[PASS] Mathematical correctness")


# ============================================================
# TEST 2: SHAPE VALIDATION
# ============================================================

features = torch.rand(
    2, 64, 32, 32
)

gram = gram_matrix(features)

print("\nInput shape:", features.shape)
print("Gram shape:", gram.shape)

assert gram.shape == (2, 64, 64)

print("[PASS] Shape validation")


# ============================================================
# TEST 3: SYMMETRY
# ============================================================

assert torch.allclose(
    gram,
    gram.transpose(1, 2),
    atol=1e-6
)

print("[PASS] Symmetry")


# ============================================================
# TEST 4: ZERO FEATURES
# ============================================================

features = torch.zeros(
    1, 32, 16, 16
)

gram = gram_matrix(features)

assert torch.count_nonzero(gram).item() == 0

print("[PASS] Zero features")


# ============================================================
# TEST 5: BATCH INDEPENDENCE
# ============================================================

features = torch.rand(
    2, 32, 16, 16
)

batch_gram = gram_matrix(features)

gram1 = gram_matrix(
    features[0:1]
)

gram2 = gram_matrix(
    features[1:2]
)

assert torch.allclose(
    batch_gram[0:1],
    gram1,
    atol=1e-6
)

assert torch.allclose(
    batch_gram[1:2],
    gram2,
    atol=1e-6
)

print("[PASS] Batch independence")


# ============================================================
# TEST 6: SPATIAL PERMUTATION INVARIANCE
# ============================================================

features = torch.rand(
    1, 16, 8, 8
)

permutation = torch.randperm(64)

permuted = features.reshape(
    1, 16, 64
)[:, :, permutation].reshape(
    1, 16, 8, 8
)

original_gram = gram_matrix(features)

permuted_gram = gram_matrix(permuted)

assert torch.allclose(
    original_gram,
    permuted_gram,
    atol=1e-6
)

print("[PASS] Spatial permutation invariance")


# ============================================================
# TEST 7: GRADIENT PROPAGATION
# ============================================================

features = torch.rand(
    1, 64, 16, 16,
    requires_grad=True
)

gram = gram_matrix(features)

loss = gram.square().mean()

loss.backward()

assert features.grad is not None

assert torch.isfinite(
    features.grad
).all()

assert features.grad.abs().sum().item() > 0

print("[PASS] Gradient propagation")


# ============================================================
# TEST 8: VGG19 INTEGRATION
# ============================================================

print("\nLoading VGG19 feature extractor...")

extractor = VGG19FeatureExtractor()

image = torch.rand(
    1, 1, 128, 128,
    requires_grad=True
)

style_features = extractor.get_style_features(
    image
)

expected_shapes = {
    "conv1_1": (1, 64, 64),
    "conv2_1": (1, 128, 128),
    "conv3_1": (1, 256, 256),
    "conv4_1": (1, 512, 512),
    "conv5_1": (1, 512, 512),
}

gram_matrices = {}

print("\nVGG19 GRAM MATRICES")
print("-" * 60)

for name, feature in style_features.items():

    gram = gram_matrix(feature)

    gram_matrices[name] = gram

    print(
        f"{name:10s} | "
        f"Shape: {str(tuple(gram.shape)):20s} | "
        f"Mean: {gram.mean().item():.8f}"
    )

    assert tuple(gram.shape) == expected_shapes[name]

    assert torch.isfinite(gram).all()

    assert torch.allclose(
        gram,
        gram.transpose(1, 2),
        atol=1e-6
    )


print("[PASS] VGG19 Gram Matrix extraction")


# ============================================================
# TEST 9: END-TO-END GRADIENT FLOW
# ============================================================

loss = sum(
    gram.square().mean()
    for gram in gram_matrices.values()
)

loss.backward()

assert image.grad is not None

assert torch.isfinite(
    image.grad
).all()

assert image.grad.abs().sum().item() > 0

assert all(
    p.grad is None
    for p in extractor.parameters()
)

print("\nImage gradient shape:", image.grad.shape)

print(
    "Image gradient mean:",
    image.grad.abs().mean().item()
)

print("[PASS] End-to-end image gradient")
print("[PASS] Frozen VGG19 parameters")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("ALL GRAM MATRIX TESTS PASSED")
print("=" * 60)