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
import torch.nn.functional as F

from style_transfer.lbfgs_optimizer import (
    OptimizableImage,
    LBFGSImageOptimizer
)

from style_transfer.tv_loss import (
    TotalVariationLoss
)

from style_transfer.vgg19_features import (
    VGG19FeatureExtractor
)

from style_transfer.combined_loss import (
    CombinedLoss
)


torch.manual_seed(42)
torch.set_num_threads(2)


print("=" * 60)
print("L-BFGS OPTIMIZER TEST")
print("=" * 60)


# ============================================================
# TEST 1: IMAGE INITIALIZATION
# ============================================================

initial_image = torch.rand(
    1, 1, 128, 128
)

image_model = OptimizableImage(
    initial_image
)

reconstructed = image_model()

difference = (
    initial_image - reconstructed
).abs().max().item()

print(
    "\nMaximum initialization error:",
    difference
)

assert reconstructed.shape == initial_image.shape

assert difference < 2e-4

assert reconstructed.min().item() >= 0

assert reconstructed.max().item() <= 1

print("[PASS] Image initialization")


# ============================================================
# TEST 2: BOUNDARY PIXEL VALUES
# ============================================================

initial_image = torch.tensor(
    [[[[0.0, 1.0],
       [0.0, 1.0]]]]
)

image_model = OptimizableImage(
    initial_image
)

image = image_model()

assert torch.isfinite(
    image_model.logits
).all()

assert image.min().item() >= 0

assert image.max().item() <= 1

print("[PASS] Boundary pixel handling")


# ============================================================
# TEST 3: SIMPLE TARGET OPTIMIZATION
# ============================================================

initial_image = torch.full(
    (1, 1, 16, 16),
    0.2
)

target_image = torch.full(
    (1, 1, 16, 16),
    0.8
)


optimizer = LBFGSImageOptimizer(
    initial_image,
    learning_rate=1.0,
    max_iter=5
)


def objective(image):

    return F.mse_loss(
        image,
        target_image
    )


initial_loss = objective(
    optimizer.get_image()
).item()

print(
    "\nInitial target loss:",
    initial_loss
)


for step in range(5):

    record = optimizer.step(
        objective
    )

    print(
        f"Step {record['step']:02d} | "
        f"Loss: {record['loss']:.10f} | "
        f"Closures: {record['closure_evaluations']}"
    )


final_image = optimizer.get_final_image()

final_loss = objective(
    final_image
).item()

print("Final target loss:", final_loss)

print(
    "Final image mean:",
    final_image.mean().item()
)

assert final_loss < initial_loss

assert final_loss < 1e-4

assert optimizer.optimizer_steps == 5

assert optimizer.closure_evaluations >= 5

assert len(optimizer.history) == 5

assert not final_image.requires_grad

print("[PASS] Target optimization")
print("[PASS] Optimization history")
print("[PASS] Closure counting")


# ============================================================
# TEST 4: TV LOSS OPTIMIZATION
# ============================================================

criterion = TotalVariationLoss()

initial_image = torch.rand(
    1, 1, 32, 32
)

optimizer = LBFGSImageOptimizer(
    initial_image,
    max_iter=5
)

initial_loss = criterion(
    optimizer.get_image()
).item()


for step in range(5):

    optimizer.step(criterion)


final_image = optimizer.get_final_image()

final_loss = criterion(
    final_image
).item()


print("\nInitial TV loss:", initial_loss)

print("Final TV loss:", final_loss)

assert final_loss < initial_loss

assert torch.isfinite(final_image).all()

assert final_image.min().item() >= 0

assert final_image.max().item() <= 1

print("[PASS] TV loss optimization")
print("[PASS] Pixel range preservation")


# ============================================================
# TEST 5: VGG19 COMBINED LOSS INTEGRATION
# ============================================================

print("\nLoading VGG19 feature extractor...")

extractor = VGG19FeatureExtractor()

criterion = CombinedLoss()


# Small images for CPU smoke testing.

content_image = torch.rand(
    1, 1, 32, 32
)

style_image = torch.rand(
    1, 1, 32, 32
)


# Prepare fixed targets.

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


# Initialize using the content image.

optimizer = LBFGSImageOptimizer(
    content_image,
    learning_rate=1.0,
    max_iter=5,
    history_size=10
)


def combined_objective(image):

    features = extractor(image)

    return criterion(
        image,
        features,
        targets
    )


with torch.no_grad():

    initial_loss = combined_objective(
        optimizer.get_image()
    ).item()


print(
    "\nInitial combined loss:",
    initial_loss
)


for step in range(3):

    record = optimizer.step(
        combined_objective
    )

    print(
        f"Step {record['step']:02d} | "
        f"Loss: {record['loss']:.10f} | "
        f"Closures: {record['closure_evaluations']}"
    )


final_image = optimizer.get_final_image()


with torch.no_grad():

    final_loss = combined_objective(
        final_image
    ).item()


print(
    "\nFinal combined loss:",
    final_loss
)

print(
    "Final image shape:",
    final_image.shape
)

print(
    "Final image range:",
    final_image.min().item(),
    final_image.max().item()
)

print(
    "Mean absolute pixel change:",
    (
        final_image - content_image
    ).abs().mean().item()
)


assert torch.isfinite(final_image).all()

assert final_image.shape == content_image.shape

assert final_image.min().item() >= 0

assert final_image.max().item() <= 1

assert final_loss <= initial_loss + 1e-7

assert all(
    p.grad is None
    for p in extractor.parameters()
)

assert not targets["content"].requires_grad

assert all(
    not gram.requires_grad
    for gram in targets["style"].values()
)


print("[PASS] Combined loss integration")
print("[PASS] Numerical stability")
print("[PASS] Frozen VGG19 parameters")
print("[PASS] Fixed targets")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("ALL L-BFGS OPTIMIZER TESTS PASSED")
print("=" * 60)